"""CPU tests for EAGLE-3 tree drafting and batched decoding."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
    import eagle3
    import spec_decode
except ImportError:  # pragma: no cover
    torch = None

VOCAB = 40


def tiny_target(seed=0):
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                         attn_implementation="sdpa")
    return Qwen3ForCausalLM(config).eval()


def tiny_draft(target, draft_vocab=VOCAB, seed=1):
    torch.manual_seed(seed)
    config = eagle3.Eagle3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                 intermediate_size=128, vocab_size=VOCAB, draft_vocab_size=draft_vocab,
                                 rope_theta=10000.0, target_hidden_size=64)
    draft = eagle3.Eagle3Draft(config, eagle3.eagle3_layer_ids(target.config.num_hidden_layers)).eval()
    with torch.no_grad():
        for name, parameter in draft.named_parameters():
            if name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
        ids = torch.randperm(VOCAB)[:draft_vocab].sort().values
        draft.d2t.copy_(ids - torch.arange(draft_vocab))
    return draft


def greedy(target, prompt, limit, stop_ids):
    cache, tokens = DynamicCache(), []
    ids = torch.tensor([prompt])
    with torch.no_grad():
        while len(tokens) < limit:
            logits = target(input_ids=ids, past_key_values=cache, use_cache=True).logits
            token = int(logits[0, -1].argmax())
            tokens.append(token)
            if token in stop_ids:
                break
            ids = torch.tensor([[token]])
    return tokens


def eagle_reference(draft, embed, cache, last_hidden, root_position, total_tokens, depth, top_k):
    """Reference implementation of SafeAILab EAGLE cnets.py Model.topK_genrate (batch 1)."""
    width = cache.layers[0].keys.shape[2]
    scores_list, parents_list, ss_token = [], [], []
    top = torch.topk(draft.log_probs(last_hidden), top_k, dim=-1)
    topk_index, topk_p = top.indices, top.values
    scores = topk_p[0]
    scores_list.append(scores[None])
    parents_list.append(torch.zeros(1, dtype=torch.long))
    ss_token.append(draft.to_target(topk_index))
    input_ids = draft.to_target(topk_index)
    input_hidden = last_hidden[None].repeat(1, top_k, 1)
    tree_mask = torch.eye(top_k)[None, None]
    topk_cs_index = torch.arange(top_k)
    len_posi = root_position
    for i in range(depth):
        # Context is fully visible; tree_mask selects visible tree slots (cnets.py).
        mask = torch.cat([torch.ones((1, 1, top_k, width), dtype=torch.bool), tree_mask.bool()], dim=3)
        position_ids = (len_posi + torch.zeros(top_k, dtype=torch.long))[None]
        out_hidden = draft(input_hidden, input_ids, embed, position_ids, cache, mask)
        len_posi += 1
        bias1 = top_k if i > 0 else 0
        bias2 = max(0, i - 1)
        bias = 1 + top_k ** 2 * bias2 + bias1
        parents_list.append(topk_cs_index + bias)
        top = torch.topk(draft.log_probs(out_hidden[0]), top_k, dim=-1)
        topk_index, topk_p = top.indices, top.values
        cu_scores = topk_p + scores[:, None]
        topk_cs = torch.topk(cu_scores.view(-1), top_k, dim=-1)
        topk_cs_index, scores = topk_cs.indices, topk_cs.values
        out_ids = topk_cs_index // top_k
        input_hidden = out_hidden[:, out_ids]
        input_ids = draft.to_target(topk_index.view(-1)[topk_cs_index][None])
        ss_token.append(draft.to_target(topk_index))
        scores_list.append(cu_scores)
        tree_mask = torch.cat((tree_mask[:, :, out_ids], torch.eye(top_k)[None, None]), dim=3)
    scores_list = torch.cat(scores_list, dim=0).view(-1)
    ss_token_list = torch.cat(ss_token, dim=0).view(-1)
    top_scores_index = torch.sort(torch.topk(scores_list, total_tokens, dim=-1).indices).values
    draft_tokens = ss_token_list[top_scores_index]
    draft_parents = torch.cat(parents_list, dim=0)[top_scores_index // top_k].long()
    mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
    mask_index[draft_parents == 0] = -1
    mask_index = (mask_index + 1).tolist()
    tree = torch.eye(total_tokens + 1).bool()
    tree[:, 0] = True
    for i in range(total_tokens):
        tree[i + 1].add_(tree[mask_index[i]])
    return draft_tokens, tree, tree.sum(dim=1) - 1


@unittest.skipIf(torch is None, "needs torch and transformers")
class Eagle3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = tiny_target()
        cls.prompts = [[3, 7, 1, 9, 4], [5, 2, 8, 8, 1, 6, 3, 2, 7], [11, 4]]
        cls.limits = [12, 21, 9]
        cls.stop_ids = [VOCAB - 1]
        cls.expected = [greedy(cls.target, p, n, cls.stop_ids) for p, n in zip(cls.prompts, cls.limits)]

    def test_lossless_batched(self):
        draft = tiny_draft(self.target)
        longest = 0
        for strategy in spec_decode.CACHE_STRATEGIES:
            for k in (0, 1, 3, 7, 15):
                with self.subTest(strategy=strategy, k=k):
                    outputs, steps, stats = eagle3.generate(self.target, draft, self.prompts, self.limits,
                                                            self.stop_ids, k, pad_id=0, cache_strategy=strategy,
                                                            top_k=12, depth=7)
                    self.assertEqual(outputs, self.expected)
                    for b, per_step in enumerate(steps):
                        self.assertTrue(all(1 <= n <= k + 1 for n in per_step))
                        self.assertGreaterEqual(1 + sum(per_step), len(outputs[b]))
                    self.assertEqual(stats["steps"], max(len(s) for s in steps))
                    longest = max([longest] + [n for s in steps for n in s])
        self.assertGreaterEqual(longest, 3, "no step accepted two draft nodes; the test does not exercise paths")

    def test_lossless_reduced_draft_vocab(self):
        draft = tiny_draft(self.target, draft_vocab=24, seed=2)
        for k in (3, 15):
            outputs, _, _ = eagle3.generate(self.target, draft, self.prompts, self.limits, self.stop_ids, k, pad_id=0)
            self.assertEqual(outputs, self.expected)

    def test_batch_matches_single(self):
        draft = tiny_draft(self.target)
        _, batched, _ = eagle3.generate(self.target, draft, self.prompts, self.limits, self.stop_ids, 7, pad_id=0, top_k=12)
        for b, prompt in enumerate(self.prompts):
            _, single, _ = eagle3.generate(self.target, draft, [prompt], self.limits[b], self.stop_ids, 7, pad_id=0, top_k=12)
            self.assertEqual(single[0], batched[b])

    def test_tree_matches_eagle(self):
        draft = tiny_draft(self.target, draft_vocab=32, seed=3)
        embed = self.target.model.embed_tokens
        torch.manual_seed(4)
        length = 6
        context = torch.randn(1, length, 3 * 64)
        tokens = torch.randint(0, VOCAB, (1, length))
        for top_k, depth, k in ((10, 7, 15), (10, 7, 59), (10, 7, 3), (4, 3, 9)):
            with self.subTest(top_k=top_k, depth=depth, k=k), torch.no_grad():
                cache = DynamicCache()
                valid = torch.ones((1, length), dtype=torch.bool)
                out = draft(context, tokens, embed, torch.arange(length)[None], cache, eagle3._context_mask(valid, length))
                last = out[:, -1]
                expected_tokens, expected_mask, expected_depth = eagle_reference(
                    draft, embed, copy.deepcopy(cache), last, length, k, depth, top_k)
                loops = min(depth, k - 1)
                got_tokens, parents, forwards = eagle3.build_tree(draft, embed, copy.deepcopy(cache), last, valid,
                                                                  torch.tensor([length]), k, top_k, loops)
                mask, node_depth = eagle3.tree_masks(parents)
                self.assertEqual(forwards, 1 + loops)
                self.assertEqual(got_tokens[0].tolist(), expected_tokens.tolist())
                self.assertTrue(torch.equal(mask[0], expected_mask))
                self.assertEqual(node_depth[0].tolist(), expected_depth.tolist())

    def test_compact_offsets(self):
        cache = DynamicCache()
        keys = torch.arange(2 * 8, dtype=torch.float32).view(2, 1, 8, 1)
        cache.update(keys.clone(), keys.clone(), 0)
        # Keep non-prefix tree slots in each sequence.
        lengths, moved = spec_decode.compact(cache, 4, [3, 4], [3, 2], offsets=[[0, 2, 3, 3], [0, 3, 3, 3]])
        self.assertEqual(lengths, [6, 6])
        self.assertEqual(cache.layers[0].keys.shape[2], 6)
        self.assertEqual(cache.layers[0].keys[0, 0, :6, 0].tolist(), [0, 1, 2, 4, 6, 7])
        self.assertEqual(cache.layers[0].keys[1, 0, :6, 0].tolist(), [8, 9, 10, 11, 12, 15])
        self.assertEqual(moved, 4)  # sequence 1's slot 0 is already in place


if __name__ == "__main__":
    unittest.main()
