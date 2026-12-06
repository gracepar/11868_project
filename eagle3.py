"""Batched greedy EAGLE-3 tree decoding, adapted from SafeAILab/EAGLE (eagle/model/cnets.py, Model.topK_genrate).

K counts draft nodes; the anchor makes K+1 verification tokens.
Draft slots pair target features at position p with tokens at p+1.
Compact caches keep the accepted path; masked caches retain rejected slots."""
import json

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DynamicCache

from spec_decode import (CACHE_STRATEGIES, _Clock, _prefix_mask, compact, extract_context_feature, new_stats,
                         right_pad, slot_bytes, truncate)

TOP_K = 10  # EAGLE-3 settings from DFlash, Sec. 5.1.
DEPTH = 7


def eagle3_layer_ids(num_layers):
    """Target feature layers, indexed by decoder output rather than input."""
    return [2 - 1, num_layers // 2 - 1, num_layers - 3 - 1]


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class _Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q_proj = nn.Linear(2 * hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(2 * hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)


class _MLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MidLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.self_attn = _Attention(hidden, config.num_attention_heads, config.num_key_value_heads, config.head_dim)
        self.mlp = _MLP(hidden, config.intermediate_size)
        self.hidden_norm = RMSNorm(hidden, eps)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)


class Eagle3Config:

    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads, intermediate_size, vocab_size,
                 draft_vocab_size, rms_norm_eps=1e-6, rope_theta=10000.0, head_dim=None, target_hidden_size=None,
                 max_position_embeddings=2048, **_ignored):
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim or hidden_size // num_attention_heads
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.draft_vocab_size = draft_vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.target_hidden_size = target_hidden_size or hidden_size
        self.max_position_embeddings = max_position_embeddings
        self.raw = {"hidden_size": hidden_size, "num_attention_heads": num_attention_heads,
                    "num_key_value_heads": num_key_value_heads, "head_dim": self.head_dim,
                    "intermediate_size": intermediate_size, "vocab_size": vocab_size,
                    "draft_vocab_size": draft_vocab_size, "rms_norm_eps": rms_norm_eps, "rope_theta": rope_theta,
                    "target_hidden_size": self.target_hidden_size,
                    "max_position_embeddings": max_position_embeddings}

    @classmethod
    def from_dict(cls, data):
        if data.get("rope_scaling"):
            raise ValueError("rope_scaling is not supported by this EAGLE-3 implementation")
        if data.get("eagle_config"):
            raise ValueError("custom eagle_config (e.g. aux layer ids) is not supported; inspect the checkpoint")
        return cls(**data)


class Eagle3Draft(nn.Module):

    def __init__(self, config, target_layer_ids):
        super().__init__()
        self.config = config
        self.target_layer_ids = list(target_layer_ids)
        hidden = config.hidden_size
        self.fc = nn.Linear(len(self.target_layer_ids) * config.target_hidden_size, hidden, bias=False)
        self.midlayer = _MidLayer(config)
        self.norm = RMSNorm(hidden, config.rms_norm_eps)
        self.lm_head = nn.Linear(hidden, config.draft_vocab_size, bias=False)
        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(config.vocab_size, dtype=torch.bool))
        half = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
        self.register_buffer("inv_freq", 1.0 / (config.rope_theta ** half), persistent=False)

    def _rope(self, x, position_ids):
        """x: (B, heads, Q, head_dim); position_ids: (B, Q)."""
        freqs = position_ids[:, None, :, None].float() * self.inv_freq  # (B, 1, Q, head_dim / 2)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        half = x.shape[-1] // 2
        rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rotated * sin

    def forward(self, hidden, input_ids, embed, position_ids, cache, attention_mask):
        """Decode Q slots; hidden contains target features or draft outputs. The cache is updated in place."""
        if hidden.shape[-1] != self.config.hidden_size:
            hidden = self.fc(hidden)
        layer, attention = self.midlayer, self.midlayer.self_attn
        batch, length, _ = hidden.shape
        residual = hidden
        x = torch.cat([layer.input_layernorm(embed(input_ids).to(hidden.dtype)), layer.hidden_norm(hidden)], dim=-1)
        q = attention.q_proj(x).view(batch, length, attention.heads, attention.head_dim).transpose(1, 2)
        k = attention.k_proj(x).view(batch, length, attention.kv_heads, attention.head_dim).transpose(1, 2)
        v = attention.v_proj(x).view(batch, length, attention.kv_heads, attention.head_dim).transpose(1, 2)
        q, k = self._rope(q, position_ids), self._rope(k, position_ids)
        k, v = cache.update(k, v, 0)
        groups = attention.heads // attention.kv_heads
        # Expand KV heads for fused fp32 SDPA.
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1),
                                             attn_mask=attention_mask)
        hidden = residual + attention.o_proj(out.transpose(1, 2).reshape(batch, length, -1))
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    def log_probs(self, hidden):
        return torch.log_softmax(self.lm_head(self.norm(hidden)).float(), dim=-1)

    def to_target(self, draft_ids):
        return draft_ids + self.d2t[draft_ids]


def load_draft(repo, revision, target, dtype, device):
    """Load the draft checkpoint and return (draft, revision)."""
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file
    sha = HfApi().model_info(repo, revision=revision).sha
    config = Eagle3Config.from_dict(json.loads(open(hf_hub_download(repo, "config.json", revision=sha)).read()))
    if config.vocab_size != target.config.vocab_size or config.target_hidden_size != target.config.hidden_size:
        raise ValueError("EAGLE-3 checkpoint does not match the target's vocabulary or hidden size")
    draft = Eagle3Draft(config, eagle3_layer_ids(target.config.num_hidden_layers))
    draft.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors", revision=sha)), strict=True)
    return draft.to(device=device, dtype=dtype).eval(), sha


def _context_mask(context_valid, length):
    """Build a causal mask over valid context and Q new slots."""
    batch, width = context_valid.shape[0], context_valid.shape[1] - length
    causal = torch.ones((length, length), dtype=torch.bool, device=context_valid.device).tril()
    pattern = torch.cat([torch.ones((length, width), dtype=torch.bool, device=context_valid.device), causal], dim=1)
    return (context_valid[:, None, :] & pattern[None])[:, None]


def build_tree(draft, embed, cache, last_hidden, context_valid, root_positions, k, top_k, loops):
    """Return (tokens, parents, forwards) for K highest-scoring ancestor-closed draft nodes.
    Parent index 0 denotes the root. The caller crops expansion slots from the cache."""
    batch, device = last_hidden.shape[0], last_hidden.device
    width = context_valid.shape[1]
    eye = torch.eye(top_k, dtype=torch.bool, device=device).expand(batch, top_k, top_k)
    top = draft.log_probs(last_hidden).topk(top_k, dim=-1)
    scores, tokens = top.values, draft.to_target(top.indices)  # (B, top_k)
    cand_scores, cand_tokens = [scores], [tokens]
    cand_parents = [torch.full((batch, top_k), -1, dtype=torch.long, device=device)]  # -1 = the root
    frontier = torch.arange(top_k, device=device).expand(batch, top_k)
    feed_hidden, feed_tokens = last_hidden[:, None, :].expand(batch, top_k, last_hidden.shape[-1]), tokens
    tree_mask, offset = eye, top_k
    for i in range(loops):
        mask = torch.cat([context_valid[:, None, :].expand(batch, top_k, width), tree_mask], dim=2)[:, None]
        positions = (root_positions + i)[:, None].expand(batch, top_k)
        out = draft(feed_hidden, feed_tokens, embed, positions, cache, mask)  # (B, top_k, hidden)
        child = draft.log_probs(out).topk(top_k, dim=-1)  # (B, top_k, top_k)
        cumulative = (child.values + scores[:, :, None]).flatten(1)
        child_tokens = draft.to_target(child.indices).flatten(1)
        cand_scores.append(cumulative)
        cand_tokens.append(child_tokens)
        cand_parents.append(frontier[:, :, None].expand(batch, top_k, top_k).flatten(1))
        best = cumulative.topk(top_k, dim=-1)
        scores, chosen = best.values, best.indices
        rows_of = chosen // top_k
        feed_hidden = out.gather(1, rows_of[:, :, None].expand(-1, -1, out.shape[-1]))
        feed_tokens = child_tokens.gather(1, chosen)
        frontier = offset + chosen
        offset += top_k * top_k
        tree_mask = torch.cat([tree_mask.gather(1, rows_of[:, :, None].expand(-1, -1, tree_mask.shape[2])), eye], dim=2)
    scores, tokens, parents = (torch.cat(items, dim=1) for items in (cand_scores, cand_tokens, cand_parents))
    if scores.shape[1] < k:
        raise ValueError(f"only {scores.shape[1]} candidates for {k} tree nodes; increase depth or top_k")
    selected = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, :k].sort(dim=1).values
    parent_ids = parents.gather(1, selected)
    # Parent index: 0 for root, otherwise 1 + selected candidate rank.
    parent_nodes = torch.where(parent_ids < 0, 0, torch.searchsorted(selected, parent_ids.clamp(min=0)) + 1)
    return tokens.gather(1, selected), parent_nodes, 1 + loops


def tree_masks(parent_nodes):
    """Return ancestor-or-self masks and depths from parent indices."""
    batch, size = parent_nodes.shape[0], parent_nodes.shape[1] + 1
    rows = torch.arange(batch, device=parent_nodes.device)
    mask = torch.eye(size, dtype=torch.bool, device=parent_nodes.device).repeat(batch, 1, 1)
    for node in range(1, size):
        mask[:, node] |= mask[rows, parent_nodes[:, node - 1]]
    return mask, mask.sum(dim=-1) - 1


@torch.inference_mode()
def generate(target, draft, prompts, max_new_tokens, stop_ids, k, pad_id, cache_strategy="compact",
             top_k=TOP_K, depth=DEPTH):
    """Return (outputs, tokens_per_step, stats), as in spec_decode.generate.
    K counts tree nodes; K=0 disables drafting."""
    batch = len(prompts)
    limits = [max_new_tokens] * batch if isinstance(max_new_tokens, int) else list(max_new_tokens)
    if len(limits) != batch or any(type(limit) is not int or limit < 1 for limit in limits):
        raise ValueError("max_new_tokens must be a positive int or one positive int per prompt")
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if cache_strategy not in CACHE_STRATEGIES:
        raise ValueError(f"cache_strategy must be one of {CACHE_STRATEGIES}")
    if k > 0 and (type(top_k) is not int or top_k < 1 or type(depth) is not int or depth < 0):
        raise ValueError("top_k must be a positive integer and depth a nonnegative integer")
    if target.config._attn_implementation != "sdpa":
        raise ValueError("eagle3 passes boolean 4D tree masks to the target, which needs attention_backend sdpa")
    compacting = cache_strategy == "compact"
    tree_size = k + 1
    loops = min(depth, k - 1) if k > 0 else 0
    device = target.device
    embed = target.model.embed_tokens
    stop_set = set(stop_ids)
    clock = _Clock(device)
    stats = new_stats(batch, k, cache_strategy)
    stats.update(draft_forwards=0, eagle3_top_k=top_k if k else None, eagle3_depth=depth if k else None,
                 eagle3_expansion_forwards=loops)
    rows = torch.arange(batch, device=device)

    lengths = [len(prompt) for prompt in prompts]
    width = max(lengths)
    lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
    valid = _prefix_mask(lengths, width, device)
    input_ids = right_pad(prompts, pad_id, device)
    cache_target = DynamicCache()
    cache_draft = DynamicCache() if k > 0 else None

    start = clock()
    slots = torch.arange(width, device=device)
    output = target.model(input_ids=input_ids, attention_mask=valid.long(),
                          position_ids=slots[None, :].expand(batch, width), past_key_values=cache_target,
                          use_cache=True, output_hidden_states=k > 0)
    anchor = target.lm_head(output.last_hidden_state[rows, lengths_t - 1]).argmax(dim=-1)
    if k > 0:
        # Draft slot p pairs target features at p with the token at p+1.
        pending_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)
        pending_tokens = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)
        pending_tokens[rows, lengths_t - 1] = anchor
        pending_positions = slots[None, :].expand(batch, width)
        pending_counts = list(lengths)
        draft_lengths, draft_width = [0] * batch, 0
        draft_valid = torch.zeros((batch, 0), dtype=torch.bool, device=device)
    del output
    stats["prefill_s"] = clock() - start
    stats["prefill_gpu_wait_s"] = clock.waited
    stats["prefill_slots"] = batch * width
    stats["target_slot_bytes"] = slot_bytes(cache_target)
    stats["target_peak_slots"] = batch * width

    emitted = [[token] for token in anchor.tolist()]
    tokens_per_step = [[] for _ in range(batch)]
    done = [emitted[b][0] in stop_set or limits[b] <= 1 for b in range(batch)]
    no_parents = torch.zeros((batch, 0), dtype=torch.long, device=device)

    while not all(done):
        stats["steps"] += 1
        stats["target_valid_slot_steps"] += sum(lengths)
        stats["target_allocated_slot_steps"] += batch * width
        if k > 0:
            start = clock()
            stats["draft_valid_slot_steps"] += sum(draft_lengths)
            stats["draft_allocated_slot_steps"] += batch * draft_width
            pending = pending_hidden.shape[1]
            context_valid = torch.cat([draft_valid, _prefix_mask(pending_counts, pending, device)], dim=1)
            out = draft(pending_hidden, pending_tokens, embed, pending_positions, cache_draft,
                        _context_mask(context_valid, pending))
            last = out[rows, torch.tensor(pending_counts, device=device).clamp(min=1) - 1]
            draft_tokens, parent_nodes, forwards = build_tree(draft, embed, cache_draft, last, context_valid,
                                                              lengths_t, k, top_k, loops)
            tree = torch.cat([anchor[:, None], draft_tokens], dim=1)
            mask, node_depth = tree_masks(parent_nodes)
            middle = clock()
            stats["draft_s"] += middle - start
            stats["draft_gpu_wait_s"] += clock.waited
            stats["draft_forwards"] += forwards
            stats["draft_pending_slot_steps"] += batch * pending
            stats["draft_peak_slots"] = max(stats["draft_peak_slots"], batch * (draft_width + pending + loops * top_k))
            if not stats["draft_slot_bytes"]:
                stats["draft_slot_bytes"] = slot_bytes(cache_draft)
            # Drop expansion slots and compact rejected pending slots.
            if compacting:
                draft_lengths, moved = compact(cache_draft, draft_width, draft_lengths, pending_counts)
                draft_width = max(draft_lengths)
                draft_valid = _prefix_mask(draft_lengths, draft_width, device)
                stats["draft_moved_slots"] += moved
            else:
                draft_lengths = [length + count for length, count in zip(draft_lengths, pending_counts)]
                draft_width += pending
                draft_valid = context_valid
                cache_draft.crop(draft_width)
            stats["draft_compaction_s"] += clock() - middle
        else:
            tree, parent_nodes = anchor[:, None], no_parents
            mask, node_depth = tree_masks(parent_nodes)

        start = clock()
        attention = torch.cat([valid[:, None, :].expand(batch, tree_size, width), mask], dim=2)[:, None]
        block_positions = lengths_t[:, None] + node_depth
        output = target(input_ids=tree, attention_mask=attention, position_ids=block_positions,
                        cache_position=torch.arange(width, width + tree_size, device=device),
                        past_key_values=cache_target, use_cache=True, output_hidden_states=k > 0)
        posterior = output.logits.argmax(dim=-1)
        stats["verify_s"] += clock() - start
        stats["verify_gpu_wait_s"] += clock.waited
        stats["target_peak_slots"] = max(stats["target_peak_slots"], batch * (width + tree_size))
        # Accept a node only if every token on its path matches.
        correct = torch.cat([torch.ones((batch, 1), dtype=torch.bool, device=device),
                             tree[:, 1:] == posterior.gather(1, parent_nodes)], dim=1)
        on_path = ~(mask & ~correct[:, None, :]).any(dim=-1)
        accepted = on_path.sum(dim=1) - 1
        node_ids = torch.arange(tree_size, device=device)
        path = torch.where(on_path, node_ids, tree_size).sort(dim=1).values  # Path nodes first, in depth order.

        keep = [0] * batch
        posterior_list, accepted_list, path_list = posterior.tolist(), accepted.tolist(), path.tolist()
        for b in range(batch):
            if done[b]:
                continue
            new = [posterior_list[b][node] for node in path_list[b][:accepted_list[b] + 1]]
            emitted[b].extend(new)
            tokens_per_step[b].append(len(new))
            if any(token in stop_set for token in new) or len(emitted[b]) >= limits[b]:
                done[b] = True
            else:
                keep[b] = len(new)
        if all(done):
            break

        start = clock()
        last_node = path[rows, accepted]
        anchor = posterior[rows, last_node]
        count = max(keep)
        path_slots = path[:, :count].clamp(max=tree_size - 1)
        if k > 0:
            features = extract_context_feature(output.hidden_states, draft.target_layer_ids)
            pending_hidden = features.gather(1, path_slots[:, :, None].expand(-1, -1, features.shape[-1]))
            pending_tokens = posterior.gather(1, path_slots)
            pending_positions = lengths_t[:, None] + torch.arange(count, device=device)[None, :]
            pending_counts = keep
        del output
        if compacting:
            lengths, moved = compact(cache_target, width, lengths, keep, offsets=path_slots.tolist())
            width = max(lengths)
            valid = _prefix_mask(lengths, width, device)
            stats["target_moved_slots"] += moved
            stats["target_removed_slots"] += batch * tree_size - sum(keep)
        else:
            keep_t = torch.tensor(keep, device=device)
            lengths = [length + count for length, count in zip(lengths, keep)]
            width += tree_size
            valid = torch.cat([valid, on_path & (keep_t > 0)[:, None]], dim=1)
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        stats["target_compaction_s"] += clock() - start

    stats["target_final_valid_slots"] = sum(lengths)
    stats["target_final_allocated_slots"] = batch * width
    outputs = [truncate(emitted[b], limits[b], stop_set) for b in range(batch)]
    return outputs, tokens_per_step, stats
