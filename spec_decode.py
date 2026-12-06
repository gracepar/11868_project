"""Batched greedy DFlash decoding, adapted from spec_generate() in z-lab/Qwen3-4B-DFlash-b16 (dflash.py).

K=0 skips drafting. Compact caches keep valid slots in a contiguous prefix;
masked caches retain rejected slots and exclude them with an attention mask.
lengths[b] tracks the valid cache length and next RoPE position."""
import time

import torch
from transformers import DynamicCache

DRAFT_ATTRIBUTES = ("block_size", "mask_token_id", "target_layer_ids")
CACHE_STRATEGIES = ("compact", "masked")


def check_draft(draft):
    missing = [name for name in DRAFT_ATTRIBUTES if getattr(draft, name, None) is None]
    if missing:
        raise RuntimeError(f"Draft model lacks {missing}; inspect the checkpoint's dflash.py before proceeding")


def extract_context_feature(hidden_states, layer_ids, count=None):
    # hidden_states[0] is the embedding output.
    return torch.cat([hidden_states[layer_id + 1][:, :count] for layer_id in layer_ids], dim=-1)


def left_pad(prompts, pad_id, device):
    """Left-pad prompts for transformers generate()."""
    width = max(len(prompt) for prompt in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(prompts), width), dtype=torch.long, device=device)
    for b, prompt in enumerate(prompts):
        ids[b, width - len(prompt):] = torch.as_tensor(prompt, dtype=torch.long, device=device)
        mask[b, width - len(prompt):] = 1
    return ids, mask


def right_pad(prompts, pad_id, device):
    """Right-pad prompts so token j occupies slot j."""
    width = max(len(prompt) for prompt in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
    for b, prompt in enumerate(prompts):
        ids[b, :len(prompt)] = torch.as_tensor(prompt, dtype=torch.long, device=device)
    return ids


def truncate(tokens, limit, stop_ids):
    """Cut at the length limit, then at the first stop token (which is kept)."""
    tokens = tokens[:limit]
    for i, token in enumerate(tokens):
        if token in stop_ids:
            return tokens[:i + 1]
    return tokens


def _draft_mask(valid, verify_size, attn_implementation, dtype):
    batch = valid.shape[0]
    keys = torch.cat([valid, torch.ones((batch, verify_size), dtype=torch.bool, device=valid.device)], dim=1)
    mask = keys[:, None, None, :].expand(batch, 1, verify_size, keys.shape[1]).contiguous()
    if attn_implementation == "eager":
        # Eager attention requires an additive float mask.
        return torch.zeros(mask.shape, dtype=dtype, device=valid.device).masked_fill(~mask, torch.finfo(dtype).min)
    if attn_implementation != "sdpa":
        raise ValueError(f"Unsupported draft attention backend for masked batching: {attn_implementation}")
    return mask


def compact(cache, start, lengths, keep, offsets=None):
    """Move kept slots to lengths[b], then crop to the longest sequence.
    Offsets select tree-path slots for EAGLE-3; None keeps a prefix.
    Return new lengths and slots copied per layer."""
    rows, source, destination = [], [], []
    for b, (length, count) in enumerate(zip(lengths, keep)):
        if length > start or count < 0:
            raise ValueError("compact: lengths must not exceed start and keep must be nonnegative")
        kept = range(count) if offsets is None else offsets[b][:count]
        if len(kept) != count:
            raise ValueError("compact: offsets must list at least keep[b] slots per sequence")
        for j, offset in enumerate(kept):
            if start + offset != length + j:
                rows.append(b)
                source.append(start + offset)
                destination.append(length + j)
    new_lengths = [length + count for length, count in zip(lengths, keep)]
    if rows and cache.layers:  # The test stub may have an empty cache.
        device = cache.layers[0].keys.device
        rows, source, destination = (torch.tensor(index, dtype=torch.long, device=device)
                                     for index in (rows, source, destination))
        for layer in cache.layers:
            # Advanced indexing gathers the RHS before overwriting overlapping slots.
            layer.keys[rows, :, destination] = layer.keys[rows, :, source]
            layer.values[rows, :, destination] = layer.values[rows, :, source]
    cache.crop(max(new_lengths))
    return new_lengths, len(rows)


def slot_bytes(cache):
    """Bytes of K+V for one slot of one sequence, summed over layers."""
    return sum(tensor[0, :, 0].numel() * tensor.element_size()
               for layer in cache.layers for tensor in (layer.keys, layer.values))


def new_stats(batch, k, cache_strategy):
    return {
        "batch_size": batch, "k": k, "cache_strategy": cache_strategy,
        "steps": 0,
        "prefill_s": 0.0,
        "draft_s": 0.0,
        "verify_s": 0.0,
        # Time blocked in the final CUDA synchronization.
        "prefill_gpu_wait_s": 0.0,
        "draft_gpu_wait_s": 0.0,
        "verify_gpu_wait_s": 0.0,
        "prefill_slots": 0,  # Prefill tokens include padding.
        "draft_pending_slot_steps": 0,  # Pending hidden-state slots summed over steps.
        "target_compaction_s": 0.0,
        "draft_compaction_s": 0.0,
        "target_slot_bytes": 0,
        "draft_slot_bytes": 0,
        # Cache sizes before the current block is appended.
        "target_valid_slot_steps": 0,
        "target_allocated_slot_steps": 0,
        "draft_valid_slot_steps": 0,
        "draft_allocated_slot_steps": 0,
        # Peak slot counts include the appended block.
        "target_peak_slots": 0,
        "draft_peak_slots": 0,
        "target_final_valid_slots": 0,
        "target_final_allocated_slots": 0,
        "target_removed_slots": 0,
        "target_moved_slots": 0,  # Copied slots per layer tensor.
        "draft_moved_slots": 0,
    }


class _Clock:

    def __init__(self, device):
        self.device = device if torch.device(device).type == "cuda" else None
        self.waited = 0.0

    def __call__(self):
        if self.device is None:
            return time.perf_counter()
        before = time.perf_counter()
        torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.waited = now - before
        return now


def _prefix_mask(lengths, width, device):
    return torch.arange(width, device=device)[None, :] < torch.tensor(lengths, dtype=torch.long, device=device)[:, None]


@torch.inference_mode()
def generate(target, draft, prompts, max_new_tokens, stop_ids, k, pad_id, cache_strategy="compact"):
    """Return (outputs, tokens_per_step, stats) for a batch of unpadded prompts.
    Step counts exclude the prefill token and include any final-step overshoot.
    Outputs are truncated at EOS or max_new_tokens."""
    batch = len(prompts)
    limits = [max_new_tokens] * batch if isinstance(max_new_tokens, int) else list(max_new_tokens)
    if len(limits) != batch or any(type(limit) is not int or limit < 1 for limit in limits):
        raise ValueError("max_new_tokens must be a positive int or one positive int per prompt")
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if cache_strategy not in CACHE_STRATEGIES:
        raise ValueError(f"cache_strategy must be one of {CACHE_STRATEGIES}")
    if k > 0:
        check_draft(draft)
        if k + 1 > draft.block_size:
            raise ValueError(f"k={k} exceeds the draft block (block_size={draft.block_size}, so k <= {draft.block_size - 1})")
    compacting = cache_strategy == "compact"
    verify_size = k + 1
    device = target.device
    stop_set = set(stop_ids)
    clock = _Clock(device)
    stats = new_stats(batch, k, cache_strategy)

    # lengths[b] tracks valid slots and the next RoPE position; valid marks occupied slots.
    lengths = [len(prompt) for prompt in prompts]
    width = max(lengths)
    lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
    valid = _prefix_mask(lengths, width, device)
    input_ids = right_pad(prompts, pad_id, device)
    block_offsets = torch.arange(verify_size, device=device)
    rows = torch.arange(batch, device=device)
    cache_target = DynamicCache()
    cache_draft = DynamicCache() if k > 0 else None

    # Prefill with right padding and causal attention.
    start = clock()
    slots = torch.arange(width, device=device)
    output = target.model(input_ids=input_ids, attention_mask=valid.long(),
                          position_ids=slots[None, :].expand(batch, width), past_key_values=cache_target,
                          use_cache=True, output_hidden_states=k > 0)
    # Use each prompt’s last non-padding token for its first prediction.
    anchor = target.lm_head(output.last_hidden_state[rows, lengths_t - 1]).argmax(dim=-1)
    if k > 0:
        # Save pending target hidden states for the next draft call.
        pending_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)
        pending_positions = slots[None, :].expand(batch, width)
        pending_counts = list(lengths)
        draft_lengths = [0] * batch
        draft_width = 0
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

    while not all(done):
        stats["steps"] += 1
        stats["target_valid_slot_steps"] += sum(lengths)
        stats["target_allocated_slot_steps"] += batch * width
        # Anchor followed by K mask tokens.
        block = torch.full((batch, verify_size), draft.mask_token_id if k > 0 else 0, dtype=torch.long, device=device)
        block[:, 0] = anchor
        block_positions = lengths_t[:, None] + block_offsets[None, :]
        if k > 0:
            start = clock()
            stats["draft_valid_slot_steps"] += sum(draft_lengths)
            stats["draft_allocated_slot_steps"] += batch * draft_width
            pending = pending_hidden.shape[1]
            # Draft keys: cached context, pending states, then the new block.
            context_valid = torch.cat([draft_valid, _prefix_mask(pending_counts, pending, device)], dim=1)
            noise_embedding = target.model.embed_tokens(block)
            draft_hidden = draft(target_hidden=pending_hidden, noise_embedding=noise_embedding,
                                 position_ids=torch.cat([pending_positions, block_positions], dim=1),
                                 past_key_values=cache_draft, use_cache=True,
                                 attention_mask=_draft_mask(context_valid, verify_size, draft.config._attn_implementation,
                                                            noise_embedding.dtype),
                                 is_causal=False)
            block[:, 1:] = target.lm_head(draft_hidden[:, -k:, :]).argmax(dim=-1)
            middle = clock()
            stats["draft_s"] += middle - start
            stats["draft_gpu_wait_s"] += clock.waited
            stats["draft_pending_slot_steps"] += batch * pending
            stats["draft_peak_slots"] = max(stats["draft_peak_slots"], batch * (draft_width + pending + verify_size))
            if not stats["draft_slot_bytes"]:
                stats["draft_slot_bytes"] = slot_bytes(cache_draft)
            # Discard the draft block, retaining only context.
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

        start = clock()
        attention = torch.cat([valid.long(), torch.ones((batch, verify_size), dtype=torch.long, device=device)], dim=1)
        output = target(input_ids=block, attention_mask=attention, position_ids=block_positions,
                        cache_position=torch.arange(width, width + verify_size, device=device),
                        past_key_values=cache_target, use_cache=True, output_hidden_states=k > 0)
        posterior = output.logits.argmax(dim=-1)  # Target predictions for the next token at each position.
        stats["verify_s"] += clock() - start
        stats["verify_gpu_wait_s"] += clock.waited
        stats["target_peak_slots"] = max(stats["target_peak_slots"], batch * (width + verify_size))
        if k > 0:
            # Count consecutive matches before the first mismatch.
            accepted = (block[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)
        else:
            accepted = torch.zeros(batch, dtype=torch.long, device=device)

        # Keep the anchor and accepted drafts; finished sequences keep no new slots.
        keep = [0] * batch
        posterior_list, accepted_list = posterior.tolist(), accepted.tolist()
        for b in range(batch):
            if done[b]:
                continue
            new = posterior_list[b][:accepted_list[b] + 1]  # Accepted drafts plus one target token.
            emitted[b].extend(new)
            tokens_per_step[b].append(len(new))
            if any(token in stop_set for token in new) or len(emitted[b]) >= limits[b]:
                done[b] = True
            else:
                keep[b] = len(new)
        if all(done):
            break

        start = clock()
        anchor = posterior[rows, accepted]
        if k > 0:
            # Save accepted hidden states (compact) or the full block (masked) for the next draft.
            pending_counts = keep
            count = max(keep) if compacting else verify_size
            pending_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids, count)
            pending_positions = block_positions[:, :count]
        del output
        if compacting:
            lengths, moved = compact(cache_target, width, lengths, keep)
            width = max(lengths)
            valid = _prefix_mask(lengths, width, device)
            stats["target_moved_slots"] += moved
            stats["target_removed_slots"] += batch * verify_size - sum(keep)
        else:
            # Retain rejected slots and extend the validity mask.
            lengths = [length + count for length, count in zip(lengths, keep)]
            width += verify_size
            valid = torch.cat([valid, _prefix_mask(keep, verify_size, device)], dim=1)
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        stats["target_compaction_s"] += clock() - start

    stats["target_final_valid_slots"] = sum(lengths)
    stats["target_final_allocated_slots"] = batch * width
    outputs = [truncate(emitted[b], limits[b], stop_set) for b in range(batch)]
    return outputs, tokens_per_step, stats
