"""Run one decoding configuration and save the timings and generated tokens."""
import argparse
import contextlib
import csv
import importlib.metadata
import json
import os
import platform
import statistics
import time
from pathlib import Path
import gpu_profile
from common import continuation, digest, load_requests

DRAFT_BLOCK_SIZE = 16
MAX_K = DRAFT_BLOCK_SIZE - 1
CACHE_STRATEGIES = ("compact", "masked")  # Keep dry-run independent of torch.
DEFAULT_CACHE_STRATEGY = "compact"


def validate_setting(method, batch_size, k):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch size must be a positive integer")
    if method == "dflash":
        if type(k) is not int or not 0 <= k <= MAX_K:
            raise ValueError(f"k must be an integer in [0, {MAX_K}] for dflash")
    elif k is not None:
        raise ValueError("k applies to --method dflash only")


def resolve_cache_strategy(method, cache_strategy):
    if method != "dflash":
        if cache_strategy is not None:
            raise ValueError("the cache strategy applies to --method dflash only")
        return None
    if cache_strategy is None:
        return DEFAULT_CACHE_STRATEGY
    if cache_strategy not in CACHE_STRATEGIES:
        raise ValueError(f"cache strategy must be one of {CACHE_STRATEGIES}")
    return cache_strategy


# Static batches run to completion.
def make_batches(requests, batch_size):
    if len(requests) % batch_size:
        raise ValueError(f"{len(requests)} requests do not divide into batches of {batch_size}; "
                         "use a request file whose length is a multiple of every batch size")
    return [requests[i:i + batch_size] for i in range(0, len(requests), batch_size)]


def validate_config_options(cfg):
    # Optional long-context settings; defaults preserve old config hashes.
    for key in ("sdpa_repeat_kv", "expandable_segments"):
        if type(cfg.get(key, False)) is not bool:
            raise ValueError(f"{key} must be a boolean")


def load_models(cfg, method):
    validate_config_options(cfg)
    if cfg.get("expandable_segments", False):
        # Set before CUDA initialization.
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Use --dry-run on a machine without one.")
    if cfg["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bf16")
    dtype = getattr(torch, cfg["dtype"])
    # Disable TF32 for fp32 comparisons.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg["seed"])
    if cfg.get("sdpa_repeat_kv", False):
        # Force repeat_kv to avoid SDPA materializing quadratic attention scores for long fp32 prompts.
        import transformers.integrations.sdpa_attention as hf_sdpa
        hf_sdpa.use_gqa_in_sdpa = lambda attention_mask, key: False
    # Resolve revisions to commit SHAs.
    api = HfApi()
    target_sha = api.model_info(cfg["target_model"], revision=cfg["target_revision"]).sha
    draft_sha = api.model_info(cfg["draft_model"], revision=cfg["draft_revision"]).sha
    tokenizer = AutoTokenizer.from_pretrained(cfg["target_model"], revision=target_sha)
    target = AutoModelForCausalLM.from_pretrained(
        cfg["target_model"], revision=target_sha, dtype=dtype,
        attn_implementation=cfg["attention_backend"]).to("cuda:0").eval()
    # Override checkpoint sampling defaults for greedy decoding.
    target.generation_config.do_sample = False
    target.generation_config.temperature = None
    target.generation_config.top_k = None
    target.generation_config.top_p = None
    draft = None
    if method == "dflash":
        from spec_decode import check_draft
        draft = AutoModel.from_pretrained(
            cfg["draft_model"], revision=draft_sha, code_revision=draft_sha,
            trust_remote_code=True, dtype=dtype,
            attn_implementation=cfg["attention_backend"]).to("cuda:0").eval()
        check_draft(draft)
        if draft.block_size != DRAFT_BLOCK_SIZE:
            raise RuntimeError(f"draft block_size is {draft.block_size}, expected {DRAFT_BLOCK_SIZE}")
    eos = target.generation_config.eos_token_id
    stop_ids = eos if isinstance(eos, list) else [eos if eos is not None else tokenizer.eos_token_id]
    if any(token is None for token in stop_ids):
        raise ValueError("No valid EOS IDs")
    traffic = gpu_profile.traffic_model(target, draft)
    print(f"Memory traffic model: {json.dumps(traffic)}", flush=True)
    return {"tokenizer": tokenizer, "target": target, "draft": draft, "stop_ids": stop_ids,
            "target_sha": target_sha, "draft_sha": draft_sha, "method": method, "device": "cuda:0",
            "gpu_traffic": traffic,
            "pad_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0],
            "encode": lambda messages: tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")[0].tolist()}


def run_once(models, cfg, requests, out, batch_size, k, cache_strategy=None, nvml=True):
    """Run one setting using preloaded models. The output directory must not exist."""
    import torch
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList
    import spec_decode
    method, tokenizer, target, draft, stop_ids = (models[key] for key in ("method", "tokenizer", "target", "draft", "stop_ids"))
    device = torch.device(models["device"])
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    class PrefillTimer(LogitsProcessor):
        # Record the first logits to separate prefill from decode in generate().

        def __init__(self):
            sync()
            self.start = time.perf_counter()
            self.prefill_s = None

        def __call__(self, input_ids, scores):
            if self.prefill_s is None:
                sync()
                self.prefill_s = time.perf_counter() - self.start
            return scores

    validate_setting(method, batch_size, k)
    cache_strategy = resolve_cache_strategy(method, cache_strategy)
    batches = make_batches(requests, batch_size)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    traffic = models.get("gpu_traffic") or gpu_profile.traffic_model(target, draft)
    if cuda and nvml:
        sampler, nvml_info = gpu_profile.open_sampler(device)
    else:
        sampler, nvml_info = None, {"available": False, "error": "disabled" if cuda else "not a CUDA device"}
    comparison = {"target_model": cfg["target_model"], "target_revision": models["target_sha"],
                  "dtype": cfg["dtype"], "attention_backend": cfg["attention_backend"],
                  "enable_thinking": False, "do_sample": False, "stop_ids": stop_ids}
    if cfg.get("sdpa_repeat_kv", False):
        comparison["sdpa_repeat_kv"] = True  # Preserve old comparison hashes when unset.
    manifest = {"config": cfg, "method": method, "batch_size": batch_size, "k": k, "comparison": comparison,
                "target_revision": models["target_sha"], "draft_revision": models["draft_sha"],
                "request_file_hash": digest(requests), "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if cuda else None, "cuda": torch.version.cuda if cuda else None,
                "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate")},
                "draft_block_size": DRAFT_BLOCK_SIZE if draft else None,
                "cache_strategy": cache_strategy,
                "gpu_profile": {"traffic_model": traffic, "nvml": nvml_info},
                "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "notes": "static batching in file order; per-batch timing includes prefill; "
                         "peak memory includes the draft weights for every dflash setting (also k=0)"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def encode(row):
        ids = models["encode"](row["messages"])
        limit = row.get("max_new_tokens", cfg["max_new_tokens"])
        # Allow space for the last verification block.
        ceiling = min(cfg["max_total_tokens"], target.config.max_position_embeddings,
                      draft.config.max_position_embeddings if draft else target.config.max_position_embeddings)
        if len(ids) + limit + DRAFT_BLOCK_SIZE > ceiling:
            raise ValueError(f"{row['request_id']}: input + output + block exceeds {ceiling}; no truncation performed")
        return ids, limit

    def generate(prompts, limits):
        with torch.inference_mode():
            if method == "dflash":
                outputs, steps, stats = spec_decode.generate(target, draft, prompts, limits, stop_ids, k,
                                                             models["pad_id"], cache_strategy)
                return outputs, steps, stats, stats["prefill_s"]
            ids, mask = spec_decode.left_pad(prompts, models["pad_id"], device)
            settings = GenerationConfig(do_sample=False, max_new_tokens=max(limits), use_cache=True,
                                        eos_token_id=stop_ids, pad_token_id=models["pad_id"],
                                        bos_token_id=tokenizer.bos_token_id)
            timer = PrefillTimer()
            generated = target.generate(input_ids=ids, attention_mask=mask, generation_config=settings,
                                        logits_processor=LogitsProcessorList([timer]))
            # Finished rows are padded after EOS.
            outputs = [spec_decode.truncate(generated[b, ids.shape[1]:].tolist(), limits[b], set(stop_ids))
                       for b in range(len(prompts))]
            return outputs, [None] * len(prompts), None, timer.prefill_s

    encoded = [[encode(row) for row in batch] for batch in batches]
    for _ in range(cfg["warmup_requests"]):
        prompts, limits = zip(*encoded[0])
        generate(list(prompts), [min(limit, 16) for limit in limits])
    sync()
    rows = []
    with (out / "requests.jsonl").open("w") as stream, contextlib.closing(sampler) if sampler else contextlib.nullcontext():
        for repeat in range(cfg["repeats"]):
            for index, batch in enumerate(batches):
                prompts, limits = (list(items) for items in zip(*encoded[index]))
                batch_rows = [{"request_id": request["request_id"], "dataset": request.get("dataset"), "repeat": repeat,
                               "method": method, "batch_size": batch_size, "k": k, "cache_strategy": cache_strategy,
                               "batch_index": index,
                               "comparison_hash": digest(comparison),
                               "stop_ids": stop_ids, "error": None, "output_token_ids": [],
                               "prompt_token_ids": prompts[b], "max_new_tokens": limits[b]}
                              for b, request in enumerate(batch)]
                try:
                    sync()
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    mark = sampler.mark() if sampler else None
                    start = time.perf_counter()
                    outputs, steps, stats, prefill = generate(prompts, limits)
                    sync()
                    wall = time.perf_counter() - start
                    device_stats = sampler.window(mark) if sampler else None
                    peak_allocated = torch.cuda.max_memory_allocated() if cuda else 0
                    peak_reserved = torch.cuda.max_memory_reserved() if cuda else 0
                    cache = cache_metrics(stats, wall)
                    for b, row in enumerate(batch_rows):
                        tokens, reason = continuation(prompts[b] + outputs[b], prompts[b], limits[b], stop_ids)
                        row.update(generation_wall_s=wall, prefill_wall_s=prefill, decode_wall_s=wall - prefill,
                                   batch_output_tokens=sum(len(o) for o in outputs),
                                   peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                                   output_token_ids=tokens, finish_reason=reason,
                                   output_text=tokenizer.decode(tokens, skip_special_tokens=False),
                                   tokens_per_step=steps[b], cache_stats=cache, nvml=device_stats,
                                   accepted_draft_tokens=sum(n - 1 for n in steps[b]) if steps[b] is not None else None)
                except Exception as exc:
                    for row in batch_rows:
                        row.update(error=f"{type(exc).__name__}: {exc}", finish_reason="error")
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    raise
                for row in batch_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.extend(batch_rows)
                print(f"{method} B={batch_size} K={k}{f' {cache_strategy}' if cache_strategy else ''} repeat={repeat} batch={index}: "
                      f"{batch_rows[0]['batch_output_tokens']} tokens, {wall:.3f}s (prefill {prefill:.3f}s)", flush=True)
    summary = summarize(rows, traffic)
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, indent=2))
    return summary


MB = 2 ** 20  # *_mb fields use MiB.

CACHE_COLUMNS = ("target_kv_cache_mean_mb", "target_kv_cache_peak_mb", "draft_kv_cache_mean_mb", "draft_kv_cache_peak_mb",
                 "mean_valid_cache_slots", "mean_allocated_cache_slots", "cache_utilization_pct",
                 "draft_cache_utilization_pct", "compaction_ms_per_step", "compaction_time_pct",
                 "verify_ms_per_step", "draft_ms_per_step")


def _ratio(numerator, denominator, scale=1.0):
    return scale * numerator / denominator if denominator else None


def cache_metrics(stats, wall):
    """Average slot counts over decode steps; retain raw counters for aggregation."""
    if stats is None:
        return None
    steps = stats["steps"]
    compaction_s = stats["target_compaction_s"] + stats["draft_compaction_s"]
    return {
        "decode_steps": steps,
        "target_kv_cache_mean_mb": _ratio(stats["target_allocated_slot_steps"] * stats["target_slot_bytes"], steps * MB),
        "target_kv_cache_peak_mb": stats["target_peak_slots"] * stats["target_slot_bytes"] / MB,
        "draft_kv_cache_mean_mb": _ratio(stats["draft_allocated_slot_steps"] * stats["draft_slot_bytes"], steps * MB),
        "draft_kv_cache_peak_mb": stats["draft_peak_slots"] * stats["draft_slot_bytes"] / MB,
        "mean_valid_cache_slots": _ratio(stats["target_valid_slot_steps"], steps),
        "mean_allocated_cache_slots": _ratio(stats["target_allocated_slot_steps"], steps),
        "cache_utilization_pct": _ratio(stats["target_valid_slot_steps"], stats["target_allocated_slot_steps"], 100.0),
        "draft_cache_utilization_pct": _ratio(stats["draft_valid_slot_steps"], stats["draft_allocated_slot_steps"], 100.0),
        "compaction_ms": 1000.0 * compaction_s,
        "compaction_ms_per_step": _ratio(compaction_s, steps, 1000.0),
        "compaction_time_pct": _ratio(compaction_s, wall, 100.0),
        "verify_ms": 1000.0 * stats["verify_s"],
        "verify_ms_per_step": _ratio(stats["verify_s"], steps, 1000.0),
        "draft_ms_per_step": _ratio(stats["draft_s"], steps, 1000.0),
        "prefill_ms": 1000.0 * stats["prefill_s"],
        "raw": stats,
    }


def summarize_cache(batches, total_wall):
    raws = [row["cache_stats"]["raw"] for row in batches if row.get("cache_stats")]
    if not raws:
        return dict.fromkeys(CACHE_COLUMNS)

    def total(key, weight=None):
        return sum(raw[key] * (raw[weight] if weight else 1) for raw in raws)

    steps = total("steps")
    compaction_s = total("target_compaction_s") + total("draft_compaction_s")
    return {
        "target_kv_cache_mean_mb": _ratio(total("target_allocated_slot_steps", "target_slot_bytes"), steps * MB),
        "target_kv_cache_peak_mb": max(raw["target_peak_slots"] * raw["target_slot_bytes"] for raw in raws) / MB,
        "draft_kv_cache_mean_mb": _ratio(total("draft_allocated_slot_steps", "draft_slot_bytes"), steps * MB),
        "draft_kv_cache_peak_mb": max(raw["draft_peak_slots"] * raw["draft_slot_bytes"] for raw in raws) / MB,
        "mean_valid_cache_slots": _ratio(total("target_valid_slot_steps"), steps),
        "mean_allocated_cache_slots": _ratio(total("target_allocated_slot_steps"), steps),
        "cache_utilization_pct": _ratio(total("target_valid_slot_steps"), total("target_allocated_slot_steps"), 100.0),
        "draft_cache_utilization_pct": _ratio(total("draft_valid_slot_steps"), total("draft_allocated_slot_steps"), 100.0),
        "compaction_ms_per_step": _ratio(compaction_s, steps, 1000.0),
        "compaction_time_pct": _ratio(compaction_s, total_wall, 100.0),
        "verify_ms_per_step": _ratio(total("verify_s"), steps, 1000.0),
        "draft_ms_per_step": _ratio(total("draft_s"), steps, 1000.0),
    }


def summarize(rows, traffic=None):
    """Aggregate request rows, counting batch metrics once. Decode throughput excludes prefill time and the first output token."""
    batches = {}
    for row in rows:
        batches.setdefault((row["repeat"], row["batch_index"]), row)
    walls = [row["generation_wall_s"] for row in batches.values()]
    prefills = [row.get("prefill_wall_s") for row in batches.values()]
    prefill_s = sum(prefills) if all(value is not None for value in prefills) else None
    decode_s = sum(walls) - prefill_s if prefill_s is not None else None
    output_tokens = sum(len(row["output_token_ids"]) for row in rows)
    decode_tokens = sum(max(len(row["output_token_ids"]) - 1, 0) for row in rows)
    steps = [n for row in rows if row.get("tokens_per_step") is not None for n in row["tokens_per_step"]]
    peak = max(row["peak_allocated_bytes"] for row in rows)
    summary = {"method": rows[0]["method"], "batch_size": rows[0]["batch_size"], "k": rows[0]["k"],
               "cache_strategy": rows[0].get("cache_strategy"), "measurements": len(rows), "batches": len(batches), "output_tokens": output_tokens,
               "total_generation_wall_s": sum(walls),
               "generation_tokens_per_s_including_prefill": output_tokens / sum(walls),
               "total_prefill_wall_s": prefill_s, "total_decode_wall_s": decode_s,
               "decode_output_tokens": decode_tokens if prefill_s is not None else None,
               "decode_tokens_per_s_excluding_prefill": _ratio(decode_tokens, decode_s),
               "prefill_time_pct": _ratio(prefill_s, sum(walls), 100.0) if prefill_s is not None else None,
               "median_batch_wall_s": statistics.median(walls),
               "mean_tokens_per_step": statistics.fmean(steps) if steps else None,
               "mean_acceptance_length": statistics.fmean(steps) - 1 if steps else None,
               "decode_steps": len(steps) if steps else None,
               "max_peak_allocated_bytes": peak, "peak_gpu_memory_mb": peak / MB}
    summary.update(summarize_cache(batches.values(), sum(walls)))
    summary.update(gpu_profile.summarize(batches.values(), traffic))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--requests", default="data/smoke.jsonl")
    parser.add_argument("--method", choices=["target_only", "dflash"], required=True)
    parser.add_argument("--batch-size", type=int, default=1, help="Requests decoded together (static batching)")
    parser.add_argument("--k", type=int, help=f"Draft tokens verified per step, 0..{MAX_K}; dflash only (default {MAX_K})")
    parser.add_argument("--cache-strategy", choices=CACHE_STRATEGIES,
                        help=f"dflash only: compact removes rejected draft slots from the KV caches, masked keeps and "
                             f"masks them (default {DEFAULT_CACHE_STRATEGY})")
    parser.add_argument("--no-nvml", action="store_true",
                        help="Do not sample the GPU through NVML while the batches run (see gpu_profile.py)")
    parser.add_argument("--output", help="New result directory; existing directory is rejected")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    validate_config_options(cfg)
    requests = load_requests(args.requests)
    k = args.k if args.method == "dflash" and args.k is not None else (MAX_K if args.method == "dflash" else None)
    validate_setting(args.method, args.batch_size, k)
    try:
        cache_strategy = resolve_cache_strategy(args.method, args.cache_strategy)
    except ValueError as exc:
        parser.error(str(exc))
    batches = make_batches(requests, args.batch_size)
    if args.dry_run:
        print(json.dumps({"status": "validated_without_models", "method": args.method, "batch_size": args.batch_size,
                          "k": k, "cache_strategy": cache_strategy, "requests": len(requests), "batches": len(batches), "config_hash": digest(cfg)}, indent=2))
        return
    if not args.output:
        parser.error("--output is required for GPU execution")
    if Path(args.output).exists():
        parser.error(f"--output {args.output} already exists")
    models = load_models(cfg, args.method)
    run_once(models, cfg, requests, args.output, args.batch_size, k, cache_strategy, nvml=not args.no_nvml)


if __name__ == "__main__":
    main()
