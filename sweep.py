"""Run a B x K grid with one model load. Resume completed sweeps and skip larger K after an OOM at the same B."""
import argparse
import gc
import json
import time
from pathlib import Path
import bottleneck_analysis
import make_table
from common import digest, load_requests
from run import load_models, make_batches, resolve_cache_strategy, run_once, validate_config_options, validate_setting

CONFIG = "config.json"
METHOD = "dflash"  # or target_only
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
KS = [0, 1, 3, 7, 11, 15]  # Ignored for target_only.
CACHE_STRATEGY = "compact"  # Use separate result directories for each cache strategy.
NVML = True
RESULTS = "results"


def output_dir(requests_path):
    return Path(RESULTS) / Path(requests_path).stem


def int_list(text):
    try:
        return [int(item) for item in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", default="data/generated/gsm8k.jsonl")
    parser.add_argument("--config", default=CONFIG, help=f"default {CONFIG}")
    parser.add_argument("--batch-sizes", type=int_list, default=BATCH_SIZES, help=f"comma-separated, default {BATCH_SIZES}")
    parser.add_argument("--ks", type=int_list, default=KS, help=f"comma-separated (dflash only), default {KS}")
    parser.add_argument("--dry-run", action="store_true", help="validate config, request file and grid; don't load models")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    validate_config_options(cfg)
    requests = load_requests(args.requests)
    batch_sizes = args.batch_sizes
    ks = args.ks if METHOD == "dflash" else [None]
    cache_strategy = resolve_cache_strategy(METHOD, CACHE_STRATEGY if METHOD == "dflash" else None)
    grid = []
    for batch_size in batch_sizes:
        for k in ks:
            grid.append((batch_size, k))
    for batch_size, k in grid:
        validate_setting(METHOD, batch_size, k)
        make_batches(requests, batch_size)
    root = output_dir(args.requests)
    if args.dry_run:
        print(json.dumps({"status": "validated_without_models", "method": METHOD, "config": args.config,
                          "requests": len(requests), "batch_sizes": batch_sizes, "ks": ks,
                          "cache_strategy": cache_strategy, "output": str(root), "config_hash": digest(cfg)}, indent=2))
        return
    sweep = {"config": cfg, "config_path": args.config, "method": METHOD, "requests": args.requests,
             "request_file_hash": digest(requests), "batch_sizes": batch_sizes, "ks": ks,
             "cache_strategy": cache_strategy, "nvml": NVML}
    same = ("config", "method", "request_file_hash", "cache_strategy")
    if (root / "sweep.json").exists():
        old = json.loads((root / "sweep.json").read_text())
        changed = [key for key in same if old.get(key) != sweep[key]]
        if changed:
            raise SystemExit(f"{root}/sweep.json differs in {changed}; move or delete {root} to start a new sweep")
    root.mkdir(parents=True, exist_ok=True)
    (root / "sweep.json").write_text(json.dumps(sweep, indent=2))
    todo = []
    for batch_size, k in grid:
        out = root / f"B{batch_size}-K{k}"
        if (out / "summary.csv").exists():
            print(f"skip {out}: already done", flush=True)
            continue
        if out.exists():
            moved = out.with_name(f"{out.name}.incomplete-{time.strftime('%Y%m%d-%H%M%S')}")
            out.rename(moved)
            print(f"{out} has no summary.csv (interrupted); moved to {moved}", flush=True)
        todo.append((batch_size, k, out))
    if todo:
        import torch
        models = load_models(cfg, METHOD)
    oom_batch_sizes = set()
    for batch_size, k, out in todo:
        if batch_size in oom_batch_sizes and k:
            print(f"skip {out}: B={batch_size} already ran out of memory at a smaller K", flush=True)
            continue
        try:
            run_once(models, cfg, requests, out, batch_size, k, cache_strategy, nvml=NVML)
        except torch.OutOfMemoryError as error:
            oom_batch_sizes.add(batch_size)
            moved = out.with_name(f"{out.name}.oom-{time.strftime('%Y%m%d-%H%M%S')}")
            if out.exists():
                out.rename(moved)
            print(f"OUT OF MEMORY at B={batch_size} K={k}: {str(error).splitlines()[0]}; "
                  f"partial output in {moved}; continuing", flush=True)
            del error
            gc.collect()
            torch.cuda.empty_cache()
    print(make_table.write_tables(root))
    print(bottleneck_analysis.write_report(root))


if __name__ == "__main__":
    main()
