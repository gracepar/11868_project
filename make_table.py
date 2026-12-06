"""Combine sweep summaries into grid.csv and tables with B rows and K columns."""
import argparse
import csv
from pathlib import Path

METRICS = {
    "generation_tokens_per_s_including_prefill": ("End-to-end throughput (output tokens / s, prefill included)", "{:.1f}"),
    "decode_tokens_per_s_excluding_prefill": ("Decode-only throughput (output tokens after each request's first / s, "
                                              "prefill excluded)", "{:.1f}"),
    "prefill_time_pct": ("Prefill share of the wall time (%)", "{:.1f}"),
    "median_batch_wall_s": ("Median wall time per batch (s)", "{:.3f}"),
    "mean_tokens_per_step": ("Mean tokens committed per decode step (acceptance length + 1)", "{:.2f}"),
    "max_peak_allocated_gib": ("Peak allocated GPU memory (GiB)", "{:.2f}"),
    "mean_acceptance_length": ("Mean acceptance length (draft tokens accepted per decode step)", "{:.2f}"),
    "cache_utilization_pct": ("Target KV cache utilization (%, valid / allocated slots)", "{:.1f}"),
    "mean_valid_cache_slots": ("Mean valid target cache slots per decode step (whole batch)", "{:.0f}"),
    "mean_allocated_cache_slots": ("Mean allocated target cache slots per decode step (whole batch)", "{:.0f}"),
    "target_kv_cache_peak_mb": ("Peak target KV cache size (MB)", "{:.1f}"),
    "draft_kv_cache_peak_mb": ("Peak draft KV cache size (MB)", "{:.1f}"),
    "compaction_ms_per_step": ("Cache compaction time per decode step (ms, both caches)", "{:.3f}"),
    "verify_ms_per_step": ("Target verification time per decode step (ms)", "{:.2f}"),
    "verify_bandwidth_gb_per_s": ("Verification: estimated memory bandwidth (GB/s, estimated bytes moved / time)", "{:.0f}"),
    "verify_gpu_wait_pct": ("Verification: share of its time the host waited for the GPU (%)", "{:.1f}"),
    "nvml_gpu_util_pct": ("NVML GPU utilization (%, time with a kernel running)", "{:.1f}"),
    "nvml_memory_util_pct": ("NVML memory utilization (%, time with device memory being read or written)", "{:.1f}"),
    "nvml_min_memory_free_mb": ("Least free GPU memory seen by NVML (MB, device-wide)", "{:.0f}"),
}


def read_summaries(root):
    settings = []
    for path in sorted(Path(root).rglob("summary.csv")):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1:
            raise ValueError(f"{path}: expected exactly one summary row")
        row = {key: _number(value) for key, value in rows[0].items()}
        row["max_peak_allocated_gib"] = row["max_peak_allocated_bytes"] / 2**30
        row["path"] = str(path.parent)
        settings.append(row)
    if not settings:
        raise ValueError(f"No summary.csv found under {root}")
    return settings


def _number(value):
    if value in ("", "None"):
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def pivot(settings, metric):
    table = {}
    for row in settings:
        cell = table.setdefault(row["batch_size"], {})
        column = row["k"] if row["k"] is not None else "generate"
        if column in cell:
            raise ValueError(f"Duplicate setting B={row['batch_size']} K={column}: {row['path']} and {cell[column][1]} "
                             "(tabulate each cache strategy from its own sweep directory)")
        cell[column] = (row.get(metric), row["path"])
    return {b: {k: value for k, (value, _) in sorted(cell.items(), key=lambda item: (item[0] == "generate", item[0]))}
            for b, cell in sorted(table.items())}


def columns(table):
    seen = []
    for cell in table.values():
        for key in cell:
            if key not in seen:
                seen.append(key)
    return sorted(seen, key=lambda key: (key == "generate", key if key != "generate" else 0))


def render_markdown(table, metric):
    title, fmt = METRICS.get(metric, (metric, "{}"))
    keys = columns(table)
    header = ["Batch size"] + [f"K={key}" if key != "generate" else "generate()" for key in keys]
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for b, cell in table.items():
        values = [fmt.format(cell[key]) if cell.get(key) is not None else "" for key in keys]
        lines.append("| " + " | ".join([str(b)] + values) + " |")
    return "\n".join(lines) + "\n"


def write_csv(table, path):
    keys = columns(table)
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch_size"] + [f"K={key}" if key != "generate" else "generate" for key in keys])
        for b, cell in table.items():
            writer.writerow([b] + [cell.get(key, "") if cell.get(key) is not None else "" for key in keys])


def write_tables(root, metrics=tuple(METRICS)):
    root = Path(root)
    settings = read_summaries(root)
    fields = [key for key in settings[0] if key != "path"] + ["path"]
    with (root / "grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(settings, key=lambda r: (r["batch_size"], r["k"] if r["k"] is not None else -1)):
            writer.writerow({key: row.get(key) for key in fields})
    rendered = []
    for metric in metrics:
        if all(row.get(metric) is None for row in settings):
            continue  # Some metrics are unavailable for target_only or older runs.
        table = pivot(settings, metric)
        text = render_markdown(table, metric)
        (root / f"table-{metric}.md").write_text(text)
        write_csv(table, root / f"table-{metric}.csv")
        rendered.append(text)
    return "\n".join(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", help="Directory containing one result directory per (B, K) setting")
    parser.add_argument("--metrics", default=",".join(METRICS), help="Comma-separated summary.csv columns to tabulate")
    args = parser.parse_args()
    print(write_tables(args.sweep_dir, [m for m in args.metrics.split(",") if m]))


if __name__ == "__main__":
    main()
