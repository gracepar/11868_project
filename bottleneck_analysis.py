"""Fit verification time against block size and KV-cache size using least squares. The fit is descriptive, not causal."""
import argparse
import json
from pathlib import Path

import make_table

MIB = 2 ** 20
GB = 1e9


def solve(matrix, vector):
    # gaussian elimination w/ partial pivoting; None if singular. tiny systems only, no numpy
    n = len(vector)
    rows = [list(row) + [value] for row, value in zip(matrix, vector)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda r: abs(rows[r][column]))
        if abs(rows[pivot][column]) < 1e-12 * max(1.0, max(abs(x) for row in rows for x in row[:n])):
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(n):
            if r != column:
                factor = rows[r][column] / rows[column][column]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[column])]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def least_squares(features, targets):
    # normal equations
    width = len(features[0])
    gram = [[sum(row[i] * row[j] for row in features) for j in range(width)] for i in range(width)]
    moment = [sum(row[i] * target for row, target in zip(features, targets)) for i in range(width)]
    return solve(gram, moment)


def verify_points(settings):
    """Return (setting, tokens per forward, KV GB per forward), including the appended block."""
    points = []
    for row in settings:
        needed = [row.get(key) for key in ("verify_ms_per_step", "target_kv_cache_mean_mb", "mean_allocated_cache_slots")]
        if row.get("k") is None or any(value in (None, 0) for value in needed):
            continue
        tokens = row["batch_size"] * (row["k"] + 1)
        slots = row["mean_allocated_cache_slots"]
        points.append((row, tokens, row["target_kv_cache_mean_mb"] * MIB * (slots + tokens) / slots / GB))
    return points


def fit_verify(settings):
    """Fit the three-term model; return None for fewer than four points or a singular system."""
    points = verify_points(settings)
    if len(points) < 4:
        return None
    coefficients = least_squares([[1.0, tokens, kv] for _, tokens, kv in points],
                                 [row["verify_ms_per_step"] for row, _, _ in points])
    if coefficients is None:
        return None
    fixed, per_token, per_kv = coefficients
    measured = [row["verify_ms_per_step"] for row, _, _ in points]
    mean = sum(measured) / len(measured)
    rows = [{"setting": row, "tokens": tokens, "kv_gb": kv, "fixed_ms": fixed, "tokens_ms": per_token * tokens,
             "kv_ms": per_kv * kv, "residual_ms": row["verify_ms_per_step"] - fixed - per_token * tokens - per_kv * kv}
            for row, tokens, kv in points]
    spread = sum((value - mean) ** 2 for value in measured)
    return {"fixed_ms": fixed, "per_token_ms": per_token, "per_kv_gb_ms": per_kv, "rows": rows,
            "r2": 1 - sum(r["residual_ms"] ** 2 for r in rows) / spread if spread else None}


def read_traffic(root):
    # traffic model from the first manifest.json that has a usable one
    for path in sorted(Path(root).rglob("manifest.json")):
        traffic = (json.loads(path.read_text()).get("gpu_profile") or {}).get("traffic_model") or {}
        if "body" in traffic.get("target", {}):
            return traffic
    return None


def _cell(value, fmt="{:.1f}"):
    return fmt.format(value) if value is not None else ""


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _order(row):
    return row["batch_size"], row["k"] if row["k"] is not None else -1


def render(settings, traffic=None):
    settings = sorted(settings, key=_order)
    parts = ["# Bottleneck report", ""]
    fit = fit_verify(settings)
    parts += ["## Fit of the verification time", ""]
    if fit is None:
        parts += ["Not enough settings with cache metrics, or batch size, K and cache size do not vary "
                  "independently: no fit.", ""]
    else:
        parts += ["`verify_ms_per_step = fixed + per_token x B x (K+1) + per_kv_gb x KV cache GB`, least squares over "
                  f"{len(fit['rows'])} settings, R^2 = {_cell(fit['r2'], '{:.4f}')}:", "",
                  f"- fixed: **{fit['fixed_ms']:.2f} ms** per forward regardless of B and K (weights read once, "
                  "kernel launches, Python overhead)",
                  f"- per token fed to the target: **{fit['per_token_ms'] * 1000:.1f} us** (compute)",
                  f"- per GB of KV cache attended over: **{fit['per_kv_gb_ms']:.2f} ms** (memory traffic)"]
        if traffic and fit["per_kv_gb_ms"] > 0:
            factor = traffic["target"]["kv_traffic_factor"]
            parts += ["", f"The traffic model expects {factor} bytes moved per byte of KV cache, so the KV term corresponds "
                          f"to a memory bandwidth of {factor / fit['per_kv_gb_ms'] * 1000:.0f} GB/s."]
        parts += ["", "Milliseconds per verification step: measured, the three fitted terms, and what the fit misses.", "",
                  _table(["B", "K", "decode tok/s", "tokens / forward", "KV GB", "verify ms", "fixed", "tokens", "KV", "residual", "draft ms"],
                         [[str(r["setting"]["batch_size"]), str(r["setting"]["k"]),
                           _cell(r["setting"].get("decode_tokens_per_s_excluding_prefill")), str(r["tokens"]),
                           _cell(r["kv_gb"], "{:.2f}"), _cell(r["setting"]["verify_ms_per_step"]), _cell(r["fixed_ms"]),
                           _cell(r["tokens_ms"]), _cell(r["kv_ms"]), _cell(r["residual_ms"], "{:+.1f}"),
                           _cell(r["setting"].get("draft_ms_per_step"))] for r in fit["rows"]]), ""]

    profiled = [row for row in settings if row.get("nvml_samples") or row.get("verify_gb_moved_per_step") is not None
                or row.get("verify_gpu_wait_pct") is not None]
    parts += ["## GPU activity", ""]
    if not profiled:
        parts += ["This sweep has no GPU profiling columns (it was recorded before gpu_profile.py).", ""]
    else:
        parts += ["`GB moved` is the estimated memory traffic of one verification (weights, activations, KV cache) and "
                  "`GB/s` is that divided by the measured time. `GPU wait` is the share of the verification the host "
                  "spent blocked waiting for the GPU (near 0 means the host is the limit). NVML columns are device-wide "
                  "averages over the setting's batches, prefill included.", "",
                  _table(["B", "K", "verify ms", "GB moved", "GB/s", "GPU wait %", "draft ms", "draft GB/s",
                          "NVML GPU util %", "NVML memory util %", "min free MB", "NVML samples"],
                         [[str(row["batch_size"]), "generate()" if row["k"] is None else str(row["k"]),
                           _cell(row.get("verify_ms_per_step")), _cell(row.get("verify_gb_moved_per_step")),
                           _cell(row.get("verify_bandwidth_gb_per_s"), "{:.0f}"), _cell(row.get("verify_gpu_wait_pct")),
                           _cell(row.get("draft_ms_per_step")), _cell(row.get("draft_bandwidth_gb_per_s"), "{:.0f}"),
                           _cell(row.get("nvml_gpu_util_pct")), _cell(row.get("nvml_memory_util_pct")),
                           _cell(row.get("nvml_min_memory_free_mb"), "{:.0f}"), _cell(row.get("nvml_samples"), "{}")]
                          for row in profiled]), ""]
    return "\n".join(parts)


def write_report(root):
    root = Path(root)
    text = render(make_table.read_summaries(root), read_traffic(root))
    (root / "bottleneck.md").write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", help="Directory containing one result directory per (B, K) setting")
    args = parser.parse_args()
    print(write_report(args.sweep_dir))


if __name__ == "__main__":
    main()
