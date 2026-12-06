"""NVML sampling, estimated memory traffic, and CUDA synchronization wait times."""
import os
import threading
import time

GB = 1e9
MB = 2 ** 20  # MiB, as in run.py.
PHASES = ("prefill", "draft", "verify")
PHASE_UNITS = {"prefill": "per_batch", "draft": "per_step", "verify": "per_step"}
NVML_COLUMNS = ("nvml_gpu_util_pct", "nvml_memory_util_pct", "nvml_min_memory_free_mb", "nvml_samples")
PHASE_COLUMNS = tuple(column for phase in PHASES for column in
                      (f"{phase}_gb_moved_{PHASE_UNITS[phase]}", f"{phase}_bandwidth_gb_per_s", f"{phase}_gpu_wait_pct"))
COLUMNS = NVML_COLUMNS + PHASE_COLUMNS



def _linear_traffic(linears):
    return {"weight_bytes": sum(m.weight.numel() * m.weight.element_size() for m in linears),
            "activation_bytes_per_token": sum((m.in_features + m.out_features) * m.weight.element_size() for m in linears)}


def _kv_traffic(config):
    """KV traffic factor: 2 for cache append, 1+g for repeat_kv, and g for attention reads. Without grouping, the factor is 3."""
    heads = config.num_attention_heads
    groups = heads // (getattr(config, "num_key_value_heads", None) or heads)
    return {"kv_groups": groups, "kv_traffic_factor": 3 + 2 * groups if groups > 1 else 3}


def _probe_draft(target, draft):
    """Use three small forwards to estimate linear-layer traffic per context and block token."""
    import torch
    from transformers import DynamicCache
    from spec_decode import _draft_mask
    linears = [m for m in draft.modules() if isinstance(m, torch.nn.Linear)]
    if not linears:
        raise ValueError("the draft has no torch.nn.Linear layers")
    parameter = next(draft.parameters())
    device, dtype = parameter.device, parameter.dtype
    context_dim = len(draft.target_layer_ids) * target.config.hidden_size
    rows = {}

    def record(module, args, output):
        rows[module] = rows.get(module, 0) + output.numel() // module.out_features

    def run(context, block):
        rows.clear()
        draft(target_hidden=torch.zeros((1, context, context_dim), dtype=dtype, device=device),
              noise_embedding=torch.zeros((1, block, draft.config.hidden_size), dtype=dtype, device=device),
              position_ids=torch.arange(context + block, device=device)[None, :],
              past_key_values=DynamicCache(), use_cache=True,
              attention_mask=_draft_mask(torch.ones((1, context), dtype=torch.bool, device=device), block,
                                         draft.config._attn_implementation, dtype),
              is_causal=False)
        return (sum((m.in_features + m.out_features) * m.weight.element_size() * count for m, count in rows.items()),
                sum(m.weight.numel() * m.weight.element_size() for m in rows))

    hooks = [m.register_forward_hook(record) for m in linears]
    try:
        with torch.inference_mode():
            base, more_context, more_block = run(2, 3), run(5, 3), run(2, 7)
    finally:
        for hook in hooks:
            hook.remove()
    per_context, per_block = (more_context[0] - base[0]) / 3, (more_block[0] - base[0]) / 4
    if abs(base[0] - 2 * per_context - 3 * per_block) > 1e-6 * base[0]:
        raise ValueError("the draft's activation bytes are not linear in its context and block tokens")
    return {"weight_bytes": base[1], "activation_bytes_per_context_token": per_context,
            "activation_bytes_per_block_token": per_block}


def traffic_model(target, draft=None):
    """Count weight, linear activation, and KV traffic; omit other operations and allocator traffic. This is an estimate, not a hardware counter."""
    import torch

    def attempt(function):
        try:
            return function()
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def target_traffic():
        head = target.lm_head
        body = [m for m in target.model.modules() if isinstance(m, torch.nn.Linear) and m is not head]
        return {"body": _linear_traffic(body), "head": _linear_traffic([head]), **_kv_traffic(target.config)}

    return {"target": attempt(target_traffic),
            "draft": attempt(lambda: {**_probe_draft(target, draft), **_kv_traffic(draft.config)}) if draft is not None else None}



_ADDITIVE = ("steps", "prefill_s", "draft_s", "verify_s", "prefill_gpu_wait_s", "draft_gpu_wait_s", "verify_gpu_wait_s",
             "prefill_slots", "target_allocated_slot_steps", "draft_allocated_slot_steps", "draft_pending_slot_steps")


def merge_raw(raws):
    """Sum batch counters, excluding fields missing from any batch."""
    raws = list(raws)
    merged = {"batch_size": raws[0].get("batch_size"), "k": raws[0].get("k"), "batches": len(raws),
              "target_slot_bytes": max(raw.get("target_slot_bytes", 0) for raw in raws),
              "draft_slot_bytes": max(raw.get("draft_slot_bytes", 0) for raw in raws)}
    for key in _ADDITIVE:
        if all(key in raw for raw in raws):
            merged[key] = sum(raw[key] for raw in raws)
    return merged


def workload(raw, traffic):
    """Estimate per-phase calls and bytes moved from the raw slot counters. Masked slots count as allocated slots."""
    target, draft = traffic["target"], traffic.get("draft")
    if "error" in target:
        return {}
    body, head = target["body"], target["head"]
    batch, k, steps, batches = raw["batch_size"], raw["k"], raw.get("steps", 0), raw.get("batches", 1)
    block = steps * batch * (k + 1)
    phases = {}
    if "prefill_slots" in raw:
        tokens, rows = raw["prefill_slots"], batch * batches
        phases["prefill"] = {
            "calls": batches,
            "weight_bytes": batches * (body["weight_bytes"] + head["weight_bytes"])
                            + tokens * body["activation_bytes_per_token"] + rows * head["activation_bytes_per_token"],
            # No existing cache before prefill.
            "kv_bytes": (target["kv_traffic_factor"] - 1) * raw.get("target_slot_bytes", 0) * tokens}
    if k > 0 and steps and draft and "error" not in draft and "draft_pending_slot_steps" in raw:
        context, rows = raw["draft_pending_slot_steps"], steps * batch * k
        slots = raw.get("draft_allocated_slot_steps", 0) + context + block
        phases["draft"] = {
            "calls": steps,
            "weight_bytes": steps * (draft["weight_bytes"] + head["weight_bytes"])
                            + context * draft["activation_bytes_per_context_token"]
                            + block * draft["activation_bytes_per_block_token"] + rows * head["activation_bytes_per_token"],
            "kv_bytes": draft["kv_traffic_factor"] * raw.get("draft_slot_bytes", 0) * slots}
    if steps and "target_allocated_slot_steps" in raw:
        slots = raw["target_allocated_slot_steps"] + block
        phases["verify"] = {
            "calls": steps,
            "weight_bytes": steps * (body["weight_bytes"] + head["weight_bytes"])
                            + block * (body["activation_bytes_per_token"] + head["activation_bytes_per_token"]),
            "kv_bytes": target["kv_traffic_factor"] * raw.get("target_slot_bytes", 0) * slots}
    return phases


def summarize(batches, traffic=None):
    """Aggregate profiling metrics over batches. NVML averages are weighted by sample count. Final sync wait is a lower bound on GPU backlog."""
    batches = list(batches)
    summary = dict.fromkeys(COLUMNS)
    windows = [row["nvml"] for row in batches if row.get("nvml")]
    samples = sum(window["samples"] for window in windows)
    if samples:
        def mean(key):
            known = [window for window in windows if window.get(key) is not None]
            count = sum(window["samples"] for window in known)
            return sum(window[key] * window["samples"] for window in known) / count if count else None
        free = [window["min_memory_free_bytes"] for window in windows if window.get("min_memory_free_bytes") is not None]
        summary.update(nvml_gpu_util_pct=mean("gpu_util_pct"), nvml_memory_util_pct=mean("memory_util_pct"),
                       nvml_min_memory_free_mb=min(free) / MB if free else None, nvml_samples=samples)
    raws = [row["cache_stats"]["raw"] for row in batches if row.get("cache_stats")]
    if raws:
        merged = merge_raw(raws)
        for phase in PHASES:
            if merged.get(f"{phase}_s") and f"{phase}_gpu_wait_s" in merged:
                summary[f"{phase}_gpu_wait_pct"] = 100.0 * merged[f"{phase}_gpu_wait_s"] / merged[f"{phase}_s"]
        known = traffic and merged["batch_size"] is not None and merged["k"] is not None
        for phase, load in (workload(merged, traffic) if known else {}).items():
            moved = load["weight_bytes"] + load["kv_bytes"]
            summary[f"{phase}_gb_moved_{PHASE_UNITS[phase]}"] = moved / load["calls"] / GB
            if merged.get(f"{phase}_s"):
                summary[f"{phase}_bandwidth_gb_per_s"] = moved / merged[f"{phase}_s"] / GB
    return summary



class NvmlSampler:
    """Poll one GPU on a background thread. Use mark() and window() to collect batch samples."""

    def __init__(self, nvml, handle, interval_s=0.1):
        self.nvml, self.handle, self.interval_s = nvml, handle, interval_s
        self._samples, self._lock, self._stop = [], threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._poll, name="nvml-sampler", daemon=True)
        self._thread.start()

    def _read(self):
        utilization = _query(self.nvml, self.handle, "nvmlDeviceGetUtilizationRates")
        memory = _query(self.nvml, self.handle, "nvmlDeviceGetMemoryInfo")
        return {"time": time.perf_counter(),
                "gpu_util_pct": utilization.gpu if utilization is not None else None,
                "memory_util_pct": utilization.memory if utilization is not None else None,
                "memory_free_bytes": memory.free if memory is not None else None}

    def _poll(self):
        while not self._stop.wait(self.interval_s):
            sample = self._read()
            with self._lock:
                self._samples.append(sample)

    def mark(self):
        return time.perf_counter()

    def window(self, start):
        """Aggregate samples since start; poll once if the interval was too short."""
        end = time.perf_counter()
        with self._lock:
            samples = [sample for sample in self._samples if start <= sample["time"] <= end]
            self._samples = [sample for sample in self._samples if sample["time"] > end]
        if not samples:
            samples = [self._read()]

        def values(key):
            return [sample[key] for sample in samples if sample[key] is not None]

        def mean(key):
            return sum(values(key)) / len(values(key)) if values(key) else None

        return {"samples": len(samples), "duration_s": end - start,
                "gpu_util_pct": mean("gpu_util_pct"), "max_gpu_util_pct": max(values("gpu_util_pct"), default=None),
                "memory_util_pct": mean("memory_util_pct"), "max_memory_util_pct": max(values("memory_util_pct"), default=None),
                "min_memory_free_bytes": min(values("memory_free_bytes"), default=None)}

    def close(self):
        self._stop.set()
        self._thread.join()
        try:
            self.nvml.nvmlShutdown()  # Pair with nvmlInit in open_sampler.
        except self.nvml.NVMLError:
            pass


def _query(nvml, handle, name, *args):
    try:
        return getattr(nvml, name)(handle, *args)
    except (AttributeError, nvml.NVMLError):
        return None


def open_sampler(device, interval_s=0.1):
    """Return (sampler, manifest info). Use UUID to account for CUDA_VISIBLE_DEVICES. Sampling failures do not abort a run."""
    try:
        import pynvml
    except ImportError as exc:
        return None, {"available": False, "error": f"{exc}; pip install nvidia-ml-py"}
    try:
        import torch
        device = torch.device(device)
        pynvml.nvmlInit()
        try:
            uuid = str(torch.cuda.get_device_properties(device).uuid)
            handle, lookup = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"), "uuid"
        except (AttributeError, pynvml.NVMLError):  # Fall back to device index if UUID lookup fails.
            handle, lookup = pynvml.nvmlDeviceGetHandleByIndex(device.index or 0), "index"
        processes = _query(pynvml, handle, "nvmlDeviceGetComputeRunningProcesses")
        memory = _query(pynvml, handle, "nvmlDeviceGetMemoryInfo")
        info = {"available": True, "interval_s": interval_s, "device_lookup": lookup,
                "name": _text(_query(pynvml, handle, "nvmlDeviceGetName")),
                "driver": _text(pynvml.nvmlSystemGetDriverVersion()),
                "memory_total_mb": memory.total / MB if memory is not None else None,
                # Other GPU processes affect measurements; PIDs may differ inside containers.
                "other_compute_processes": sum(p.pid != os.getpid() for p in processes) if processes is not None else None}
        return NvmlSampler(pynvml, handle, interval_s), info
    except Exception as exc:  # Sampling failures must not abort inference.
        return None, {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _text(value):
    return value.decode() if isinstance(value, bytes) else value
