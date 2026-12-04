"""Profiling and bottleneck analysis tests. Model tests use small CPU models."""
import csv
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import bottleneck_analysis as bottleneck
import gpu_profile
import make_table
from run import summarize

try:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import spec_decode
except ImportError:  # pragma: no cover
    torch = None

TRAFFIC = {"target": {"body": {"weight_bytes": 1000, "activation_bytes_per_token": 10},
                      "head": {"weight_bytes": 200, "activation_bytes_per_token": 2},
                      "kv_groups": 4, "kv_traffic_factor": 11},
           "draft": {"weight_bytes": 300, "activation_bytes_per_context_token": 1, "activation_bytes_per_block_token": 4,
                     "kv_groups": 1, "kv_traffic_factor": 3}}
RAW = {"batch_size": 2, "k": 3, "steps": 5, "prefill_s": 0.5, "draft_s": 0.1, "verify_s": 2.0,
       "prefill_gpu_wait_s": 0.4, "draft_gpu_wait_s": 0.0, "verify_gpu_wait_s": 0.5,
       "prefill_slots": 20, "target_slot_bytes": 8, "draft_slot_bytes": 2,
       "target_allocated_slot_steps": 150, "draft_allocated_slot_steps": 120, "draft_pending_slot_steps": 30,
       "target_compaction_s": 0.01, "draft_compaction_s": 0.01, "target_valid_slot_steps": 140,
       "draft_valid_slot_steps": 110, "target_peak_slots": 40, "draft_peak_slots": 40}


class WorkloadTests(unittest.TestCase):
    def test_workload_counts_bytes_per_phase(self):
        load = gpu_profile.workload(RAW, TRAFFIC)
        block = 5 * 2 * 4  # Verification token count.
        self.assertEqual(load["verify"], {"calls": 5, "weight_bytes": 5 * 1200 + block * 12, "kv_bytes": 11 * 8 * (150 + block)})
        self.assertEqual(load["prefill"], {"calls": 1, "weight_bytes": 1200 + 20 * 10 + 2 * 2, "kv_bytes": 10 * 8 * 20})
        slots = 120 + 30 + block  # Draft cache, pending states, and block.
        self.assertEqual(load["draft"], {"calls": 5, "weight_bytes": 5 * (300 + 200) + 30 * 1 + block * 4 + 30 * 2,
                                         "kv_bytes": 3 * 2 * slots})

    def test_phases_that_cannot_be_computed_are_left_out(self):
        self.assertNotIn("draft", gpu_profile.workload(dict(RAW, k=0), TRAFFIC))
        self.assertNotIn("draft", gpu_profile.workload(RAW, dict(TRAFFIC, draft=None)))
        self.assertNotIn("draft", gpu_profile.workload(RAW, dict(TRAFFIC, draft={"error": "test double"})))
        self.assertEqual(gpu_profile.workload(RAW, dict(TRAFFIC, target={"error": "x"})), {})
        # Legacy counters.
        old = {key: value for key, value in RAW.items() if key not in ("prefill_slots", "draft_pending_slot_steps")}
        self.assertEqual(set(gpu_profile.workload(old, TRAFFIC)), {"verify"})
        self.assertEqual(set(gpu_profile.workload(dict(RAW, steps=0), TRAFFIC)), {"prefill"})

    def test_merge_adds_counters_of_batches(self):
        merged = gpu_profile.merge_raw([RAW, dict(RAW, steps=7, verify_s=1.0, prefill_slots=30)])
        self.assertEqual((merged["steps"], merged["verify_s"], merged["prefill_slots"], merged["batches"]), (12, 3.0, 50, 2))
        self.assertEqual((merged["batch_size"], merged["k"], merged["target_slot_bytes"]), (2, 3, 8))
        self.assertEqual(gpu_profile.workload(merged, TRAFFIC)["prefill"]["calls"], 2)
        old = dict(RAW)
        del old["prefill_slots"]
        self.assertNotIn("prefill_slots", gpu_profile.merge_raw([RAW, old]))

    def test_summary_columns(self):
        nvml = {"samples": 3, "gpu_util_pct": 90.0, "memory_util_pct": 40.0, "min_memory_free_bytes": 8 * 2 ** 20}
        row = {"method": "dflash", "batch_size": 2, "k": 3, "repeat": 0, "batch_index": 0, "generation_wall_s": 3.0,
               "output_token_ids": [1, 2, 3], "tokens_per_step": [2], "peak_allocated_bytes": 10,
               "cache_stats": {"raw": RAW}, "nvml": nvml}
        other = dict(row, batch_index=1, nvml=dict(nvml, samples=1, gpu_util_pct=50.0, min_memory_free_bytes=6 * 2 ** 20))
        summary = summarize([row, dict(row), other], TRAFFIC)  # Count each batch only once.
        self.assertTrue(set(gpu_profile.COLUMNS) <= set(summary))
        self.assertAlmostEqual(summary["nvml_gpu_util_pct"], (3 * 90 + 50) / 4)
        self.assertEqual(summary["nvml_memory_util_pct"], 40.0)
        self.assertEqual(summary["nvml_min_memory_free_mb"], 6.0)
        self.assertEqual(summary["nvml_samples"], 4)
        load = gpu_profile.workload(gpu_profile.merge_raw([RAW, RAW]), TRAFFIC)
        moved = load["verify"]["weight_bytes"] + load["verify"]["kv_bytes"]
        self.assertAlmostEqual(summary["verify_gb_moved_per_step"], moved / 10 / 1e9)
        self.assertAlmostEqual(summary["verify_bandwidth_gb_per_s"], moved / 4.0 / 1e9)
        self.assertAlmostEqual(summary["prefill_gb_moved_per_batch"],
                               (load["prefill"]["weight_bytes"] + load["prefill"]["kv_bytes"]) / 2 / 1e9)
        self.assertIsNotNone(summary["draft_bandwidth_gb_per_s"])
        self.assertAlmostEqual(summary["verify_gpu_wait_pct"], 25.0)
        self.assertAlmostEqual(summary["prefill_gpu_wait_pct"], 80.0)
        self.assertEqual(summary["draft_gpu_wait_pct"], 0.0)
        # Wait time does not require a traffic model.
        partial = summarize([row])
        self.assertIsNone(partial["verify_bandwidth_gb_per_s"])
        self.assertAlmostEqual(partial["verify_gpu_wait_pct"], 25.0)
        bare = summarize([dict(row, nvml=None, cache_stats=None)], TRAFFIC)
        self.assertTrue(all(bare[column] is None for column in gpu_profile.COLUMNS))


class FakeNvml(types.SimpleNamespace):
    # Mock NVML queries.

    class NVMLError(Exception):
        pass

    def __init__(self):
        super().__init__(reads=0)

    def nvmlDeviceGetUtilizationRates(self, handle):
        self.reads += 1
        return types.SimpleNamespace(gpu=40 + 20 * (self.reads % 2), memory=10)

    def nvmlDeviceGetMemoryInfo(self, handle):
        return types.SimpleNamespace(total=48 * 2 ** 30, free=(30 - self.reads) * 2 ** 30)

    def nvmlShutdown(self):
        self.shut_down = True

    def nvmlInit(self):
        self.initialized = True

    def nvmlDeviceGetHandleByUUID(self, uuid):
        if uuid != "GPU-1234":
            raise self.NVMLError("not found")
        return "handle-by-uuid"

    def nvmlDeviceGetHandleByIndex(self, index):
        return f"handle-{index}"

    def nvmlDeviceGetName(self, handle):
        return b"Fake GPU"  # Older bindings return bytes.

    def nvmlSystemGetDriverVersion(self):
        return "1.2"

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [types.SimpleNamespace(pid=os.getpid()), types.SimpleNamespace(pid=-1)]


class NvmlSamplerTests(unittest.TestCase):
    def sampler(self, nvml):
        sampler = gpu_profile.NvmlSampler(nvml, handle=object(), interval_s=3600)
        self.addCleanup(sampler.close)
        return sampler

    def test_window_aggregates_samples_of_its_span(self):
        sampler = self.sampler(FakeNvml())
        before = sampler._read()
        mark = sampler.mark()
        with sampler._lock:
            sampler._samples.extend([before, sampler._read(), sampler._read()])
        window = sampler.window(mark)
        self.assertEqual(window["samples"], 2)
        self.assertEqual((window["gpu_util_pct"], window["max_gpu_util_pct"]), (50.0, 60))
        self.assertEqual((window["memory_util_pct"], window["max_memory_util_pct"]), (10.0, 10))
        self.assertEqual(window["min_memory_free_bytes"], 27 * 2 ** 30)
        self.assertEqual(sampler._samples, [])

    def test_short_span_and_missing_queries(self):
        nvml = FakeNvml()
        nvml.nvmlDeviceGetMemoryInfo = mock.Mock(side_effect=nvml.NVMLError("not supported"))
        sampler = self.sampler(nvml)
        window = sampler.window(sampler.mark())  # Poll once for short windows.
        self.assertEqual(window["samples"], 1)
        self.assertEqual(window["gpu_util_pct"], 60.0)
        self.assertIsNone(window["min_memory_free_bytes"])

    def test_polling_thread_collects_samples_and_close_shuts_nvml_down(self):
        nvml = FakeNvml()
        sampler = gpu_profile.NvmlSampler(nvml, handle=object(), interval_s=0.005)
        mark = sampler.mark()
        while nvml.reads < 3:
            pass
        window = sampler.window(mark)
        sampler.close()
        self.assertGreaterEqual(window["samples"], 3)
        self.assertTrue(nvml.shut_down)
        self.assertFalse(sampler._thread.is_alive())


class ReportTests(unittest.TestCase):
    def write_sweep(self, root, extra=None):
        # Synthetic model: 30 + 0.25*tokens + 12*KV_GB.
        slot_bytes = 250_000
        for index, (b, k) in enumerate((b, k) for b in (1, 4, 16) for k in (0, 3, 15)):
            slots = b * (100 + 10 * index)  # Avoid collinear inputs.
            tokens = b * (k + 1)
            kv_gb = (slots + tokens) * slot_bytes / 1e9
            row = {"method": "dflash", "batch_size": b, "k": k, "max_peak_allocated_bytes": 2 ** 30,
                   "verify_ms_per_step": 30 + 0.25 * tokens + 12 * kv_gb, "draft_ms_per_step": 8.0 if k else 0.0,
                   "target_kv_cache_mean_mb": slots * slot_bytes / 2 ** 20, "mean_allocated_cache_slots": slots,
                   "decode_tokens_per_s_excluding_prefill": 100.0}
            row.update(extra(b, k) if extra else {})
            cell = root / f"B{b}-K{k}"
            cell.mkdir()
            with (cell / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)

    def test_least_squares(self):
        self.assertEqual(bottleneck.solve([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0]), [1.0, 2.0])
        self.assertIsNone(bottleneck.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]))
        coefficients = bottleneck.least_squares([[1.0, x, x * x] for x in range(6)], [3 + 2 * x - x * x for x in range(6)])
        for value, expected in zip(coefficients, (3.0, 2.0, -1.0)):
            self.assertAlmostEqual(value, expected)

    def test_fit_recovers_the_three_cost_drivers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_sweep(root)
            fit = bottleneck.fit_verify(make_table.read_summaries(root))
            self.assertAlmostEqual(fit["fixed_ms"], 30.0, places=6)
            self.assertAlmostEqual(fit["per_token_ms"], 0.25, places=6)
            self.assertAlmostEqual(fit["per_kv_gb_ms"], 12.0, places=6)
            self.assertAlmostEqual(fit["r2"], 1.0)
            self.assertTrue(all(abs(row["residual_ms"]) < 1e-6 for row in fit["rows"]))
            text = bottleneck.write_report(root)
            self.assertEqual(text, (root / "bottleneck.md").read_text())
            self.assertIn("fixed: **30.00 ms**", text)
            self.assertIn("This sweep has no GPU profiling columns", text)
            self.assertNotIn("traffic model expects", text)
            self.assertIn("| 16 | 15 |", text)
        self.assertIsNone(bottleneck.fit_verify([{"batch_size": 2, "k": None, "verify_ms_per_step": None}]))
        same = [{"batch_size": 2, "k": 3, "verify_ms_per_step": 40.0, "target_kv_cache_mean_mb": 10.0,
                 "mean_allocated_cache_slots": 100}] * 5
        self.assertIsNone(bottleneck.fit_verify(same))
        self.assertIn("no fit", bottleneck.render(same))

    def test_report_with_profile_columns_and_tables(self):
        def extra(b, k):
            return {"verify_gb_moved_per_step": 16.0 + b, "verify_bandwidth_gb_per_s": 400.0 + b, "verify_gpu_wait_pct": 50.0,
                    "draft_bandwidth_gb_per_s": 300.0 if k else "", "nvml_gpu_util_pct": 97.0, "nvml_memory_util_pct": 30.0,
                    "nvml_min_memory_free_mb": 20000.0, "nvml_samples": 12}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_sweep(root, extra)
            (root / "B1-K0" / "manifest.json").write_text(json.dumps({"gpu_profile": {"traffic_model": {"target": {"error": "x"}}}}))
            (root / "B1-K3" / "manifest.json").write_text(json.dumps({"gpu_profile": {"traffic_model": TRAFFIC}}))
            self.assertEqual(bottleneck.read_traffic(root), TRAFFIC)
            text = bottleneck.write_report(root)
            self.assertIn("expects 11 bytes moved per byte of KV cache, so the KV term corresponds to a memory bandwidth of 917 GB/s", text)
            self.assertIn("| 16 | 15 | 103.4 | 32.0 | 416 | 50.0 | 8.0 | 300 | 97.0 | 30.0 | 20000 | 12 |", text)
            self.assertIn("| 1 | 0 | 30.6 | 17.0 | 401 | 50.0 | 0.0 |  | 97.0 | 30.0 | 20000 | 12 |", text)
            tables = make_table.write_tables(root)
            self.assertIn("**Verification: estimated memory bandwidth (GB/s, estimated bytes moved / time)**", tables)
            self.assertIn("| 16 | 416 | 416 | 416 |", tables)
            self.assertTrue((root / "table-nvml_gpu_util_pct.csv").exists())
            self.assertTrue((root / "table-nvml_min_memory_free_mb.csv").exists())


if torch is not None:
    VOCAB, HIDDEN, LAYERS, STOP_IDS, PAD_ID = 64, 32, 3, [3, 5], 0

    def tiny_target():
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, num_hidden_layers=LAYERS, max_position_embeddings=512,
                             tie_word_embeddings=False, use_cache=True, attn_implementation="sdpa")
        target = Qwen3ForCausalLM(config).double().eval()
        target.generation_config.do_sample = False
        return target

    class StubDraft(torch.nn.Module):
        # Stub draft with context-only, block-only, and shared layers.
        block_size, mask_token_id, target_layer_ids = 16, VOCAB - 1, [0, 2]

        def __init__(self):
            super().__init__()
            torch.manual_seed(1)
            self.config = types.SimpleNamespace(hidden_size=HIDDEN, num_attention_heads=4, num_key_value_heads=4,
                                                num_hidden_layers=2, _attn_implementation="sdpa",
                                                max_position_embeddings=512)
            self.context = torch.nn.Linear(2 * HIDDEN, HIDDEN, bias=False)
            self.both = torch.nn.Linear(HIDDEN, 16, bias=False)
            self.block = torch.nn.Linear(HIDDEN, 48)
            self.out = torch.nn.Linear(48, HIDDEN, bias=False)

        def forward(self, target_hidden, noise_embedding, position_ids, past_key_values, use_cache, attention_mask, is_causal):
            context = self.context(target_hidden)
            keys = self.both(torch.cat([context, noise_embedding], dim=1))
            return self.out(self.block(noise_embedding)) + keys.mean()


@unittest.skipUnless(torch is not None, "torch/transformers not installed")
class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_target(), StubDraft().double().eval()
        cls.prompts = [[7, 8, 9, 10, 11], [12, 13, 14], [15, 16, 17, 18, 19, 20, 21], [22, 23]]

    def test_open_sampler_finds_the_device_by_uuid(self):
        def open_with(uuid):
            nvml = FakeNvml()
            properties = types.SimpleNamespace(uuid=uuid) if uuid else types.SimpleNamespace()
            with mock.patch.dict(sys.modules, {"pynvml": nvml}), \
                    mock.patch.object(torch.cuda, "get_device_properties", return_value=properties):
                sampler, info = gpu_profile.open_sampler("cuda:1", interval_s=3600)
            self.addCleanup(sampler.close)
            return sampler, info
        for uuid in ("1234", "GPU-1234"):  # Torch UUIDs may include the GPU- prefix.
            sampler, info = open_with(uuid)
            self.assertEqual(sampler.handle, "handle-by-uuid")
            self.assertEqual(info, {"available": True, "interval_s": 3600, "device_lookup": "uuid", "name": "Fake GPU",
                                    "driver": "1.2", "memory_total_mb": 48 * 1024.0, "other_compute_processes": 1})
        for uuid in ("unknown", None):  # Fall back to device index.
            sampler, info = open_with(uuid)
            self.assertEqual((sampler.handle, info["device_lookup"]), ("handle-1", "index"))
        with mock.patch.dict(sys.modules, {"pynvml": None}):
            sampler, info = gpu_profile.open_sampler("cuda:0")
        self.assertIsNone(sampler)
        self.assertIn("pip install nvidia-ml-py", info["error"])
        failing = FakeNvml()
        failing.nvmlInit = mock.Mock(side_effect=failing.NVMLError("driver not loaded"))
        with mock.patch.dict(sys.modules, {"pynvml": failing}):
            self.assertEqual(gpu_profile.open_sampler("cuda:0"), (None, {"available": False, "error": "NVMLError: driver not loaded"}))

    def test_target_traffic_model(self):
        traffic = gpu_profile.traffic_model(self.target)
        self.assertIsNone(traffic["draft"])
        json.dumps(traffic)
        target = traffic["target"]
        # Q/K/V/O projections and gated MLP.
        weights = LAYERS * (32 * 32 + 2 * 32 * 16 + 32 * 32 + 3 * 32 * 64)
        self.assertEqual(target["body"], {"weight_bytes": 8 * weights,
                                          "activation_bytes_per_token": 8 * LAYERS * (64 + 2 * 48 + 64 + 3 * 96)})
        self.assertEqual(target["head"], {"weight_bytes": 8 * VOCAB * HIDDEN, "activation_bytes_per_token": 8 * (HIDDEN + VOCAB)})
        self.assertEqual((target["kv_groups"], target["kv_traffic_factor"]), (2, 7))

    def test_draft_traffic_model_separates_context_and_block_tokens(self):
        draft = gpu_profile.traffic_model(self.target, self.draft)["draft"]
        self.assertEqual(draft["activation_bytes_per_context_token"], 8 * (96 + 48))
        self.assertEqual(draft["activation_bytes_per_block_token"], 8 * (48 + 80 + 80))
        self.assertEqual(draft["weight_bytes"], 8 * (64 * 32 + 32 * 16 + 32 * 48 + 48 * 32))
        self.assertEqual((draft["kv_groups"], draft["kv_traffic_factor"]), (1, 3))
        self.assertEqual(sum(len(m._forward_hooks) for m in self.draft.modules()), 0)
        # Models without linear layers return a profiling error.
        double = types.SimpleNamespace(modules=lambda: [], config=self.draft.config)
        self.assertIn("error", gpu_profile.traffic_model(self.target, double)["draft"])
        self.assertIn("error", gpu_profile.traffic_model(types.SimpleNamespace())["target"])

    def test_reference_draft_traffic_model(self):
        # Test the actual DFlash draft when the reference implementation is available.
        try:
            from dflash_reference import DFlashDraftModel
        except ImportError:
            self.skipTest("tests/dflash_reference.py not present")
        config = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, num_hidden_layers=2, max_position_embeddings=512,
                             num_target_layers=LAYERS, block_size=16, dflash_config={"mask_token_id": VOCAB - 1})
        config._attn_implementation = "sdpa"
        reference = DFlashDraftModel(config).double().eval()
        draft = gpu_profile.traffic_model(self.target, reference)["draft"]
        kv, rest = 2 * 2 * (32 + 16), 2 * (2 * (32 + 32) + 3 * 96)  # Input and output features by layer.
        self.assertEqual(draft["activation_bytes_per_context_token"], 8 * (len(reference.target_layer_ids) * 32 + 32 + kv))
        self.assertEqual(draft["activation_bytes_per_block_token"], 8 * (kv + rest))
        self.assertEqual((draft["kv_groups"], draft["kv_traffic_factor"]), (2, 7))

    def test_generate_fills_the_workload_counters(self):
        baseline, _, plain = spec_decode.generate(self.target, None, self.prompts, 10, STOP_IDS, 0, PAD_ID)
        width = max(len(prompt) for prompt in self.prompts)
        self.assertEqual(plain["prefill_slots"], 4 * width)
        self.assertEqual(plain["draft_pending_slot_steps"], 0)
        self.assertEqual((plain["prefill_gpu_wait_s"], plain["verify_gpu_wait_s"]), (0.0, 0.0))
        for strategy in spec_decode.CACHE_STRATEGIES:
            outputs, steps, stats = spec_decode.generate(self.target, self.draft, self.prompts, 10, STOP_IDS, 3, PAD_ID, strategy)
            self.assertEqual(outputs, baseline)  # A bad draft should not change the generated tokens.
            self.assertEqual(stats["prefill_slots"], plain["prefill_slots"])
            # Prefill states on the first draft call; block states afterward.
            self.assertGreaterEqual(stats["draft_pending_slot_steps"], 4 * width + (stats["steps"] - 1) * 4)
            self.assertLessEqual(stats["draft_pending_slot_steps"], 4 * width + (stats["steps"] - 1) * 4 * 4)
            load = gpu_profile.workload(stats, gpu_profile.traffic_model(self.target, self.draft))
            self.assertEqual(set(load), set(gpu_profile.PHASES))
            self.assertEqual(load["verify"]["calls"], stats["steps"])
            self.assertEqual(load["verify"]["kv_bytes"],
                             7 * stats["target_slot_bytes"] * (stats["target_allocated_slot_steps"] + stats["steps"] * 4 * 4))

    def test_run_once_writes_the_profile(self):
        from run import run_once
        lookup = {str(i): prompt for i, prompt in enumerate(self.prompts)}
        tokenizer = types.SimpleNamespace(bos_token_id=None, decode=lambda tokens, skip_special_tokens=False: " ".join(map(str, tokens)))
        models = {"tokenizer": tokenizer, "target": self.target, "draft": self.draft, "stop_ids": STOP_IDS,
                  "target_sha": "t", "draft_sha": "d", "method": "dflash", "device": "cpu", "pad_id": PAD_ID,
                  "encode": lambda messages: lookup[messages[0]["content"]]}
        requests = [{"request_id": f"r{i}", "messages": [{"role": "user", "content": str(i)}]} for i in range(4)]
        cfg = {"target_model": "tiny", "draft_model": "stub", "dtype": "float64", "attention_backend": "sdpa",
               "max_new_tokens": 10, "max_total_tokens": 256, "warmup_requests": 1, "repeats": 1, "seed": 0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = run_once(models, cfg, requests, root / "B2-K3", 2, 3)
            profile = json.loads((root / "B2-K3" / "manifest.json").read_text())["gpu_profile"]
            self.assertEqual(set(profile), {"traffic_model", "nvml"})
            self.assertEqual(profile["nvml"], {"available": False, "error": "not a CUDA device"})
            self.assertIn("activation_bytes_per_block_token", profile["traffic_model"]["draft"])
            rows = [json.loads(line) for line in (root / "B2-K3" / "requests.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["nvml"] is None for row in rows))
            self.assertTrue(all(row["cache_stats"]["raw"]["prefill_slots"] > 0 for row in rows))
            with (root / "B2-K3" / "summary.csv").open(newline="") as stream:
                written = next(csv.DictReader(stream))
            self.assertTrue(set(gpu_profile.COLUMNS) <= set(written))
            for phase in gpu_profile.PHASES:
                self.assertGreater(summary[f"{phase}_bandwidth_gb_per_s"], 0)
                self.assertEqual(summary[f"{phase}_gpu_wait_pct"], 0.0)
            self.assertAlmostEqual(summary["verify_bandwidth_gb_per_s"],
                                   summary["verify_gb_moved_per_step"] / (summary["verify_ms_per_step"] / 1000))
            self.assertTrue(all(summary[column] is None for column in gpu_profile.NVML_COLUMNS))
            # Keep the same CSV columns for K=0 and target_only.
            plain = run_once(models, cfg, requests, root / "B2-K0", 2, 0)
            self.assertIsNone(plain["draft_bandwidth_gb_per_s"])
            self.assertIsNotNone(plain["verify_bandwidth_gb_per_s"])
            baseline = run_once(dict(models, method="target_only", draft=None), cfg, requests, root / "B2-KNone", 2, None)
            self.assertEqual(list(baseline), list(summary))
            self.assertTrue(all(baseline[column] is None for column in gpu_profile.COLUMNS))
            self.assertIn("**Verification: estimated memory bandwidth", make_table.write_tables(root))
            self.assertIn("## GPU activity", bottleneck.write_report(root))


if __name__ == "__main__":
    unittest.main()
