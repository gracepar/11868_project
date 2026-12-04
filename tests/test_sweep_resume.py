"""Test sweep resumption and OOM handling with mocked model runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
import sweep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class SweepResumeTest(unittest.TestCase):
    def run_sweep(self, results, fake_run_once, batch_sizes="1,2", ks="0,1,3"):
        argv = ["sweep.py", "--requests", str(ROOT / "data/generated/longbench-v1-lcc-96.jsonl"),
                "--batch-sizes", batch_sizes, "--ks", ks]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sweep, "RESULTS", results), \
                mock.patch.object(sweep, "run_once", side_effect=fake_run_once), \
                mock.patch.object(sweep, "load_models", return_value={}), \
                mock.patch.object(sweep.make_table, "write_tables", return_value=""), \
                mock.patch.object(sweep.bottleneck_analysis, "write_report", return_value=""), \
                mock.patch.object(torch.cuda, "empty_cache"):
            sweep.main()

    def test_oom_skips_larger_k_then_resume_skips_done(self):
        calls = []

        def fake(models, cfg, requests, out, batch_size, k, *args, **kwargs):
            calls.append((batch_size, k))
            out.mkdir(parents=True)
            (out / "requests.jsonl").write_text("{}\n")
            if (batch_size, k) == (2, 1):
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")
            (out / "summary.csv").write_text("x\n1\n")

        with tempfile.TemporaryDirectory() as tmp:
            self.run_sweep(tmp, fake)
            self.assertEqual(calls, [(1, 0), (1, 1), (1, 3), (2, 0), (2, 1)])
            root = Path(tmp) / "longbench-v1-lcc-96"
            self.assertEqual(len(list(root.glob("B2-K1.oom-*"))), 1)
            self.assertFalse((root / "B2-K1").exists())

            # Resume after an interrupted setting.
            (root / "B1-K3" / "summary.csv").unlink()
            calls.clear()
            self.run_sweep(tmp, fake)
            self.assertEqual(calls, [(1, 3), (2, 1)])
            self.assertEqual(len(list(root.glob("B1-K3.incomplete-*"))), 1)

    def test_refuses_to_resume_with_different_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "longbench-v1-lcc-96"
            root.mkdir()
            (root / "sweep.json").write_text(json.dumps({"config": {"other": 1}}))
            with self.assertRaises(SystemExit):
                self.run_sweep(tmp, lambda *a, **k: None)


if __name__ == "__main__":
    unittest.main()
