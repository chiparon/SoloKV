"""Regression coverage for the GB10 unified-memory preflight."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from solokv import plan


class SparkProbeTests(unittest.TestCase):
    def probe(self, smi, cuda, ram=30, **env):
        with patch.dict(os.environ, env, clear=True), \
             patch.object(plan.shutil, "which", return_value="nvidia-smi"), \
             patch.object(plan, "_query_ram_avail_gib", return_value=ram), \
             patch.object(subprocess, "run", side_effect=[
                 subprocess.CompletedProcess([], 0, smi), cuda,
             ]) as run:
            hw = plan.probe_hardware()
            self.assertEqual(run.call_count, 2 if cuda else 1)
            return hw

    def test_unified_budget(self):
        cuda = subprocess.CompletedProcess([], 0, "34359738368 137438953472")
        hw = self.probe("[N/A], [N/A], NVIDIA GB10", cuda)
        self.assertTrue(hw.unified_memory)
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib), (30, 128))
        model = plan.ModelInfo("mock", 10, 4, 32768, False, "test")
        with patch.object(plan, "load_model_info", return_value=model):
            fit = plan.plan_serve("mock", hw=hw, tier_rows={"fp8": 2256})
            self.assertLessEqual(fit.measured["budget_gib"], 24)
            model.gpu_weight_gib = 26
            with self.assertRaisesRegex(plan.InsufficientMemoryError, "unified memory"):
                plan.plan_serve("mock", hw=hw, allow_offload=True, tier_rows={"fp8": 2256})

    def test_cap(self):
        cuda = subprocess.CompletedProcess([], 0, "34359738368 137438953472")
        hw = self.probe("N/A, N/A, NVIDIA GB10", cuda, SOLOKV_VRAM_CAP_GIB="16")
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib, hw.gpu_real_total_gib), (16, 16, 128))

    def test_failed_cuda_query(self):
        for result in (subprocess.TimeoutExpired("python", 15),
                       subprocess.CompletedProcess([], 0, "bad data"),
                       subprocess.CompletedProcess([], 0, "100 10")):
            hw = self.probe("[N/A], [N/A], NVIDIA GB10", result, SOLOKV_VRAM_CAP_GIB="16")
            self.assertIsNone(hw.gpu_free_gib)

    def test_discrete_gpu(self):
        hw = self.probe("8192, 16384, NVIDIA RTX 5080", None)
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib), (8, 16))
        self.assertFalse(hw.unified_memory)
        self.assertIsNone(self.probe("[N/A], [N/A], unknown", None).gpu_free_gib)

    def test_shared_limit(self):
        cuda = subprocess.CompletedProcess([], 0, "25636929536 130663723008")
        snapshot = "MemTotal: 127601312 kB\nMemAvailable: 34812723 kB\n"
        with patch.object(Path, "read_text", return_value=snapshot):
            hw = self.probe("[N/A], [N/A], NVIDIA GB10", cuda, SOLOKV_SHARED_LIMIT_GIB="95")
        self.assertAlmostEqual(hw.gpu_free_gib, 6.51, places=2)
        model = plan.ModelInfo("mock", 22.33, 12.98, 262144, False, "test")
        with patch.object(plan, "load_model_info", return_value=model):
            with self.assertRaisesRegex(plan.InsufficientMemoryError, "no shared memory"):
                plan.plan_serve("mock", hw=hw, allow_offload=True)
            model.cpu_weight_gib = 0
            model.gpu_weight_gib = None
            with self.assertRaisesRegex(plan.InsufficientMemoryError, "unknown model size"):
                plan.plan_serve("mock", hw=hw)

    def test_invalid_limit_or_snapshot(self):
        with patch.object(Path, "read_text", return_value="MemTotal: 123 kB"):
            for value in ("nan", "-1", "bad", "95"):
                with self.assertRaises(plan.InsufficientMemoryError):
                    plan._shared_headroom_gib(value)

    def test_dry_run_leaves_sidecars_in_place(self):
        from solokv.cli import _cmd_serve, build_parser
        args = build_parser().parse_args(["serve", "Qwen4-35B-A3B-SoloKV-INT4", "--dry-run"])
        with patch("solokv.cli._relocate_root_solokv_files") as move, \
             patch.object(plan, "probe_hardware", return_value=plan.Hardware(96, 96, 64)), \
             patch("os.execvpe") as launch:
            self.assertEqual(_cmd_serve(args, []), 0)
            move.assert_not_called()
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
