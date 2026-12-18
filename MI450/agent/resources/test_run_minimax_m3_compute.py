"""Offline checks for native and compile-only MiniMax-M3 extraction."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import run_minimax_m3_compute as runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "manifest.json"
        self.case = "minimax_m3.packed_topk"
        self.entry = {
            "case_id": self.case,
            "triton": {"source": "example.py", "entry_point": "selector"},
        }
        self.cuda = Mock()
        self.cuda.get_device_properties.return_value.gcnArchName = "gfx1250"
        self.target = SimpleNamespace(backend="hip", arch="gfx1250", warp_size=32)
        self.run_kernel = Mock(
            return_value=SimpleNamespace(
                asm={"llir": "test IR"},
                metadata=SimpleNamespace(target=self.target, warp_size=32, num_warps=1),
            )
        )
        self.kernel = SimpleNamespace(run=self.run_kernel)

    def extract(self, *options, missing=False):
        model = {"kernels": [] if missing else [self.entry]}
        data = {"models": {"minimax-m3": model}, "metadata": {"native_sources": []}}
        self.manifest.write_text(json.dumps(data))
        args = [
            "runner",
            "--case",
            self.case,
            "--manifest",
            str(self.manifest),
            "--output-dir",
            str(self.root),
            *options,
        ]
        modules = {
            "torch": SimpleNamespace(
                cuda=self.cuda, version=SimpleNamespace(hip="test"), __version__="test"
            ),
            "triton": SimpleNamespace(__version__="test"),
            "example": SimpleNamespace(selector=self.kernel),
        }

        def invoke():
            self.kernel.run(grid=(1,), warmup=False)

        with (
            patch.dict(os.environ, {"TRITON_OVERRIDE_ARCH": ""}),
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", args),
            patch.object(runner, "build_case", return_value=invoke),
        ):
            runner.main()
        self.assertIs(self.kernel.run, self.run_kernel)

    def result(self):
        return json.loads((self.root / "minimax_m3_packed_topk.json").read_text())

    def test_native_completion(self):
        self.extract()
        self.run_kernel.assert_called_once_with(grid=(1,), warmup=False)
        self.cuda.synchronize.assert_called_once_with()
        self.assertTrue(self.result()["gpu_completion_confirmed"])
        self.assertEqual(self.result()["target_kernel_launches"], 1)

    def test_cross_compile_on_wave64_host(self):
        self.cuda.get_device_properties.return_value.gcnArchName = "gfx950"
        self.target.warp_size = 64
        self.extract("--target-arch", "gfx1250")
        self.run_kernel.assert_called_once_with(grid=(1,), warmup=True)
        self.cuda.synchronize.assert_not_called()
        result = self.result()
        self.assertEqual(result["status"], "cross_compiled")
        self.assertEqual(result["host_architecture"], "gfx950")
        self.assertEqual(result["compiled_target"]["warp_size"], 32)
        self.assertEqual(result["target_kernel_launches"], 0)
        self.assertFalse(result["gpu_completion_confirmed"])

    def test_missing_case(self):
        with self.assertRaisesRegex(ValueError, self.case):
            self.extract(missing=True)
        self.cuda.synchronize.assert_not_called()
        self.assertFalse(self.result()["gpu_completion_confirmed"])

    def test_cross_selector_does_not_run_score_setup(self):
        shape = {"query": 3, "heads": 1, "kv_blocks": 5, "topk": 2}
        op = Mock()
        op._alloc_emit.return_value = (None, (Mock(), Mock(), 0, 0))
        with (
            patch.dict(
                sys.modules,
                {"torch": MagicMock(), "atom.model_ops.minimax_m3.index_topk": op},
            ),
            patch.object(runner, "prefill_score") as score,
        ):
            invoke = runner.build_case(dict(self.entry, shapes=shape), [], cross=True)
            invoke()
        score.assert_not_called()
        op._launch_select.assert_called_once()

    def test_no_visible_gpu(self):
        self.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "visible HIP GPU"):
            self.extract("--target-arch", "gfx1250")
        self.run_kernel.assert_not_called()
        self.assertFalse(self.result()["gpu_completion_confirmed"])

    def test_native_rejects_other_architectures(self):
        self.cuda.get_device_properties.return_value.gcnArchName = "gfx950"
        with self.assertRaisesRegex(RuntimeError, "--target-arch gfx1250"):
            self.extract()
        self.run_kernel.assert_not_called()
        self.assertFalse(self.result()["gpu_completion_confirmed"])

    def test_sync_failure(self):
        self.cuda.synchronize.side_effect = RuntimeError("sync failed")
        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            self.extract()
        self.assertEqual(self.result()["status"], "error")
        self.assertFalse(self.result()["gpu_completion_confirmed"])

    def test_wrong_target(self):
        self.target.arch = "gfx950"
        with self.assertRaisesRegex(RuntimeError, "Unexpected compiled target"):
            self.extract("--target-arch", "gfx1250")
        self.assertFalse(self.result()["cross_compiled"])
        self.assertFalse(list(self.root.glob("*.llir")))


if __name__ == "__main__":
    unittest.main()
