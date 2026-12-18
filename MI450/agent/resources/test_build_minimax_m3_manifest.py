"""Offline tests for fixed-workload manifest regeneration."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILDER = HERE / "build_minimax_m3_manifest.py"
WORKLOAD = HERE.parent / "workloads/minimax_m3.json"


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.atom = self.root / "ATOM"
        self.atom.mkdir()
        self.output = self.root / "generated.json"
        self.workload = json.loads(WORKLOAD.read_text())
        functions = {}
        for case in self.workload["cases"]:
            hint = case["kernel_hint"]
            functions.setdefault(hint["source"], []).append(hint["entry_point"])
            for test in case["accuracy_test_hints"]:
                path = self.atom / test
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("def test_native():\n    pass\n")
        for relative, symbols in functions.items():
            path = self.atom / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "import triton\n\n"
                + "\n".join(
                    f"@triton.jit\ndef {symbol}():\n    pass\n" for symbol in symbols
                )
            )
        self.git("init")
        self.git("config", "core.autocrlf", "false")
        self.git("config", "user.name", "Corpus test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("remote", "add", "origin", "https://github.com/ROCm/ATOM.git")
        self.commit()

    def git(self, *args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                f"safe.directory={self.atom.as_posix()}",
                "-c",
                "commit.gpgsign=false",
                "-C",
                str(self.atom),
                *args,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "Fixture source")

    def generate(self, *extra, succeeds=True):
        result = subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                "--atom-root",
                str(self.atom),
                "--output",
                str(self.output),
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode == 0, succeeds, result.stderr)
        if succeeds:
            return json.loads(self.output.read_text())
        return result

    def test_rebuild_without_previous_manifest(self):
        self.assertFalse(self.output.exists())
        actual = self.generate()
        kernels = actual["models"]["minimax-m3"]["kernels"]
        self.assertEqual(
            [(k["case_id"], k["shapes"]) for k in kernels],
            [(c["case_id"], c["shapes"]) for c in self.workload["cases"]],
        )
        self.assertNotIn("validation", actual["metadata"]["correctness_tests"])
        self.assertTrue(
            all(k["performance"]["role"] == "historical_reference" for k in kernels)
        )

    def test_moved_source_is_discovered(self):
        hint = self.workload["cases"][0]["kernel_hint"]["source"]
        original = self.atom / hint
        destination = original.with_name("moved_score_and_topk.py")
        original.rename(destination)
        self.commit()
        actual = self.generate()
        for kernel in actual["models"]["minimax-m3"]["kernels"]:
            if kernel["case_id"] != "minimax_m3.local_topk":
                self.assertEqual(
                    kernel["triton"]["source"],
                    destination.relative_to(self.atom).as_posix(),
                )

    def test_rename_requires_resolution_and_preserves_workload(self):
        first = self.generate()
        original_output = self.output.read_bytes()
        workload_bytes = WORKLOAD.read_bytes()
        case = self.workload["cases"][0]
        hint = case["kernel_hint"]
        path = self.atom / hint["source"]
        path.write_text(path.read_text().replace(hint["entry_point"], "renamed_score"))
        self.commit()
        self.generate(succeeds=False)
        self.assertEqual(self.output.read_bytes(), original_output)
        actual = self.generate(
            "--resolve", f"{case['case_id']}={hint['source']}:renamed_score"
        )
        self.assertNotEqual(
            first["metadata"]["atom_commit"], actual["metadata"]["atom_commit"]
        )
        self.assertEqual(
            actual["models"]["minimax-m3"]["kernels"][0]["triton"]["entry_point"],
            "renamed_score",
        )
        self.assertEqual(WORKLOAD.read_bytes(), workload_bytes)

    def test_dirty_source_does_not_replace_output(self):
        self.generate()
        previous = self.output.read_bytes()
        path = self.atom / self.workload["cases"][0]["kernel_hint"]["source"]
        path.write_text(path.read_text() + "\n# Local edit\n")
        result = self.generate(succeeds=False)
        self.assertIn("Uncommitted source changes", result.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_missing_native_test_does_not_drop_a_case(self):
        self.generate()
        previous = self.output.read_bytes()
        test = self.atom / self.workload["cases"][0]["accuracy_test_hints"][0]
        test.unlink()
        self.commit()
        result = self.generate(succeeds=False)
        self.assertIn("Native UT missing", result.stderr)
        self.assertEqual(self.output.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
