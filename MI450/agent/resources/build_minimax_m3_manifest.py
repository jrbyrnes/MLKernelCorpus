#!/usr/bin/env python3
"""Build the MiniMax-M3 manifest from its fixed workload and an ATOM checkout."""

import argparse
import ast
import hashlib
import json
import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args],
        text=True,
    ).strip()


def jit_frontend(path, symbol):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != symbol:
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = ast.unparse(target)
            if name in ("triton.jit", "gluon.jit"):
                return name.split(".")[0]
    return None


def resolve(root, hint, override):
    relative, symbol = (
        override.rsplit(":", 1) if override else (hint["source"], hint["entry_point"])
    )
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Source outside ATOM checkout: {relative}")
    if candidate.is_file() and (frontend := jit_frontend(candidate, symbol)):
        return candidate, symbol, frontend
    if override:
        raise ValueError(f"No JIT definition at {relative}:{symbol}")
    matches = []
    for path in sorted((root / "atom/model_ops").rglob("*.py")):
        if symbol in path.read_text(encoding="utf-8"):
            frontend = jit_frontend(path, symbol)
            if frontend:
                matches.append((path, symbol, frontend))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one JIT definition for {symbol}, found {len(matches)}; "
            "inspect the current implementation and use --resolve"
        )
    return matches[0]


def build(args):
    root = args.atom_root.resolve()
    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    cases = workload["cases"]
    ids = {case["case_id"] for case in cases}
    if len(ids) != len(cases) or not cases:
        raise ValueError("Workload case IDs must be nonempty and unique")
    overrides = dict(item.split("=", 1) for item in args.resolve)
    test_overrides = {}
    for item in args.test:
        case_id, test = item.split("=", 1)
        test_overrides.setdefault(case_id, []).append(test)
    if unknown := (set(overrides) | set(test_overrides)) - ids:
        raise ValueError(f"Unknown case overrides: {unknown}")
    commit = git(root, "rev-parse", "HEAD")
    repo = git(root, "remote", "get-url", "origin")
    kernels, sources, tests = [], {}, {}
    for case in cases:
        path, symbol, frontend = resolve(
            root, case["kernel_hint"], overrides.get(case["case_id"])
        )
        relative = path.relative_to(root).as_posix()
        sources[relative] = digest(path)
        case_tests = test_overrides.get(case["case_id"], case["accuracy_test_hints"])
        for test in case_tests:
            test_path = (root / test).resolve()
            if not test_path.is_relative_to(root) or not test_path.is_file():
                raise ValueError(
                    f"Native UT missing: {test}; inspect the current test locations"
                )
            tests[test] = digest(test_path)
        command = shlex.join(
            [
                "python3",
                "MI450/agent/resources/run_minimax_m3_compute.py",
                "--manifest",
                args.output.as_posix(),
                "--case",
                case["case_id"],
                "--output-dir",
                "/tmp/minimax-m3-corpus",
            ]
        )
        implementation = {
            "source": relative,
            "source_repo": "atom",
            "source_commit": commit,
            "source_sha256": sources[relative],
            "entry_point": symbol,
            "target": "hip:gfx1250:32",
            "run_command": command,
        }
        reference = case["reference"]
        kernels.append(
            {
                **{
                    key: case[key]
                    for key in (
                        "case_id",
                        "op_type",
                        "label",
                        "shapes",
                        "workload_evidence",
                    )
                },
                "atom_kernel_name": symbol,
                "framework": frontend,
                "gluon": implementation if frontend == "gluon" else None,
                "triton": implementation if frontend == "triton" else None,
                "correctness_test_files": case_tests,
                "roofline": {
                    **reference["roofline"],
                    "reference_source_commit": workload["reference_implementation"][
                        "commit"
                    ],
                },
                "performance": {
                    **reference["performance"],
                    "source_commit": workload["reference_implementation"]["commit"],
                    "role": "historical_reference",
                },
            }
        )
    for relative in sources | tests:
        git(root, "ls-files", "--error-unmatch", "--", relative)
        if git(root, "status", "--porcelain", "--", relative):
            raise ValueError(f"Uncommitted source changes: {relative}")
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target_arch": workload["target_arch"],
        "workload_file": args.workload.resolve()
        .relative_to(AGENT.parents[1])
        .as_posix()
        if args.workload.resolve().is_relative_to(AGENT.parents[1])
        else args.workload.resolve().as_posix(),
        "workload_sha256": digest(args.workload),
        "workload_source": workload["workload_source"],
        "atom_repo": repo,
        "atom_commit": commit,
        "native_sources": [
            {"module": name.removesuffix(".py").replace("/", "."), "sha256": sha}
            for name, sha in sorted(sources.items())
        ],
        "correctness_tests": {
            "source_repo": repo,
            "source_commit": commit,
            "working_directory": "Selected ATOM checkout root",
            "run_command": shlex.join(
                ["python3", "-m", "pytest", "-q", *sorted(tests)]
            ),
            "source_files_sha256": tests,
        },
        "reference_implementation": workload["reference_implementation"],
        "reference_accuracy": workload["reference_accuracy"],
        "selection_rule": workload["selection"],
        "working_directory": "MLKernelCorpus repository root",
        "runtime_setup": (
            "Put the selected ATOM checkout and compatible AITER on PYTHONPATH. "
            "Run natively on gfx1250 or append --target-arch gfx1250 on another HIP GPU "
            "to compile without launching."
        ),
    }
    return {
        "metadata": metadata,
        "models": {
            workload["model"]: {
                "model_source": workload["workload_source"],
                "implementation_source": {
                    "repo": repo,
                    "commit": commit,
                    "files": sorted(sources),
                },
                "kernels": kernels,
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atom-root", type=Path, required=True)
    parser.add_argument(
        "--workload", type=Path, default=AGENT / "workloads/minimax_m3.json"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("MI450/agent/atom_model_manifest.json")
    )
    parser.add_argument(
        "--resolve", action="append", default=[], metavar="CASE=PATH:SYMBOL"
    )
    parser.add_argument("--test", action="append", default=[], metavar="CASE=PATH")
    args = parser.parse_args()
    manifest = build(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
