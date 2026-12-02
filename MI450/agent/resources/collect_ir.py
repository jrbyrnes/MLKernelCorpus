#!/usr/bin/env python3
"""Collect LLVM IR from Triton kernel compilation for gfx1250 cross-compilation.

Supports two stages:
  Stage A (upstream Triton): OAI, gluon, best, vanilla manifests
  Stage B (aiter's Triton): aiter manifest
"""

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

TRITON_DIR = "/root/KernelExtract/triton"
AITER_DIR = "/root/KernelExtract/aiter"
AGENT_DIR = "/root/MI450KernelCorpus/MI450/agent"
KERNELS_DIR = "/root/MI450KernelCorpus/MI450/kernels"

STAGE_A_MANIFESTS = [
    ("OAI_kernel_manifest.json", "OAI"),
    ("gluon_kernel_manifest.json", "gluon"),
    ("best_kernel_manifest.json", "best"),
    ("vanilla_kernel_manifest.json", "triton"),
]

STAGE_B_MANIFESTS = [
    ("aiter_model_manifest.json", "aiter"),
]

ALL_MANIFESTS = STAGE_A_MANIFESTS + STAGE_B_MANIFESTS


def sanitize_filename(label):
    s = label.lower()
    s = re.sub(r'[^a-z0-9_\-.]', '_', s)
    s = re.sub(r'_+', '_', s)
    s = s.strip('_')
    return s[:200] if len(s) > 200 else s


def fix_run_command(cmd):
    if not cmd:
        return cmd
    cmd = re.sub(r'\s*--target\s+hip:gfx1250:64\s*', ' ', cmd)
    cmd = re.sub(r'(?<=\s)--([MNK])\b', r'-\1', cmd)
    cmd = re.sub(r'device=cuda\b', "device='cuda'", cmd)
    return cmd.strip()


def find_files_by_ext(search_dir, ext):
    result = []
    if not os.path.exists(search_dir):
        return result
    for root, dirs, files in os.walk(search_dir):
        for f in files:
            if f.endswith(ext):
                result.append(os.path.join(root, f))
    return sorted(result)


def get_run_command(kernel):
    """Extract run_command from kernel entry — handles both upstream and aiter formats."""
    if kernel.get("gluon") and kernel["gluon"].get("run_command"):
        return kernel["gluon"]["run_command"]
    if kernel.get("triton") and kernel["triton"].get("run_command"):
        return kernel["triton"]["run_command"]
    if kernel.get("run") and kernel["run"].get("run_command"):
        return kernel["run"]["run_command"]
    return None


def get_source(kernel):
    if kernel.get("gluon") and kernel["gluon"].get("source"):
        return kernel["gluon"]["source"]
    if kernel.get("triton") and kernel["triton"].get("source"):
        return kernel["triton"]["source"]
    if kernel.get("run") and kernel["run"].get("source"):
        return kernel["run"]["source"]
    if kernel.get("run") and kernel["run"].get("kernel_source"):
        return kernel["run"]["kernel_source"]
    return ""


def is_aiter_manifest(manifest_file):
    return "aiter" in manifest_file.lower()


ARCH_WRAPPER = "/tmp/_aiter_arch_wrapper.py"


def setup_arch_patch():
    """Write a wrapper script that patches arch_info to report gfx1250 before
    running the target module. Used for aiter benchmarks because arch_info
    probes the real GPU (e.g. gfx1030) instead of respecting TRITON_OVERRIDE_ARCH.

    Usage: python /tmp/_aiter_arch_wrapper.py <module> [args...]
    Equivalent to: python -m <module> [args...]  but with arch_info patched.
    """
    with open(ARCH_WRAPPER, "w") as f:
        f.write(
            "import sys\n"
            "import aiter.ops.triton.utils._triton.arch_info as _ai\n"
            "_ai._CACHED_ARCH = 'gfx1250'\n"
            "module = sys.argv[1]\n"
            "sys.argv = sys.argv[1:]\n"
            "import runpy\n"
            "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
        )


def process_manifest(manifest_file, output_subdir, triton_version=None):
    manifest_path = os.path.join(AGENT_DIR, manifest_file)
    output_dir = os.path.join(KERNELS_DIR, output_subdir)
    os.makedirs(output_dir, exist_ok=True)

    aiter_mode = is_aiter_manifest(manifest_file)
    work_dir = AITER_DIR if aiter_mode else TRITON_DIR

    if aiter_mode:
        setup_arch_patch()

    pid = os.getpid()
    cache_dir = f"/tmp/triton_cache_{output_subdir}_{pid}"
    dump_dir = f"/tmp/triton_dump_{output_subdir}_{pid}"

    with open(manifest_path) as f:
        manifest = json.load(f)

    source_commit = manifest.get("metadata", {}).get("triton_commit",
                    manifest.get("metadata", {}).get("aiter_commit", "unknown"))
    results = []
    total = 0
    success = 0
    failed = 0

    all_kernels = []
    for model_name, model_data in manifest.get("models", {}).items():
        for i, kernel in enumerate(model_data.get("kernels", [])):
            all_kernels.append((model_name, i, kernel))

    grand_total = len(all_kernels)

    for idx, (model_name, i, kernel) in enumerate(all_kernels):
        total += 1
        label = kernel.get("label", f"{model_name}_{kernel.get('op_type', 'unknown')}_{i}")
        filename_base = sanitize_filename(label)
        raw_command = get_run_command(kernel)
        run_command = fix_run_command(raw_command)

        entry = {
            "filename": None,
            "label": label,
            "op_type": kernel.get("op_type", "unknown"),
            "run_command": raw_command,
            "source": get_source(kernel),
            "shapes": kernel.get("shapes", {}),
            "status": "skipped",
            "additional_files": []
        }

        if not run_command:
            entry["error"] = "no run_command"
            failed += 1
            results.append(entry)
            print(f"  [{total}/{grand_total}] SKIP {label}: no run command", flush=True)
            continue

        for d in [cache_dir, dump_dir]:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
        os.makedirs(cache_dir, exist_ok=True)

        print(f"  [{total}/{grand_total}] {label}...", end="", flush=True)

        env = os.environ.copy()
        env["TRITON_OVERRIDE_ARCH"] = "gfx1250"
        env["TRITON_ALWAYS_COMPILE"] = "1"
        env["TRITON_CACHE_DIR"] = cache_dir
        # Set for all stages: apex→aiter import chain in Stage A tutorials
        # (layer norm) also needs these to avoid gfx1030 KeyError
        env["GPU_ARCHS"] = "gfx1250"
        env["AITER_AOT_REPLAY"] = "1"

        exec_command = run_command
        if aiter_mode:
            exec_command = re.sub(
                r'\bpython3?\s+-m\s+',
                f'python {ARCH_WRAPPER} ',
                run_command,
                count=1,
            )

        stderr = ""
        retcode = 0
        try:
            proc = subprocess.run(
                ["bash", "-c", exec_command],
                cwd=work_dir, env=env,
                capture_output=True, text=True, timeout=180
            )
            retcode = proc.returncode
            stderr = proc.stderr
        except subprocess.TimeoutExpired:
            retcode = -1
            stderr = "TIMEOUT after 180s"
        except Exception as e:
            retcode = -2
            stderr = str(e)

        llir_files = find_files_by_ext(cache_dir, ".llir")

        if not llir_files:
            os.makedirs(dump_dir, exist_ok=True)
            env2 = env.copy()
            env2["TRITON_KERNEL_DUMP"] = "1"
            env2["TRITON_DUMP_DIR"] = dump_dir
            try:
                proc2 = subprocess.run(
                    ["bash", "-c", exec_command],
                    cwd=work_dir, env=env2,
                    capture_output=True, text=True, timeout=180
                )
                stderr2 = proc2.stderr
            except subprocess.TimeoutExpired:
                stderr2 = "TIMEOUT dump fallback"
            except Exception as e:
                stderr2 = str(e)
            llir_files = find_files_by_ext(dump_dir, ".llir")
            if not llir_files:
                llir_files = find_files_by_ext(cache_dir, ".llir")
            if not llir_files:
                stderr = stderr + "\n--- DUMP fallback ---\n" + stderr2

        if llir_files:
            primary = llir_files[0]
            dest_name = f"{filename_base}.llir"
            dest_path = os.path.join(output_dir, dest_name)
            counter = 1
            while os.path.exists(dest_path):
                dest_name = f"{filename_base}_{counter}.llir"
                dest_path = os.path.join(output_dir, dest_name)
                counter += 1

            try:
                shutil.copy(primary, dest_path)
            except Exception:
                pass

            entry["filename"] = dest_name
            entry["status"] = "launch_failed_ir_captured" if retcode != 0 else "success"
            success += 1

            for j, extra in enumerate(llir_files[1:], 1):
                extra_name = f"{filename_base}_helper{j}.llir"
                try:
                    shutil.copy(extra, os.path.join(output_dir, extra_name))
                    entry["additional_files"].append(extra_name)
                except Exception:
                    pass

            print(f" OK ({len(llir_files)} .llir)", flush=True)
        else:
            if "ImportError" in stderr or "ModuleNotFoundError" in stderr:
                entry["status"] = "import_error"
            else:
                entry["status"] = "compilation_failed"
            err_lines = [l.strip() for l in stderr.split('\n') if l.strip() and not l.startswith('Traceback')]
            brief = err_lines[-1] if err_lines else "unknown error"
            entry["error"] = brief[:200]
            failed += 1
            print(f" FAIL: {brief[:80]}", flush=True)

        results.append(entry)

    for d in [cache_dir, dump_dir]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)

    tv = triton_version or "unknown"
    mapping = {
        "source_manifest": manifest_file,
        "target_arch": "gfx1250",
        "triton_version": tv,
        "source_commit": source_commit,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kernels": results,
        "summary": {"total": total, "success": success, "failed": failed}
    }

    with open(os.path.join(output_dir, "mapping.json"), 'w') as f:
        json.dump(mapping, f, indent=2)

    return total, success, failed


def get_triton_version():
    try:
        import triton
        return triton.__version__
    except Exception:
        return "unknown"


def main():
    tv = get_triton_version()
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    if stage == "A":
        manifests = STAGE_A_MANIFESTS
    elif stage == "B":
        manifests = STAGE_B_MANIFESTS
    elif stage == "all":
        manifests = ALL_MANIFESTS
    else:
        for mf, sd in ALL_MANIFESTS:
            if sd == stage or mf == stage:
                print(f"\n{'='*60}\nProcessing: {mf} -> {sd}/\n{'='*60}", flush=True)
                t, o, fl = process_manifest(mf, sd, tv)
                print(f"\nDone: {o}/{t} succeeded, {fl} failed")
                return
        print(f"Unknown target: {stage}")
        sys.exit(1)

    gt = go = gf = 0
    for mf, sd in manifests:
        print(f"\n{'='*60}\nProcessing: {mf} -> {sd}/\n{'='*60}", flush=True)
        t, o, fl = process_manifest(mf, sd, tv)
        print(f"\nDone: {o}/{t} succeeded, {fl} failed")
        gt += t; go += o; gf += fl
    print(f"\nGRAND TOTAL: {go}/{gt} succeeded, {gf} failed")


if __name__ == "__main__":
    main()
