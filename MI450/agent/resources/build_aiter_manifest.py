#!/usr/bin/env python3 -I
"""Build aiter model kernel manifest for MI450/gfx1250.

Maps AI models to their Triton kernel shapes and aiter benchmark commands.
All kernels come from aiter directly — no upstream Triton repo needed.
"""

import csv
import json
import os
import glob
import re
from datetime import datetime, timezone
from collections import defaultdict

AITER_ROOT = "/root/KernelExtract/aiter"
OUTPUT_PATH = "/root/MI450KernelCorpus/MI450/agent/aiter_model_manifest.json"
TARGET_GFX = "gfx1250"

BENCH_SCRIPT_DIR = "op_tests/op_benchmarks/triton"

KERNEL_TYPE_TO_BENCH = {
    "gemm_a16w16": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_gemm_a16w16.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_gemm_a16w16",
        "source": "aiter/ops/triton/gemm/basic/gemm_a16w16.py",
        "entry_point": "gemm_a16w16",
    },
    "gemm_a8w8_per_token_scale": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_gemm_a8w8_per_token_scale.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_gemm_a8w8_per_token_scale",
        "source": "aiter/ops/triton/gemm/basic/gemm_a8w8.py",
        "entry_point": "gemm_a8w8",
    },
    "gemm_a8w8_blockscale": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_gemm_a8w8_blockscale.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_gemm_a8w8_blockscale",
        "source": "aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py",
        "entry_point": "gemm_a8w8_blockscale",
    },
    "gemm_afp4wfp4": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_gemm_afp4wfp4.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_gemm_afp4wfp4",
        "source": "aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py",
        "entry_point": "gemm_afp4wfp4",
    },
    "batched_gemm_a8w8": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_batched_gemm_a8w8.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_batched_gemm_a8w8",
        "source": "aiter/ops/triton/gemm/batched/",
        "entry_point": "batched_gemm_a8w8",
    },
    "batched_gemm_afp4wfp4": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_batched_gemm_afp4wfp4.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_batched_gemm_afp4wfp4",
        "source": "aiter/ops/triton/gemm/batched/",
        "entry_point": "batched_gemm_afp4wfp4",
    },
    "batched_gemm_a16wfp4": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_batched_gemm_a16wfp4.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_batched_gemm_a16wfp4",
        "source": "aiter/ops/triton/gemm/batched/",
        "entry_point": "batched_gemm_a16wfp4",
    },
    "moe_op_gemm_a8w8": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_moe_gemm_a8w8.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_moe_gemm_a8w8",
        "source": "aiter/ops/triton/moe/",
        "entry_point": "moe_gemm_a8w8",
    },
    "moe_op_gemm_a8w8_blockscale": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_moe_gemm_a8w8_blockscale.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_moe_gemm_a8w8_blockscale",
        "source": "aiter/ops/triton/moe/",
        "entry_point": "moe_gemm_a8w8_blockscale",
    },
    "moe_op_gemm_a8w4": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_moe_gemm_a8w4.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_moe_gemm_a8w4",
        "source": "aiter/ops/triton/moe/",
        "entry_point": "moe_gemm_a8w4",
    },
    "moe_op_gemm_a4w4": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_moe_gemm_a4w4.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_moe_gemm_a4w4",
        "source": "aiter/ops/triton/moe/",
        "entry_point": "moe_gemm_a4w4",
    },
    "rmsnorm": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_rmsnorm.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_rmsnorm",
        "source": "aiter/ops/triton/normalization/rmsnorm.py",
        "entry_point": "rmsnorm",
    },
    "fused_rms_mxfp4_quant": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_rmsnorm.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_rmsnorm",
        "source": "aiter/ops/triton/normalization/",
        "entry_point": "fused_rms_mxfp4_quant",
        "extra_flags": "--quant mxfp4",
    },
    "rope": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_rope.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_rope",
        "source": "aiter/ops/triton/rope/rope.py",
        "entry_point": "rope",
    },
    "mha": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_mha.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_mha",
        "source": "aiter/ops/triton/attention/mha.py",
        "entry_point": "mha",
    },
    "mla": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_mla_decode.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_mla_decode",
        "source": "aiter/ops/triton/attention/mla.py",
        "entry_point": "mla_decode",
    },
    "unified_attention": {
        "script": f"{BENCH_SCRIPT_DIR}/bench_unified_attention.py",
        "module": f"{BENCH_SCRIPT_DIR.replace('/', '.')}.bench_unified_attention",
        "source": "aiter/ops/triton/attention/",
        "entry_point": "unified_attention",
    },
}

MODEL_NAME_MAP = {
    "dsv4": "deepseek-v4",
    "dsv41": "deepseek-v4.1",
    "dsv3": "deepseek-v3",
    "dsr1": "deepseek-r1",
    "glm47": "glm-4-7b",
    "glm53": "glm-5-3",
    "glm5": "glm-5",
    "kimik3tp8": "kimi-k3-tp8",
    "kimik3": "kimi-k3",
    "kimik2": "kimi-k2",
    "kimi": "kimi",
    "qwen3_5_397b": "qwen3.5-397b",
    "qwen3_5_35b": "qwen3.5-35b",
    "qwen3_8_27b": "qwen3.8-27b",
    "qwen3_8_2400b": "qwen3.8-2400b",
    "qwen3_8_2p4t": "qwen3.8-2.4t",
    "qwen3_8_flash": "qwen3.8-flash",
    "qwen3_8b": "qwen3-8b",
    "qwen3_6_35b": "qwen3.6-35b-a3b",
    "qwen3_235b": "qwen3-235b",
    "qwen3next_80b": "qwen3-next-80b",
    "qwen3_vl": "qwen3-vl",
    "qwen38_27b": "qwen3.8-27b",
    "qwen38_2p4t": "qwen3.8-2.4t",
    "qwen38_flash_next": "qwen3.8-flash-next",
    "qwen32B": "qwen-32b",
    "llama405B": "llama-405b",
    "llama70B": "llama-70b",
    "minimax_m3_eagle": "minimax-m3-eagle",
    "minimax_m3_mxfp4": "minimax-m3-mxfp4",
    "minimax_m3_mxfp8": "minimax-m3-mxfp8",
    "minimax_m3": "minimax-m3",
    "minimax_m25": "minimax-m2.5",
    "gptoss": "gptoss",
    "flux2": "flux-2",
    "wan21_vae": "wan2.1-vae",
    "wan22": "wan2.2",
    "qwenimage_vae": "qwenimage-vae",
    "inkling": "inkling",
    "hunyuan3": "hunyuan-3",
    "beam": "beam",
    "mimo_v2_5_pro": "mimo-v2.5-pro",
    "muse_glimmer": "muse-glimmer",
    "muse-spark-open-mxfp4": "muse-spark-open-mxfp4",
    "narrow_n": "narrow-n",
    "q3vl": "qwen3-vl",
    "k2_horizon_375b": "k2-horizon-375b",
    "gemma4_31b": "gemma4-31b",
    "hstu_attention": "hstu",
    "glm53_flash": "glm-5.3-flash",
    "glm53flash": "glm-5.3-flash",
    "a8w8_blockscale_tuned_fmoe_ds_v3": "deepseek-v3",
    "a8w8_blockscale_tuned_fmoe_glm5": "glm-5",
    "a8w8_blockscale_tuned_fmoe_glm5_1": "glm-5.1",
    "a8w8_blockscale_tuned_fmoe_glm5_3": "glm-5.3",
    "a8w8_blockscale_tuned_fmoe_glm5_3_flash": "glm-5.3-flash",
    "a8w8_blockscale_tuned_fmoe_minimax-m2_5": "minimax-m2.5",
    "a8w8_blockscale_tuned_fmoe_qwen3_235b": "qwen3-235b",
    "a8w8_blockscale_tuned_fmoe_qwen3_5_397b": "qwen3.5-397b",
    "a8w8_blockscale_tuned_fmoe_qwen3_8_flash_next": "qwen3.8-flash-next",
    "a8w8_blockscale_tuned_gemm_ds_v3": "deepseek-v3",
    "a8w8_blockscale_tuned_gemm_gemma4_31b": "gemma4-31b",
    "a8w8_blockscale_tuned_gemm_glm5": "glm-5",
    "a8w8_bpreshuffle_tuned_gemm_glm47": "glm-4-7b",
    "a8w8_bpreshuffle_tuned_gemm_kimik3": "kimi-k3",
    "a8w8_bpreshuffle_tuned_gemm_minimax_m3": "minimax-m3",
    "a8w8_bpreshuffle_tuned_gemm_kimik3tp8": "kimi-k3-tp8",
    "paged_mqa_logits_tuned_glm5": "glm-5",
}


def parse_model_name_from_filename(filename):
    base = os.path.basename(filename).replace(".csv", "")
    for prefix, model in sorted(MODEL_NAME_MAP.items(), key=lambda x: -len(x[0])):
        if base.startswith(prefix + "_") or base == prefix or base.startswith(prefix + "."):
            return model
    for prefix, model in sorted(MODEL_NAME_MAP.items(), key=lambda x: -len(x[0])):
        if prefix in base:
            return model
    return base


def determine_op_type(filename, kernel_name=""):
    base = os.path.basename(filename).lower()
    kn = kernel_name.lower() if kernel_name else ""
    if "conv3d" in base or "conv3d" in kn:
        return "conv3d"
    if "batched_gemm" in base or "batched" in kn:
        return "batched_gemm"
    if "fmoe" in base or "fhmoe" in base or "grouped_fmoe" in base or "moe" in kn or "grouped_gemm" in kn:
        return "moe"
    if "mqa_logits" in base or "mqa" in kn:
        return "mqa_logits"
    if "attention" in base or "attn" in kn:
        return "attention"
    if "chunk_gdn" in base or "gdn" in kn:
        return "gated_delta_net"
    if "mega_moe_tp" in base:
        return "mega_moe_tp"
    if "gemm" in base or "gemm" in kn:
        return "gemm"
    if "hstu" in base:
        return "attention"
    if "iq2r" in base:
        return "quantization"
    return "gemm"


def determine_kernel_type(op_type, dtype_info, kernel_name=""):
    """Map op_type + dtype to the aiter kernel_type (KERNEL_DICT key)."""
    kn = (kernel_name or "").lower()
    dtype = dtype_info.get("dtype", "").lower()
    source_file = dtype_info.get("_source_file", "").lower()

    if op_type == "moe":
        if "a4w4" in source_file or "a4w4" in kn:
            return "moe_op_gemm_a4w4"
        if "a8w4" in source_file or "a8w4" in kn:
            return "moe_op_gemm_a8w4"
        if "blockscale" in source_file or "blockscale" in kn:
            return "moe_op_gemm_a8w8_blockscale"
        return "moe_op_gemm_a8w8"

    if op_type == "batched_gemm":
        if "a16wfp4" in source_file or "a16wfp4" in kn:
            return "batched_gemm_a16wfp4"
        if "afp4wfp4" in source_file or "fp4" in kn:
            return "batched_gemm_afp4wfp4"
        return "batched_gemm_a8w8"

    if op_type == "gemm":
        if "afp4wfp4" in source_file or "a4w4" in source_file or "mxfp4" in dtype or "fp4" in kn:
            return "gemm_afp4wfp4"
        if "blockscale" in source_file or "blockscale" in kn:
            return "gemm_a8w8_blockscale"
        if "a8w8" in source_file or "fp8" in dtype or "a8w8" in kn:
            return "gemm_a8w8_per_token_scale"
        if "bf16" in source_file or "a16w16" in kn or "hgemm" in kn:
            return "gemm_a16w16"
        return "gemm_a16w16"

    if op_type == "attention":
        return "mha"

    if op_type == "mqa_logits":
        return "mla"

    return None


def infer_dtype(entry, source_file=""):
    """Infer dtype from CSV entry and source filename."""
    dtype = entry.get("dtype", "")
    if dtype and "torch." not in dtype:
        return dtype
    if dtype:
        dtype = dtype.replace("torch.", "")
        return dtype

    kn = (entry.get("kernelName", entry.get("kernelName1", "")) or "").lower()
    sf = source_file.lower()

    if "bf16" in sf or "hgemm" in kn or "a16w16" in kn:
        return "bf16"
    if "mxfp8" in sf or "mxfp8" in kn:
        return "mxfp8"
    if "mxfp4" in sf or "mxfp4" in kn:
        return "mxfp4"
    if "fp8" in sf or "fp8" in kn or "a8w8" in sf:
        return "fp8"
    if "fp4" in sf or "fp4" in kn or "a4w4" in sf:
        return "fp4"
    if "a16w16" in kn:
        return "bf16"

    wsb = entry.get("w_scale_block", "")
    if wsb:
        return "fp8"
    return "unknown"


def build_run_command(kernel_type, shapes):
    """Build a benchmark run command for the given kernel type and shapes.

    CLI formats are based on the actual argparse in each bench_*.py script.
    GEMM/RMSNorm benchmarks use --shape (multi-value), attention/rope use
    single-letter flags, MoE benchmarks typically use --model or no args.
    """
    info = KERNEL_TYPE_TO_BENCH.get(kernel_type)
    if not info:
        return None

    module = info["module"]
    extra = info.get("extra_flags", "")

    args = []
    if kernel_type.startswith("gemm") or kernel_type.startswith("batched_gemm"):
        m = shapes.get("M", 1)
        n = shapes.get("N")
        k = shapes.get("K")
        if n is not None and k is not None:
            args.append(f"--shape {m} {n} {k}")
    elif kernel_type.startswith("moe"):
        pass
    elif kernel_type == "rmsnorm" or kernel_type == "fused_rms_mxfp4_quant":
        m_val = shapes.get("M", 4096)
        if "N" in shapes:
            args.append(f"--shape {m_val} {shapes['N']}")
    elif kernel_type == "rope":
        key_map = {
            "num_heads": "-H",
            "num_kv_heads": None,
            "head_dim": "-D",
        }
        if "num_heads" in shapes:
            args.append(f"-H {shapes['num_heads']}")
        if "head_dim" in shapes:
            args.append(f"-D {shapes['head_dim']}")
        if "num_kv_heads" in shapes and "num_heads" in shapes:
            q_per_kv = shapes["num_heads"] // max(shapes["num_kv_heads"], 1)
            if q_per_kv > 1:
                args.append(f"-Q {q_per_kv}")
        if shapes.get("two_inputs") and str(shapes["two_inputs"]).lower() == "true":
            args.append("--two_inputs true")
        if "rotate_style" in shapes:
            args.append(f"--rotate_style {shapes['rotate_style']}")
    elif kernel_type in ("mha", "unified_attention"):
        args.append(f"-b {shapes.get('batch', 1)}")
        flag_map = {"hq": "-hq", "hkv": "-hk", "dqk": "-d", "dv": "-dv"}
        for key, flag in flag_map.items():
            if key in shapes:
                args.append(f"{flag} {shapes[key]}")
        args.append(f"-sq {shapes.get('sq', 4096)}")
    elif kernel_type == "mla":
        pass

    args_str = " ".join(args)
    if extra:
        args_str = f"{args_str} {extra}".strip()

    return f"python -m {module} {args_str}".strip()


def parse_model_shapes_json():
    """Parse model_shapes.json — the primary source of model→kernel→shape mappings."""
    shapes_path = os.path.join(AITER_ROOT, "op_tests/op_benchmarks/triton/model_benchmarking_tool/model_shapes.json")
    if not os.path.isfile(shapes_path):
        print(f"  WARNING: model_shapes.json not found at {shapes_path}")
        return {}

    with open(shapes_path) as f:
        return json.load(f)


def parse_csv_configs():
    """Parse all model config CSVs and return gfx1250 entries."""
    model_data = defaultdict(lambda: {"config_files": [], "entries": []})

    model_configs_dir = os.path.join(AITER_ROOT, "aiter/configs/model_configs")
    if os.path.isdir(model_configs_dir):
        for csv_file in sorted(glob.glob(os.path.join(model_configs_dir, "*.csv"))):
            rows = _parse_csv(csv_file)
            if rows:
                model_name = parse_model_name_from_filename(csv_file)
                fname = os.path.basename(csv_file)
                if fname not in model_data[model_name]["config_files"]:
                    model_data[model_name]["config_files"].append(fname)
                for row in rows:
                    row["_source_file"] = fname
                    model_data[model_name]["entries"].append(row)

    return model_data


def _parse_csv(filepath):
    results = []
    try:
        with open(filepath, "r") as f:
            reader = csv.reader(f)
            headers = [h.strip() for h in next(reader)]
            for row in reader:
                if not row or len(row) < 2:
                    continue
                gfx_idx = headers.index("gfx") if "gfx" in headers else 0
                if gfx_idx < len(row) and TARGET_GFX in row[gfx_idx].strip():
                    entry = {}
                    for i, h in enumerate(headers):
                        if i < len(row):
                            entry[h] = row[i].strip()
                    results.append(entry)
    except Exception:
        pass
    return results


def safe_int(val):
    try:
        if isinstance(val, str) and val.lstrip("-").isdigit():
            return int(val)
    except Exception:
        pass
    return val


def build_kernel_entries_from_shapes(model_shapes_data):
    """Build kernel entries from model_shapes.json."""
    models = {}
    for model_name, kernel_types in model_shapes_data.items():
        kernels = []
        for kernel_type, shape_list in kernel_types.items():
            info = KERNEL_TYPE_TO_BENCH.get(kernel_type)
            if not info:
                continue
            for shapes in shape_list:
                out_shapes = {k: safe_int(v) for k, v in shapes.items()}
                run_cmd = build_run_command(kernel_type, shapes)
                kernel_entry = {
                    "op_type": _kernel_type_to_op(kernel_type),
                    "kernel_type": kernel_type,
                    "shapes": out_shapes,
                    "aiter_kernel_name": None,
                    "run": {
                        "benchmark_script": info["script"],
                        "kernel_source": info["source"],
                        "entry_point": info["entry_point"],
                        "run_command": run_cmd,
                    } if run_cmd else None,
                }
                kernels.append(kernel_entry)

        if kernels:
            models[model_name] = {
                "aiter_config_files": [],
                "kernels": kernels,
            }
    return models


def _kernel_type_to_op(kernel_type):
    if "moe" in kernel_type:
        return "moe"
    if "batched_gemm" in kernel_type:
        return "batched_gemm"
    if "gemm" in kernel_type:
        return "gemm"
    if kernel_type in ("rmsnorm", "fused_rms_mxfp4_quant"):
        return "normalization"
    if kernel_type == "rope":
        return "rope"
    if kernel_type in ("mha", "mla", "unified_attention"):
        return "attention"
    return kernel_type


def merge_csv_into_models(models, csv_data):
    """Merge CSV config data into existing models, adding tuned kernel names and perf data."""
    for model_name, data in csv_data.items():
        if model_name == "generic":
            continue

        csv_kernels = []
        seen_keys = set()
        for entry in data["entries"]:
            source_file = entry.get("_source_file", "")
            kernel_name = entry.get("kernelName", entry.get("kernelName1", "auto"))
            op_type = determine_op_type(source_file, kernel_name)
            dtype = infer_dtype(entry, source_file)

            dtype_info = {"dtype": dtype, "_source_file": source_file}
            kernel_type = determine_kernel_type(op_type, dtype_info, kernel_name)
            if not kernel_type:
                continue

            shapes = {}
            for key in ["M", "N", "K", "B"]:
                if key in entry and entry[key]:
                    shapes[key] = safe_int(entry[key])
            shapes["dtype"] = dtype

            dedup_key = f"{kernel_type}|{json.dumps(shapes, sort_keys=True)}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            info = KERNEL_TYPE_TO_BENCH.get(kernel_type)
            run_cmd = build_run_command(kernel_type, shapes) if info else None

            perf = {}
            for key in ["us", "tflops", "bw"]:
                if key in entry and entry[key] not in ("", "0", None):
                    try:
                        perf[key] = float(entry[key])
                    except Exception:
                        perf[key] = entry[key]

            kernel_entry = {
                "op_type": op_type,
                "kernel_type": kernel_type,
                "shapes": shapes,
                "aiter_kernel_name": kernel_name,
                "run": {
                    "benchmark_script": info["script"],
                    "kernel_source": info["source"],
                    "entry_point": info["entry_point"],
                    "run_command": run_cmd,
                } if info and run_cmd else None,
            }
            if perf:
                kernel_entry["performance"] = perf

            csv_kernels.append(kernel_entry)

        if csv_kernels:
            if model_name in models:
                models[model_name]["aiter_config_files"] = data["config_files"]
                existing_keys = set()
                for k in models[model_name]["kernels"]:
                    key = f"{k.get('kernel_type')}|{json.dumps(k.get('shapes', {}), sort_keys=True)}"
                    existing_keys.add(key)
                for k in csv_kernels:
                    key = f"{k.get('kernel_type')}|{json.dumps(k.get('shapes', {}), sort_keys=True)}"
                    if key not in existing_keys:
                        models[model_name]["kernels"].append(k)
                        existing_keys.add(key)
            else:
                models[model_name] = {
                    "aiter_config_files": data["config_files"],
                    "kernels": csv_kernels,
                }

    return models


def add_shared_with(models):
    """Add shared_with field for kernels that appear across models."""
    kernel_index = defaultdict(list)
    for model_name, model_data in models.items():
        for kernel in model_data.get("kernels", []):
            kt = kernel.get("kernel_type", "")
            shapes_key = json.dumps(kernel.get("shapes", {}), sort_keys=True)
            kernel_index[(kt, shapes_key)].append(model_name)

    for model_name, model_data in models.items():
        for kernel in model_data.get("kernels", []):
            kt = kernel.get("kernel_type", "")
            shapes_key = json.dumps(kernel.get("shapes", {}), sort_keys=True)
            shared = sorted(set(m for m in kernel_index[(kt, shapes_key)] if m != model_name))
            if shared:
                kernel["shared_with"] = shared

    return models


def enforce_per_script_limit(models, limit=15):
    """Enforce the 15-invocations-per-benchmark-script limit."""
    script_counts = defaultdict(int)
    for model_name, model_data in models.items():
        keep = []
        for kernel in model_data.get("kernels", []):
            run = kernel.get("run")
            if not run:
                keep.append(kernel)
                continue
            script = run.get("benchmark_script", "")
            if script_counts[script] < limit:
                keep.append(kernel)
                script_counts[script] += 1
            # else: drop this entry (over limit)
        model_data["kernels"] = keep

    # Remove models with no kernels
    return {k: v for k, v in models.items() if v.get("kernels")}


def main():
    print("Phase 1: Parsing model_shapes.json...")
    model_shapes = parse_model_shapes_json()
    print(f"  Found {len(model_shapes)} models in model_shapes.json")

    print("\nPhase 2: Building kernel entries from model_shapes.json...")
    models = build_kernel_entries_from_shapes(model_shapes)
    print(f"  Built entries for {len(models)} models")
    for m, d in sorted(models.items()):
        print(f"    {m}: {len(d['kernels'])} kernel entries")

    print("\nPhase 3: Parsing CSV configs for supplementary data...")
    csv_data = parse_csv_configs()
    print(f"  Found {len(csv_data)} model groups with gfx1250 CSV data")

    print("\nPhase 4: Merging CSV data into models...")
    models = merge_csv_into_models(models, csv_data)
    models = add_shared_with(models)
    models = enforce_per_script_limit(models)

    print(f"\n  Final model count: {len(models)}")
    total_kernels = sum(len(m["kernels"]) for m in models.values())
    print(f"  Total kernel entries: {total_kernels}")

    # Build kernel_types section
    kernel_types = {}
    for kt, info in KERNEL_TYPE_TO_BENCH.items():
        kernel_types[kt] = {
            "benchmark_script": info["script"],
            "kernel_source": info["source"],
            "entry_point": info["entry_point"],
        }

    manifest = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "aiter_repo": "https://github.com/ROCm/aiter.git",
            "aiter_branch": "main",
            "target_arch": TARGET_GFX,
            "description": "Model kernel manifest mapping AI models to aiter Triton kernel shapes and benchmark commands",
        },
        "kernel_types": kernel_types,
        "models": models,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"\nManifest written to {OUTPUT_PATH}")
    file_size = os.path.getsize(OUTPUT_PATH)
    print(f"  File size: {file_size / 1024:.1f} KB")
    print(f"  Total models: {len(models)}")
    print(f"  Total kernel entries: {total_kernels}")


if __name__ == "__main__":
    main()
