# IR Corpus Agent: Build Model Kernel Manifest from Aiter

## Objective

Build `aiter_model_manifest.json` — a machine-readable manifest that maps every tracked AI model to the **Triton kernels it uses in aiter**, with exact shapes, run commands, and source locations. This manifest will be consumed by a downstream agent that compiles each kernel and collects LLVM IR.

**All kernels come from the aiter repo directly.** Do not search the upstream Triton repo for equivalent kernels. Aiter bundles its own Triton fork and has its own benchmark scripts that exercise every important Triton kernel at model-specific shapes. Use those directly.

## Setup

Read `forks.txt` in your working directory to find:
- The path and branch of the **aiter** source repository

Check out the specified branch before proceeding.

### Key aiter directories

Familiarize yourself with these directories — they are your primary data sources:

| Directory | Contents |
|-----------|----------|
| `aiter/configs/model_configs/` | CSV files mapping models to tuned kernel shapes for each GPU arch |
| `op_tests/op_benchmarks/triton/model_benchmarking_tool/` | `bench_models.py` (orchestrator), `model_shapes.json` (model→kernel→shape mapping) |
| `op_tests/op_benchmarks/triton/bench_*.py` | Individual benchmark scripts with CLI args for each kernel type |
| `aiter/ops/triton/` | Triton kernel implementations (the actual `@triton.jit` code) |
| `aiter/ops/triton/configs/gfx1250/` | Gluon tuning configuration JSONs for gfx1250 |

### Manifest builder script

A reference script is available at `MI450/agent/resources/build_aiter_manifest.py`. It automates Phases 1–4 below. You can:

1. **Run it directly** — adjust the hardcoded paths at the top (`AITER_ROOT`, `OUTPUT_PATH`) to match your environment, then run it. Use its output as a starting point.
2. **Use it as a reference** — the script contains a comprehensive model-name mapping (~96 entries), dtype inference logic, and kernel-to-source mapping.

## Phase 1: Extract model kernel requirements from aiter

There are two complementary data sources. Use both to build the most complete picture.

### 1a. Model shapes (primary source)

Read `op_tests/op_benchmarks/triton/model_benchmarking_tool/model_shapes.json`. This file maps model names to kernel types and their shapes. It is the most structured source — each model entry lists the kernel types it uses with exact parameters:

```json
{
  "Llama3 405B": {
    "gemm_a8w8_per_token_scale": [{"N": 106496, "K": 16384, "TP_dim": "N"}, ...],
    "rmsnorm": [{"N": 16384}],
    "rope": [{"num_heads": 128, "num_kv_heads": 8, "head_dim": 128, ...}],
    "mha": [{"hq": 128, "hkv": 8, "dqk": 128, "dv": 128}],
    ...
  }
}
```

For each model, extract every kernel type and its shape parameters.

### 1b. Per-model CSV configs (supplementary source)

Also parse `aiter/configs/model_configs/*.csv`. These CSV files contain production-tuned kernel configurations including the winning kernel name, performance data, and additional parameters not in `model_shapes.json`.

For each CSV file:
1. **Identify the model name** from the filename (e.g. `dsv41_bf16_tuned_gemm.csv` → `deepseek-v4.1`). The reference script's `parse_model_name_from_filename()` has a comprehensive mapping.
2. **Filter to gfx1250 rows only** — the `gfx` column must contain `gfx1250`.
3. **Extract shape parameters**: M, N, K, dtype, and any other shape-defining columns.
4. **Extract the kernelName** — this tells you which kernel implementation wins for that shape.
5. **Extract performance data** (us, tflops, bw) when present — include in the manifest for reference.

Merge the two sources: `model_shapes.json` provides the kernel types and shapes, the CSVs provide the tuned kernel names and performance data.

### 1c. DeepSeek V4.1 Flash prefill

- Map `DeepSeek V4.1 Flash` in `model_shapes.json` to the existing `deepseek-v4.1` model. For each unsharded `gemm_a16w16` pair (N, K), generate one case for M = 7168 and one for M = 8192.
- Match each (M, N, K) to the four Flash entries in the [checked-in baseline](aiter_model_manifest.json). Use its pairs if the AITER checkout predates this model.
- Preserve the output dtype, TN layout, Gluon config and absence of bias and activation. Regenerate commands against the selected checkout. Call the wrapper directly if the CLI cannot reproduce a case. Report any mismatch.

## Phase 2: Locate aiter Triton kernel sources and benchmark scripts

For each kernel type identified in Phase 1, locate the corresponding source file and benchmark script **within the aiter repo**.

### Authoritative kernel type list

The authoritative list of supported Triton kernel types is `KERNEL_DICT` in `op_tests/op_benchmarks/triton/model_benchmarking_tool/bench_models.py`:

| Kernel type | Benchmark script | Kernel source |
|-------------|-----------------|---------------|
| `gemm_a16w16` | `bench_gemm_a16w16.py` | `aiter/ops/triton/gemm/basic/gemm_a16w16.py` |
| `gemm_a8w8_per_token_scale` | `bench_gemm_a8w8_per_token_scale.py` | `aiter/ops/triton/gemm/basic/gemm_a8w8.py` |
| `gemm_a8w8_blockscale` | `bench_gemm_a8w8_blockscale.py` | `aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py` |
| `gemm_afp4wfp4` | `bench_gemm_afp4wfp4.py` | `aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py` |
| `batched_gemm_a8w8` | `bench_batched_gemm_a8w8.py` | `aiter/ops/triton/gemm/batched/` |
| `batched_gemm_afp4wfp4` | `bench_batched_gemm_afp4wfp4.py` | `aiter/ops/triton/gemm/batched/` |
| `batched_gemm_a16wfp4` | `bench_batched_gemm_a16wfp4.py` | `aiter/ops/triton/gemm/batched/` |
| `moe_op_gemm_a8w8` | `bench_moe_gemm_a8w8.py` | `aiter/ops/triton/moe/` |
| `moe_op_gemm_a8w8_blockscale` | `bench_moe_gemm_a8w8_blockscale.py` | `aiter/ops/triton/moe/` |
| `moe_op_gemm_a8w4` | `bench_moe_gemm_a8w4.py` | `aiter/ops/triton/moe/` |
| `moe_op_gemm_a4w4` | `bench_moe_gemm_a4w4.py` | `aiter/ops/triton/moe/` |
| `rmsnorm` | `bench_rmsnorm.py` | `aiter/ops/triton/normalization/rmsnorm.py` |
| `fused_rms_mxfp4_quant` | `bench_rmsnorm.py --quant mxfp4` | `aiter/ops/triton/normalization/` |
| `rope` | `bench_rope.py` | `aiter/ops/triton/rope/rope.py` |
| `mha` | `bench_mha.py` | `aiter/ops/triton/attention/mha.py` |
| `mla` | `bench_mla_decode.py` | `aiter/ops/triton/attention/mla.py` |
| `unified_attention` | `bench_unified_attention.py` | `aiter/ops/triton/attention/` |

**Do not assume this list is complete.** Check `bench_models.py` for the current `KERNEL_DICT` — new kernel types may have been added since this prompt was written. Also check `op_tests/op_benchmarks/triton/` for `bench_*.py` scripts that are not yet in `KERNEL_DICT` but cover additional ops (e.g. `bench_softmax.py`, `bench_cross_entropy.py`, `bench_conv2d.py`, `bench_chunk_kda.py`).

### For each kernel type:

1. **Run the benchmark script's `--help`** to discover the **actual, current** CLI interface. Do NOT rely on the table above or any hardcoded assumptions about argument formats — the aiter benchmark CLIs change frequently. Run:
   ```bash
   GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 python -m op_tests.op_benchmarks.triton.bench_<kernel_type> --help
   ```
   Parse the help output to find every accepted flag, its type, and whether it requires a value.

2. **Read the benchmark script** (`op_tests/op_benchmarks/triton/bench_<kernel_type>.py`) to find:
   - The `argparse` definition — the definitive source of what flags the script accepts
   - The `main()` function signature — it typically accepts `args: list[str] | None`
   - Any model-specific logic triggered by `--model`
   - **Early architecture checks** — some benchmarks call `arch_info.is_fp4_avail()`, `arch_info.is_gluon_avail()`, etc. at the top level and `assert` or `sys.exit` if the check fails. Note these in the manifest so the IR agent knows which kernels require architecture patching (see Architecture Detection below).

3. **Read the kernel source** (`aiter/ops/triton/...`) to find:
   - The `@triton.jit` decorated function name (this is the entry point)
   - The kernel's block size and tuning parameters

4. **Record both paths** — the benchmark script (for the `run_command`) and the kernel source (for the `source` field).

### Architecture detection (critical for cross-compilation)

Aiter's `arch_info` module (`aiter/ops/triton/utils/_triton/arch_info.py`) probes the GPU at import time via `triton.runtime.driver.active.get_current_target().arch`. This returns the **actual GPU** in the container (e.g. `gfx1030`), **not** the cross-compilation target (`TRITON_OVERRIDE_ARCH=gfx1250`). The `GPU_ARCHS` and `AITER_AOT_REPLAY` env vars only affect `import aiter`'s top-level gate — they do NOT affect `arch_info.get_arch()`.

This means:
- `arch_info.is_fp4_avail()` → `False` on a gfx1030 container (even when cross-compiling for gfx1250)
- `arch_info.is_gluon_avail()` → `False`
- Config file lookups go to `configs/gfx1030/` instead of `configs/gfx1250/`

**The downstream IR collection script (`collect_ir.py`) must monkey-patch `arch_info._CACHED_ARCH` to `"gfx1250"` before running any benchmark.** Note in the manifest's `metadata` section which benchmarks have early arch assertions so the IR agent knows to expect this requirement.

## Phase 3: Build run commands

For each (model, kernel_type, shape) triple, construct the exact command to compile and run the kernel using the aiter benchmark script.

### Command format

All benchmark scripts live under `op_tests/op_benchmarks/triton/` and are invoked as Python modules from the aiter repo root:

```bash
cd /root/KernelExtract/aiter
python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 -M 1 -N 7168 -K 2048
```

### CLI flag conventions

**You MUST read each benchmark script's argparse to get the exact flags.** The aiter benchmark CLIs have changed significantly — do not rely on assumptions. Run `--help` for each benchmark to discover the current interface.

The two most common CLI patterns in the current aiter benchmarks are:

1. **`--shape` (multi-value)** — Most GEMM and RMSNorm benchmarks now use `--shape DIM [DIM ...]` to accept dimensions. Example: `--shape 1 7168 2048` for a GEMM with M=1, N=7168, K=2048. The `-M` flag is typically only for selecting a single M value when using `--model`. **Do not use `-N` or `-K` as standalone flags** — they are not accepted by most current benchmarks.

2. **Single-letter short flags** — Attention and RoPE benchmarks use single-dash short flags: `-hq`, `-hk`, `-sq`, `-sk`, `-d`, `-dv`, `-B`, `-S`, `-H`, `-Q`, `-D`, etc.

Known current patterns (verify with `--help` before using):

| Op type | Current CLI format | Notes |
|---------|-------------------|-------|
| GEMM (a16w16, a8w8, blockscale) | `--shape M N K` | Multi-value `--shape`, NOT `-N -K` |
| Batched GEMM | `--shape M N K` with `-B <batch>` | `-B` for batch size |
| MoE GEMM | Often no explicit shapes needed — runs default configs | Check if `--model` or `--shape` is used |
| RMSNorm | `--shape M N` | Two-value `--shape`, NOT `-N` |
| RoPE | `-S <seq> -H <heads> -Q <q_per_kv> -D <dim>` | Boolean-like args need explicit values: `--two_inputs true` NOT `--two_inputs` |
| MHA / FlashAttention | `-hq <q> -hk <kv> -sq <sq> -sk <sk> -d <d>` | Note: `-hk` not `--hkv`, `-d` not `--dqk` |
| Unified Attention | `-hq <q> -hk <kv> -sq <sq> -sk <sk> -d <d>` | Same pattern as MHA |
| MLA | `-b <batch> --seqlen <seq> -tp <tp>` | Model-specific |

**Critical: boolean-like arguments require explicit values.** Many aiter benchmarks use `argparse` with `type=str` or custom parsing for boolean flags. Always pass an explicit value:
- Correct: `--two_inputs true`, `--causal true`, `--cached true`
- Wrong: `--two_inputs` (causes "expected one argument" error)
- Wrong: `--two_inputs` as a bare flag

**When in doubt, use `--model <name>` instead of explicit shapes.** The `--model` flag reads shapes from `model_shapes.json` and passes them correctly through the benchmark's internal argument handling, bypassing CLI format issues. However, explicit shapes are preferred when they work because they make the manifest self-documenting.

### Model-specific invocation

Many benchmark scripts support `--model <name>` which reads shapes from `model_shapes.json` automatically. For the manifest, prefer explicit shape arguments over `--model` so the downstream IR agent knows exactly what shapes are being compiled.

### Cross-compilation note

The downstream IR agent will prepend `TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1` to every command. The run commands in the manifest should NOT include these env vars — they are added by the IR collection agent.

### Validate run commands before including them

**Before adding a run command to the manifest, test that it parses correctly.** For each unique benchmark script, run at least one representative command with `--help` or a dry parse to confirm the arguments are accepted:

```bash
GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 \
  python -m op_tests.op_benchmarks.triton.bench_<type> <your_args> 2>&1 | head -5
```

If the command fails with `error: unrecognized arguments` or `error: expected one argument`, the CLI format is wrong. Re-read the benchmark's `--help` output and fix the command.

**Common pitfalls that cause failures:**
1. Using `-N <val> -K <val>` instead of `--shape M N K` for GEMM/RMSNorm benchmarks
2. Passing boolean flags without values (`--two_inputs` instead of `--two_inputs true`)
3. Using `--hkv` instead of `-hk`, or `--dqk` instead of `-d` for attention benchmarks
4. Some benchmarks (e.g. `bench_gemm_afp4wfp4`) have early `assert arch_info.is_fp4_avail()` checks that fail on non-gfx1250 hardware — these will fail during validation but should still be included in the manifest with a note that they require the arch_info monkey-patch in `collect_ir.py`

## Phase 4: Write the manifest

Write `aiter_model_manifest.json` with this schema:

```json
{
  "metadata": {
    "generated_at": "ISO-8601 timestamp",
    "aiter_repo": "path from forks.txt",
    "aiter_branch": "branch from forks.txt",
    "target_arch": "gfx1250",
    "description": "Model kernel manifest mapping AI models to aiter Triton kernel shapes and benchmark commands"
  },
  "kernel_types": {
    "gemm_a16w16": {
      "benchmark_script": "op_tests/op_benchmarks/triton/bench_gemm_a16w16.py",
      "kernel_source": "aiter/ops/triton/gemm/basic/gemm_a16w16.py",
      "entry_point": "gemm_a16w16"
    }
  },
  "models": {
    "deepseek-v4.1": {
      "aiter_config_files": ["dsv41_bf16_tuned_gemm.csv", "..."],
      "kernels": [
        {
          "op_type": "gemm",
          "kernel_type": "gemm_a16w16",
          "shapes": {
            "M": 1,
            "N": 7168,
            "K": 2048,
            "dtype": "bf16"
          },
          "aiter_kernel_name": "flydsl_hgemm_256x128_gfx1250",
          "run": {
            "benchmark_script": "op_tests/op_benchmarks/triton/bench_gemm_a16w16.py",
            "kernel_source": "aiter/ops/triton/gemm/basic/gemm_a16w16.py",
            "entry_point": "gemm_a16w16",
            "run_command": "python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 -M 1 -N 7168 -K 2048"
          }
        }
      ]
    }
  }
}
```

### Rules for the manifest

- **Limit to 15 invocations per unique benchmark script.** Many models share the same kernel at different shapes. Across the entire manifest, include at most 15 entries that invoke the same benchmark script. Select a diverse spread of shapes (small, medium, large M/N/K values, different dtypes) to maximize IR coverage.
- Every `run_command` must be a complete, copy-pasteable command runnable from the aiter repo root. No placeholders. Use `python` not `python3` (aiter's venv).
- `run_command` must NOT include `TRITON_OVERRIDE_ARCH` or `TRITON_ALWAYS_COMPILE` — those are added by the downstream IR agent.
- Source paths are relative to the aiter repo root.
- Deduplicate: if multiple models use the same kernel at the same shape, each model still gets its own entry, but add a `"shared_with": ["model1", "model2"]` field.
- Include `"performance"` data from CSV configs when available (us, tflops).

## Important notes

- **Target architecture is gfx1250 only.** Ignore rows for other architectures in CSV configs.
- **Use aiter kernels directly.** Do not search the upstream Triton repo for equivalent kernels. The aiter benchmark scripts invoke aiter's own Triton kernels — that is what we want.
- **The aiter config structure may evolve.** Don't hardcode CSV column positions — read the header row.
- **Some kernels may not have a benchmark script.** If a kernel type from the CSVs has no corresponding `bench_*.py`, note it in the manifest with `"run": null` and `"note": "no benchmark script found"`.
- **`model_shapes.json` is the primary source.** CSV configs are supplementary — they add tuned kernel names, performance data, and shapes not covered by `model_shapes.json`.
