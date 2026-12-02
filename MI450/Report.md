# MI450 LLVM IR Corpus — Generation Report

**Generated:** 2026-12-02
**Target architecture:** gfx1250 (MI450)
**Upstream Triton commit:** `fff4684b6af96c5a7323f4e7d381770c13e3e6b5` (main)
**Aiter commit:** `ab549a2bab0dd8c9dfa61b926956b3bdc1599c4b` (main)
**Method:** Cross-compilation via `TRITON_OVERRIDE_ARCH=gfx1250` inside ROCm Docker container (no gfx1250 GPU required)

## Summary

| Manifest | Triton Version | Compiled | Deduplicated | Unique IR | Failed | Total |
|----------|---------------|----------|-------------|-----------|--------|-------|
| OAI | 3.9.0 (upstream) | 8 | 2 | 6 | 0 | 8 |
| Gluon | 3.9.0 (upstream) | 167 | 90 | 77 | 0 | 167 |
| Best | 3.9.0 (upstream) | 12 | 0 | 12 | 0 | 12 |
| Triton (vanilla) | 3.9.0 (upstream) | 62 | 44 | 41 | 0 | 62 |
| Aiter | 3.9.0 (aiter's) | 132 | 55 | 126 | 4 | 136 |
| **Total** | | **381** | **191** | **262** | **4** | **385** |

After deduplication, **262 unique `.llir` files** remain across all directories (includes helper kernels from multi-kernel compilations like persistent matmul and flash attention).

## Manifests

| File | Kernels | Description |
|------|---------|-------------|
| `OAI_kernel_manifest.json` | 8 | Pre-existing. GQA/MQA flash attention with MXFP (e4m3, e2m1) at decode and prefill shapes. |
| `gluon_kernel_manifest.json` | 167 | Gluon DSL kernels: MXFP FA (44), FP16 FA (29), MXFP GEMM (48), FP16 GEMM (20), StreamK GEMM (8), Warp-pipeline GEMM (12), MoE (6). Agent-generated from upstream Triton repo exploration. |
| `best_kernel_manifest.json` | 12 | Best single config per op type (GEMM, FA, softmax, layer norm, SwiGLU, reduce, topk, warp pipeline). |
| `vanilla_kernel_manifest.json` | 62 | Standard Triton kernels from tutorials (vector add, softmax, layer norm, GEMM, FA, dropout, extern, grouped GEMM, persistent matmul) and production triton_kernels package (matmul, reduce, SwiGLU, topk, compaction). |
| `aiter_model_manifest.json` | 136 | Model-specific kernels from aiter benchmarks across 20 production ML models (DeepSeek R1/V3/V4, Kimi K2/K3, Qwen 3.5, Llama4, etc.). |

## Kernel directories

```
MI450/kernels/
├── OAI/          6 .llir — MXFP flash attention (prefill + decode)
├── gluon/       77 .llir — Gluon CDNA5 kernels (FA, GEMM, StreamK, Warp Pipeline, MoE)
├── best/        12 .llir — Best config per op (GEMM, FA, softmax, layer norm, SwiGLU, reduce, topk, warp pipeline)
├── triton/      41 .llir — Vanilla Triton tutorials + production kernels (18 primary + 23 helpers)
└── aiter/      126 .llir — Model-specific kernels (attention, GEMM, MoE, RoPE, normalization)
Total:          262 .llir files
```

Each directory contains a `mapping.json` documenting which manifest entry produced which `.llir` file, along with the run command, shapes, and status.

## Failure analysis

### OAI — 0 failures
All 8 MXFP flash attention kernels compiled successfully. 2 were deduplicated to identical `best` entries.

### Gluon — 0 failures (100% compile rate)
All 167 Gluon kernels compiled successfully. 90 were deduplicated — many MXFP FA variants produced identical IR to OAI entries, F16 GEMM variants deduplicated to `best` entries, and kernels differing only in runtime shape parameters (M, N, K) compiled to the same IR.

### Best — 0 failures (100% compile rate)
All 12 best-config kernels compiled successfully. None were deduplicated — each represents a unique kernel configuration.

### Triton (vanilla) — 0 failures (100% compile rate)
All 62 vanilla Triton kernels compiled successfully. 44 were deduplicated — primarily fused softmax, vector add, layer norm, and dropout variants that differ only in runtime shape parameters. The 41 unique files include 18 primary kernels and 23 helper kernels from persistent matmul compilations.

### Aiter — 4 failures (3%)

| Count | Benchmark | Root cause |
|-------|-----------|-----------|
| 2 | bench_gemm_afp4wfp4 | `UnboundLocalError` in aiter benchmark code (aiter bug, not manifest issue) |
| 1 | bench_gemm_a16w16 | OOM: 8 GiB allocation exceeds container GPU memory |
| 1 | Unknown | Compilation failed with no clear error |

## Environment

| Component | Version |
|-----------|---------|
| Docker base | Ubuntu 24.04.5 LTS |
| Python | 3.12.3 |
| PyTorch | 2.14.0+rocm10.1.0 |
| HIP | 7.16.26385 |
| CMake | 3.31.10 |
| g++ | 13.3.0 |
| Upstream Triton | 3.9.0 (`fff4684b6af96c5a7323f4e7d381770c13e3e6b5`) |
| Aiter's Triton | 3.9.0 (installed via aiter's dependencies) |
| Aiter | `ab549a2bab0dd8c9dfa61b926956b3bdc1599c4b` |
| Container GPU | gfx1030 (not used for compilation — cross-compiling for gfx1250) |
| IR capture method | Per-kernel Triton cache isolation (`TRITON_CACHE_DIR`) with `TRITON_KERNEL_DUMP` fallback |

## Deduplication

After IR collection, `dedup_kernels.py` identified and removed **2 redundant `.llir` files** (264 → 262), leaving only unique IR content. The low duplicate count reflects that the agent-generated manifests (iteration 3) already produce diverse kernel configurations with distinct meta-parameters.

The 191 entries marked as "deduplicated" in mapping files represent manifest entries whose compiled IR was identical to another entry's. This arises from:

1. **Runtime-only shape parameters.** Triton's JIT compiles once per unique set of meta-parameters (block sizes, num_warps, pipeline config). Shape parameters like M, N, K are runtime arguments — kernels that differ only in these values produce identical IR. Example: all fused_softmax variants (n1024/n4096/n8192) compiled to the same IR.

2. **Same kernel across manifests.** Different manifests reference the same underlying Triton kernel. Example: gluon MXFP FA variants deduplicated to OAI's prefill/decode kernels, and gluon F16 GEMM variants deduplicated to best's GEMM config.

3. **Same kernel across model configs.** Aiter kernels with identical shapes across different models (DeepSeek-R1, Kimi-K2, Qwen3, etc.) produced identical IR — many GEMM, MoE, and normalization kernels share the same IR despite being derived from different model configs.

4. **Helper kernel duplicates.** Multi-kernel compilations (persistent matmul, flash attention) produce multiple helper kernels, some of which are identical across different primary kernels.

Canonical copy priority: `best` > `OAI` > `gluon` > `aiter` > `triton`. Deduplicated entries remain in each `mapping.json` with `"status": "deduplicated"` and a `"deduplicated_to"` pointer, preserving full provenance.

## Improvements from iteration 2 → 3

This iteration used **agent-generated manifests** (167 gluon, 62 vanilla, 12 best) instead of static script-generated manifests (61 gluon, 29 vanilla, 16 best), nearly tripling coverage. All manifest bug fixes from iteration 2 were applied directly to the manifest JSON, and the static snapshot scripts (`gen_triton_manifests.py`, `build_triton_manifest.py`) were removed to prevent future regressions.

| Metric | Iteration 2 | Iteration 3 | Change |
|--------|------------|------------|--------|
| Total manifest entries | 250 | 385 | +54% |
| Compiled successfully | 214 | 381 | +78% |
| Unique IR files | 199 | 262 | +32% |
| Gluon compile rate | 66% (40/61) | 100% (167/167) | +34pp |
| Vanilla compile rate | 83% (24/29) | 100% (62/62) | +17pp |
| Best compile rate | 63% (10/16) | 100% (12/12) | +37pp |

Key fixes applied to manifests for iteration 3:
- **StreamK GEMM**: Changed `--num-buffers 3` → `--num-buffers 2` when paired with `--num-warps 8` (avoids PassManager failure)
- **MoE non-baseline schedules**: Removed incorrect `--scale_preshuffled` flag (only valid for `mxfp_gemm_cdna5.py`, not `moe_cdna5.py`)

## Known limitations

1. **Aiter afp4wfp4 bug.** 2 aiter GEMM kernels fail with `UnboundLocalError` in the aiter benchmark code when fp4 dtypes are used. This is an aiter bug, not a manifest or environment issue.

2. **Aiter OOM.** 1 aiter GEMM kernel exceeds 8 GiB container GPU memory. May compile on systems with more GPU memory.

3. **Block-scaled matmul tutorial is CDNA4-only.** The `10-block-scaled-matmul.py` tutorial only supports `gfx950` (MI300). The equivalent gfx1250 functionality is covered by `mxfp_gemm_cdna5.py` in the Gluon manifest. Not included in vanilla manifest.
