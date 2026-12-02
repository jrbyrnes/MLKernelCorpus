# IR Corpus Agent: Install Aiter for Triton IR Generation

## Objective

Install the aiter library from source so that its Triton kernels can be compiled and their LLVM IR collected. Aiter bundles its own Triton fork as a dependency — we use that Triton (not upstream) to compile kernels, ensuring the IR matches what aiter actually runs in production.

We only need aiter's **Triton ops** — not its C++/HIP/CK kernels. The install uses `AITER_TRITON_ONLY=1` to skip the heavy native compilation.

## Setup

Read `forks.txt` in your working directory to find the URL and branch of the **aiter** source repository. Clone it (or use an existing checkout) and check out the specified branch.

## Prerequisites

Ensure the following are installed before building:

- **Python 3.11+** (3.12 or 3.13 recommended)
- **pip** (any recent version)
- **PyTorch with ROCm support** (needed by aiter's Triton kernels to create tensors — install the ROCm variant: `pip install torch --index-url https://download.pytorch.org/whl/rocm6.4` or use a ROCm PyTorch Docker image)
- **git** (for cloning)
- **CMake >= 3.20** and **Ninja** (needed by Triton's build, which runs as part of `pip install`)
- **gcc/g++** or **clang/clang++** with C++20 support (also for Triton's build)

A GPU is **not required** — we are cross-compiling kernels for gfx1250 using `TRITON_OVERRIDE_ARCH`.

## Phase 1: Clone aiter

```bash
cd /root/KernelExtract
git clone --branch <branch> <repo_url> aiter
cd aiter
```

Record the aiter commit hash:
```bash
git rev-parse HEAD
```

## Phase 2: Install aiter (Triton-only mode)

Install pybind11 first (required for aiter's JIT build of `module_aiter_core.so`):

```bash
pip install pybind11
```

Install aiter in editable mode with only Triton ops — skip CK/HIP native kernel compilation:

```bash
cd /root/KernelExtract/aiter
AITER_TRITON_ONLY=1 pip install -e .
```

### What happens during this step

1. **Triton installation**: aiter's `setup.py` / `pyproject.toml` lists Triton as a dependency. Pip will install aiter's pinned Triton version (which may be older than upstream Triton). This includes building Triton's compiler from source (MLIR passes, `triton-opt`, the AMD backend, `libtriton_amd_codegen.so`).

2. **Skip native build**: `AITER_TRITON_ONLY=1` tells aiter's build system to skip compiling the C++/HIP extensions (Composable Kernel GEMMs, ASM kernels, FlyDSL ops). These require a full ROCm toolchain and are not needed for Triton IR collection.

3. **Python package**: aiter's Python code (kernel wrappers, configs, benchmark scripts) is installed in editable mode.

### Build time

The Triton build takes 10–30 minutes depending on CPU count. Set `MAX_JOBS` to control parallelism:

```bash
MAX_JOBS=8 AITER_TRITON_ONLY=1 pip install -e .
```

### Alternative: use pre-installed Triton

If the Docker container already has a compatible Triton installed (e.g. from a ROCm PyTorch image), you can try installing aiter without rebuilding Triton:

```bash
AITER_TRITON_ONLY=1 pip install -e . --no-deps
pip install -r requirements.txt  # install other deps without Triton
```

Then verify that the installed Triton version is compatible with aiter's kernels (Phase 3).

## Phase 3: Verify the installation

### 3.1 Check aiter imports

**Important:** aiter's `__init__` unconditionally detects the live GPU via `rocminfo`. If the Docker container has no gfx1250 GPU (or has an unsupported GPU like gfx1030), you must set `GPU_ARCHS` and `AITER_AOT_REPLAY` to bypass detection:

```bash
GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 python -c "import aiter; print('aiter OK')"
```

Without these env vars, `import aiter` will fail with a GPU arch rejection error on non-gfx1250 hardware.

The Triton ops should also be importable with the same env vars:

```bash
GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 python -c "from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16; print('Triton GEMM kernel OK')"
```

### 3.2 Check Triton is importable

```bash
python -c "import triton; print('Triton version:', triton.__version__)"
```

### 3.3 Check AMD backend

```bash
python -c "from triton.backends.amd.compiler import get_amd_codegen_revision; print('AMD codegen revision:', get_amd_codegen_revision())"
```

### 3.4 Verify cross-compilation and IR dumping

Run a simple benchmark with cross-compilation to gfx1250 and check that LLVM IR is produced. All four env vars are required for headless cross-compilation:

```bash
cd /root/KernelExtract/aiter
rm -rf ~/.triton/cache

GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 \
  TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1 \
  python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 --shape 1 4096 4096 2>&1 || true

# Check for .llir files in the Triton cache
find ~/.triton/cache -name "*.llir" -type f | head -5
```

The benchmark command will likely fail at kernel launch (no gfx1250 GPU, or the gfx1250 kernel requests more shared memory than the actual GPU has), but the Triton JIT compiler produces LLVM IR in the cache before attempting to launch. Finding `.llir` files confirms that the IR collection pipeline will work.

You should see a file like `_gemm_a16w16_bandwidth_bound_kernel.llir` with `target triple = "amdgpu12.50-amd-amdhsa"` confirming gfx1250 targeting.

If no `.llir` files are found, also try the `TRITON_KERNEL_DUMP` approach:

```bash
rm -rf /tmp/triton_ir_dump
GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 \
  TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1 \
  TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=/tmp/triton_ir_dump \
  python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 --shape 1 4096 4096 2>&1 || true

find /tmp/triton_ir_dump -name "*.llir" -type f | head -5
```

### 3.5 Verify model benchmarking tool

```bash
python -c "
import json, os
shapes_path = os.path.join('op_tests/op_benchmarks/triton/model_benchmarking_tool/model_shapes.json')
with open(shapes_path) as f:
    data = json.load(f)
print(f'Models in model_shapes.json: {len(data)}')
for model in sorted(data.keys()):
    kernel_types = list(data[model].keys())
    print(f'  {model}: {len(kernel_types)} kernel types ({", ".join(kernel_types[:3])}...)')
"
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'aiter_hip_ops'`

This is expected with `AITER_TRITON_ONLY=1`. The native HIP extensions are not built. Triton ops should still work — they don't depend on the native extensions. If a specific Triton kernel import fails because it transitively imports a native module, that kernel cannot be used for IR collection without a full aiter build.

### Triton build fails

Same troubleshooting as building Triton from source:
- Ensure CMake >= 3.20, Ninja, and a C++20 compiler are available
- Check that `LLVM_SYSPATH` is not set to an incompatible LLVM
- Try `rm -rf python/build/` in the Triton source (if visible) and reinstall
- Check disk space — the Triton build produces ~2 GB of artifacts

### `TRITON_OVERRIDE_ARCH` not working

Ensure the env var is set in the same shell as the Python command. It must be `gfx1250` (no prefix):

```bash
export TRITON_OVERRIDE_ARCH=gfx1250
export TRITON_ALWAYS_COMPILE=1
```

### PyTorch not finding HIP/ROCm

Install the ROCm variant of PyTorch, not the CPU or CUDA variant:

```bash
python -c "import torch; print('HIP:', torch.version.hip)"
```

This should print a ROCm/HIP version string, not `None`.

### No `.llir` files in cache

The Triton cache location depends on the Triton version:
- Newer Triton: `~/.triton/cache/`
- Older Triton: `~/.triton/cache/` or `$XDG_CACHE_HOME/triton/`

Search more broadly:
```bash
find / -name "*.llir" -newer /tmp/timestamp_marker 2>/dev/null | head -10
```
