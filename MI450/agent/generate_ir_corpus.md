# IR Corpus Agent: Generate LLVM IR Corpus for MI450

## Objective

Orchestrate the full pipeline to generate a library of LLVM IR files for AMDGPU MI450 (gfx1250) kernels. The corpus covers three sources:

1. **Upstream Triton kernels** — vanilla Triton tutorials/`triton_kernels` and Gluon examples from the upstream Triton repo, compiled with upstream Triton
2. **Aiter model kernels** — Triton kernels from the aiter repo (the kernels actually used in production ML inference), compiled with aiter's own bundled Triton
3. **ATOM model kernels** from the fixed MiniMax-M3 workload, compiled with upstream Triton in Stage A.

These require **two separate Triton installs** (upstream Triton and aiter's pinned Triton), so the pipeline runs in two stages:

- **Stage A**: Install upstream Triton → generate vanilla/Gluon/best and ATOM manifests → compile those kernels → collect IR
- **Stage B**: Install aiter (which installs its own Triton, overwriting upstream) → generate aiter manifest → compile those kernels → collect IR

The base working directory for this agent is the **MI450KernelCorpus** repository root.

## Phase 0: Docker Environment

**This agent requires the user to provide a ROCm PyTorch-compatible Docker container.**

Before doing any work, check whether the user has provided a Docker image or container. If they have not, **stop immediately** and inform the user:

> "I need a ROCm PyTorch-compatible Docker container to proceed. Please provide a Docker image name (e.g. `rocm/pytorch:rocm6.4_ubuntu22.04_py3.12_pytorch_release_2.7.0`) or a running container ID. The container must have:
> - ROCm 6.x+ runtime
> - PyTorch with ROCm/HIP support
> - Python 3.11+
> - CMake >= 3.20, Ninja, and a C++20 compiler (gcc 11+ or clang 14+)
>
> I will cross-compile kernels for gfx1250 inside this container. ATOM can use any visible HIP GPU for tensor allocation. Only native validation needs gfx1250."

Do not attempt to proceed without a Docker environment.

### Launching the Docker

Once the user provides a Docker image/container:

1. Launch the Docker container (or exec into the running one), mounting the MI450KernelCorpus repo:

   ```bash
   docker run -it \
     -v /path/to/MI450KernelCorpus:/root/MI450KernelCorpus \
     <docker_image> \
     /bin/bash
   ```

   Adjust the mount path based on where MI450KernelCorpus lives on the host.

2. Inside the container, navigate to or create the working directory:

   ```bash
   mkdir -p /root/KernelExtract
   cd /root/KernelExtract
   ```

## Phase 1: Clone / Update Repos

Read `MI450/agent/forks.txt` (relative to the MI450KernelCorpus repo root) to find the repository URLs and branches for Triton, aiter and ATOM. The MiniMax-M3 subagent manages the ATOM checkout.

### Clone Triton

- If `/root/KernelExtract/triton` already exists, update it:
  ```bash
  cd /root/KernelExtract/triton
  git fetch origin
  git checkout <branch>
  git pull origin <branch>
  git submodule update --init
  ```

- If it does not exist, clone it:
  ```bash
  cd /root/KernelExtract
  git clone --branch <branch> <triton_repo_url> triton
  cd triton
  git submodule update --init
  ```

Record the Triton commit hash:
```bash
cd /root/KernelExtract/triton
git rev-parse HEAD
```

### Clone aiter

- If `/root/KernelExtract/aiter` already exists, update it:
  ```bash
  cd /root/KernelExtract/aiter
  git fetch origin
  git checkout <branch>
  git pull origin <branch>
  ```

- If it does not exist, clone it:
  ```bash
  cd /root/KernelExtract
  git clone --branch <branch> <aiter_repo_url> aiter
  ```

Record the aiter commit hash:
```bash
cd /root/KernelExtract/aiter
git rev-parse HEAD
```

## Phase 2: Verify Docker Requirements

Before launching any subagents, verify the Docker container meets Triton's build requirements. Check each of the following:

| Requirement | Check Command | Minimum |
|-------------|--------------|---------|
| Python version | `python3 --version` | 3.11+ |
| CMake version | `cmake --version` | 3.20+ |
| Ninja | `ninja --version` | any |
| C++ compiler | `g++ --version` or `clang++ --version` | C++20 support (gcc 11+ or clang 14+) |
| PyTorch ROCm | `python3 -c "import torch; print(torch.version.hip)"` | Must print a version, not `None` |
| pip | `pip --version` | any |

If **any** requirement is not met, **stop immediately** and report to the user:

> "The Docker container does not meet the following requirements for building Triton:
> - [list each unmet requirement with what was found vs. what is needed]
>
> Please provide a container that satisfies all requirements."

Do not attempt to work around missing requirements by installing them — the user chose the Docker image and must provide one that works.

---

# STAGE A: Upstream Triton Kernels

This stage installs upstream Triton and compiles vanilla/Gluon kernels from the Triton repo.

## Phase 3A: Launch Subagents (Triton Manifests + Triton Install)

Launch **multiple subagents in parallel**. Each subagent operates on different tasks and can run concurrently.

### Subagent A1: Aiter Model Manifest

Launch a subagent using the prompt from `MI450/agent/extract_aiter_triton_kernels.md`.

When launching this subagent, provide these additional instructions:

- The aiter repository is already cloned at `/root/KernelExtract/aiter` on branch `<branch>`.
- Write the output manifest to `/root/MI450KernelCorpus/MI450/agent/aiter_model_manifest.json`. Overwrite if it already exists.
- Your working directory for reading `forks.txt` is `/root/MI450KernelCorpus/MI450/agent/`.
- A reference script exists at `MI450/agent/resources/build_aiter_manifest.py` that can accelerate manifest generation. See `extract_aiter_triton_kernels.md` for details.

### Subagent A2: Triton Kernel Manifests

Launch a subagent using the prompt from `MI450/agent/extract_triton_kernels.md`.

When launching this subagent, provide these additional instructions:

- The Triton repository is already cloned at `/root/KernelExtract/triton` on branch `<branch>` — use this checkout instead of cloning a new one.
- Write the three output manifests to `/root/MI450KernelCorpus/MI450/agent/`:
  - `vanilla_kernel_manifest.json`
  - `gluon_kernel_manifest.json`
  - `best_kernel_manifest.json`
- Overwrite any existing manifests.
- Your working directory for reading `forks.txt` is `/root/MI450KernelCorpus/MI450/agent/`.

### Subagent A3: Install Upstream Triton

Launch a subagent using the prompt from `MI450/agent/install_triton_amdgpu.md`.

When launching this subagent, provide these additional instructions:

- The Triton repository is already cloned at `/root/KernelExtract/triton` — use this checkout. Do not clone again.
- The branch is already checked out. Proceed directly to installing build dependencies and building Triton.
- Install Triton in editable mode (`pip install -e . --no-build-isolation`) from `/root/KernelExtract/triton`.
- After installation, verify that `import triton` works and that the AMD codegen library is loaded (`get_amd_codegen_revision()` returns a value).
- Skip the GPU visibility check — there may not be a gfx1250 GPU in this Docker. We are cross-compiling.
- Skip the "run a Gluon kernel" verification — kernels will not run without the target GPU.
- Do verify that IR dumping works by checking that `TRITON_KERNEL_DUMP=1` produces `.llir` files from the vector-add tutorial (this tutorial may work even without a GPU, or may fail at launch but still produce cached IR — either is acceptable as long as .llir files appear).

### Additional subagent: MiniMax-M3 manifest

Use `MI450/agent/extract_minimax_m3_kernels.md` for this source group.

**Workload and refresh**

- Fixed input: `MI450/agent/workloads/minimax_m3.json`, extracted from the existing
  trace/breakdown. Keep its three case IDs, shapes, dtypes and attribution. Do not
  regenerate the workload, collect another trace or run the full model.
- Implementation: the ATOM repository/branch in `MI450/agent/forks.txt`, using
  `/root/KernelExtract/ATOM` or the supplied checkout.
- Output: `MI450/agent/atom_model_manifest.json`. During manifest regeneration,
  or if this output is missing or its workload hash is stale, launch this
  subagent to rebuild it from the fixed input and selected source checkout.
- In reuse mode, check `workload_sha256` and use the ATOM commit recorded in the
  manifest. Updating ATOM requires regeneration and adapter review.
- Manifest generation is CPU-only. IR extraction requires a visible HIP GPU
  for tensors. Without one, generate the manifest and mark IR and native tests
  as `skipped`. No model serving environment is required.

**Compatibility and adapter updates**

The workload stays fixed while the implementation mapping can change. Source
body changes with unchanged interfaces can use the existing adapters after
regeneration and validation. Source/test moves and renamed symbols can be
resolved by the builder. Changed helper signatures, tensor layouts or dispatch
policies require the agent to review and update the host adapters; this is not
automatic compatibility with arbitrary ATOM versions.

Follow the update procedure in `extract_minimax_m3_kernels.md`: inspect the
selected ATOM revision, update only the necessary host adapters, regenerate the
manifest, then validate according to the available hardware below. Keep kernel
bodies and accuracy tests in ATOM. Do not disable source-hash checks or report
historical measurements as new validation.

If an ATOM revision no longer provides an equivalent operation or compatible
input/output contract, report the incompatibility. Keep all fixed cases and
record failures/skips in the mapping, including during manifest fixup; do not
silently replace kernels, change shapes or drop cases.

**IR extraction handoff**

Use the recorded ATOM commit, cloning the repository if needed, with compatible
AITER dependencies on `PYTHONPATH` and the Stage A Triton installation. Run each
entry's command from the corpus root in a fresh process. The runner accepts
`--manifest` for outputs generated at another path.

- On gfx1250, run ATOM's native UTs and the unmodified extraction commands.
  Require `status=success`, one target launch and `gpu_completion_confirmed=true`.
- On another HIP GPU, append `--target-arch gfx1250` to each extraction command.
  This sets `TRITON_OVERRIDE_ARCH` before importing Triton and compiles without
  launching. Require `status=cross_compiled`, zero target launches and
  `gpu_completion_confirmed=false`. Record `host_architecture` in the mapping
  and mark native gfx1250 UTs as skipped.

Collect only that case's named `.llir` and JSON result in
`/tmp/minimax-m3-corpus/`. Require exit 0, the corresponding JSON result above,
a matching IR SHA256 and HIP gfx1250 wave32 compiler metadata. Do not collect
setup IR from the cache or reuse old output after a failed run.

Include `atom` in mappings, deduplication and the final report. Record the workload
hash and selected ATOM commit in its mapping, and report native UTs separately
from trace-shape extraction. Reference metrics retain their original revision.

### Wait for all Stage A subagents

Wait for all launched subagents to complete before proceeding. If any subagent fails, report the failure to the user and stop.

After all subagents complete, verify these files exist:

- `MI450/agent/aiter_model_manifest.json`
- `MI450/agent/vanilla_kernel_manifest.json`
- `MI450/agent/gluon_kernel_manifest.json`
- `MI450/agent/best_kernel_manifest.json`
- `MI450/agent/atom_model_manifest.json`
- `MI450/agent/OAI_kernel_manifest.json` (this one was pre-created — do not overwrite it)

Also verify that upstream Triton is importable:
```bash
cd /root/KernelExtract/triton
python3 -c "import triton; print(triton.__version__)"
```

## Phase 4A: Generate LLVM IR (Upstream Triton Kernels)

Compile every kernel from the upstream Triton manifests and collect the LLVM IR. **Do NOT process the aiter manifest in this phase** — it requires aiter's own Triton (Stage B).

### Setup

```bash
cd /root/KernelExtract/triton
```

Set the environment for cross-compilation to gfx1250:

```bash
export TRITON_OVERRIDE_ARCH=gfx1250
export TRITON_ALWAYS_COMPILE=1
```

Create the output directories:

```bash
mkdir -p /root/MI450KernelCorpus/MI450/kernels/{OAI,gluon,triton,best,atom}
```

### IR Collection Procedure

For ATOM, follow the [MiniMax-M3 IR extraction handoff](#additional-subagent-minimax-m3-manifest) from the corpus root.

For **each manifest file** (OAI, gluon, best, vanilla — NOT aiter), process **each kernel entry** using this procedure:

1. **Clear the Triton cache** to ensure a clean mapping:
   ```bash
   rm -rf ~/.triton/cache
   ```

2. **Generate a meaningful filename** from the kernel entry. Use the `label` field (or construct one from `op_type` + key shape parameters). Sanitize for filesystem use (replace spaces/slashes with underscores, lowercase). Examples:
   - `oai7_gqa_prefill_e4m3_B1_Q8192_K8192`
   - `mxfp_gemm_sliceMNK_fp8_M8192_N8192_K1024_w4`
   - `softmax_N4096_w4`

3. **Run the kernel command** from the manifest. The command is in the `run_command` field of the `gluon` or `triton` object (use whichever is non-null; prefer `gluon` if both exist). Prepend the cross-compilation env vars:

   ```bash
   cd /root/KernelExtract/triton
   TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1 \
     <run_command> 2>&1 || true
   ```

   **The command will likely fail at kernel launch** because there is no gfx1250 GPU. This is expected. The Triton JIT compiler still compiles the kernel and produces the LLVM IR in the cache before attempting to launch. The `|| true` ensures the script continues.

   If the command fails before compilation (e.g. import error, argument error), note it in the mapping file and move on.

4. **Find the generated .llir file** in the Triton cache:
   ```bash
   find ~/.triton/cache -name "*.llir" -type f
   ```

   There should be exactly one `.llir` file (since the cache was cleared before this run). If there are multiple (some kernels compile helper kernels), collect all of them — name the primary one with the kernel name and suffix additional ones with `_helper1`, `_helper2`, etc.

   If no `.llir` file is found, the compilation failed before producing LLVM IR. Note this in the mapping file as a failure and move on.

5. **Copy the .llir file** to the appropriate output directory:
   ```bash
   cp <path_to_llir> /root/MI450KernelCorpus/MI450/kernels/<subdirectory>/<meaningful_name>.llir
   ```

6. **Also try TRITON_KERNEL_DUMP** as a fallback if the cache approach fails for a particular kernel:
   ```bash
   rm -rf /tmp/triton_ir_dump
   TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1 \
     TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=/tmp/triton_ir_dump \
     <run_command> 2>&1 || true
   find /tmp/triton_ir_dump -name "*.llir" -type f
   ```

### Manifest-to-Directory Mapping (Stage A)

| Manifest File | Output Directory |
|---------------|-----------------|
| `OAI_kernel_manifest.json` | `MI450/kernels/OAI/` |
| `gluon_kernel_manifest.json` | `MI450/kernels/gluon/` |
| `vanilla_kernel_manifest.json` | `MI450/kernels/triton/` |
| `best_kernel_manifest.json` | `MI450/kernels/best/` |
| `atom_model_manifest.json` | `MI450/kernels/atom/` |

### Processing Order (Stage A)

Process manifests in this order (OAI kernels are highest priority):

1. `OAI_kernel_manifest.json` → `MI450/kernels/OAI/`
2. `gluon_kernel_manifest.json` → `MI450/kernels/gluon/`
3. `best_kernel_manifest.json` → `MI450/kernels/best/`
4. `vanilla_kernel_manifest.json` → `MI450/kernels/triton/`
5. `atom_model_manifest.json` → `MI450/kernels/atom/`

## Phase 5A: Create Mapping Files (Stage A)

In each output subdirectory, create a `mapping.json` with the schema documented in Phase 5B below (same schema for both stages).

---

# STAGE B: Aiter Triton Kernels

This stage installs aiter (which brings its own Triton, overwriting upstream Triton) and compiles the kernels that production ML models actually use.

## Phase 3B: Install Aiter

Launch a subagent using the prompt from `MI450/agent/install_aiter.md`.

When launching this subagent, provide these additional instructions:

- The aiter repository is already cloned at `/root/KernelExtract/aiter`.
- Install aiter in Triton-only mode: `AITER_TRITON_ONLY=1 pip install -e .` from `/root/KernelExtract/aiter`.
- **This will overwrite the upstream Triton installed in Stage A.** This is expected — aiter pins its own Triton version.
- Install `pybind11` before aiter (`pip install pybind11`).
- After installation, verify that `import aiter` and `import triton` work. **Important:** aiter requires `GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1` env vars when no gfx1250 GPU is present — these bypass aiter's live GPU detection.
- Verify that IR dumping works by running a simple aiter benchmark with `GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1` and checking for `.llir` files.
- Skip the GPU visibility check — there is no gfx1250 GPU. We are cross-compiling.

Wait for this subagent to complete before proceeding. Verify that aiter's Triton is importable:

```bash
cd /root/KernelExtract/aiter
python3 -c "import triton; print(triton.__version__)"
```

**Note:** the Triton version printed here may differ from the upstream Triton version used in Stage A. This is correct — aiter pins its own Triton.

## Phase 4B: Generate LLVM IR (Aiter Kernels)

Now compile every kernel from the **aiter manifest only** using aiter's Triton.

### Setup

```bash
cd /root/KernelExtract/aiter
export GPU_ARCHS=gfx1250
export AITER_AOT_REPLAY=1
export TRITON_OVERRIDE_ARCH=gfx1250
export TRITON_ALWAYS_COMPILE=1
mkdir -p /root/MI450KernelCorpus/MI450/kernels/aiter
```

**Note:** `GPU_ARCHS=gfx1250` and `AITER_AOT_REPLAY=1` are required because aiter's `__init__` unconditionally detects the live GPU via `rocminfo`. Without these, `import aiter` will fail on non-gfx1250 hardware. These env vars bypass GPU detection and use the AOT replay codepath instead.

### IR Collection Procedure

Same procedure as Phase 4A, but:
- Working directory is `/root/KernelExtract/aiter` (not `/root/KernelExtract/triton`)
- The `run_command` is in the `run` object of each kernel entry (not `gluon` or `triton`)
- Run commands invoke aiter benchmark scripts as Python modules (e.g. `python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 -M 1 -N 7168 -K 2048`)
- All four env vars must be set: `GPU_ARCHS`, `AITER_AOT_REPLAY`, `TRITON_OVERRIDE_ARCH`, `TRITON_ALWAYS_COMPILE`

For each kernel entry in `aiter_model_manifest.json`:

1. Clear Triton cache: `rm -rf ~/.triton/cache`
2. Run the command: `GPU_ARCHS=gfx1250 AITER_AOT_REPLAY=1 TRITON_OVERRIDE_ARCH=gfx1250 TRITON_ALWAYS_COMPILE=1 <run_command> 2>&1 || true`
3. Find `.llir` files: `find ~/.triton/cache -name "*.llir" -type f`
4. Copy to `MI450/kernels/aiter/`

### Manifest-to-Directory Mapping (Stage B)

| Manifest File | Output Directory |
|---------------|-----------------|
| `aiter_model_manifest.json` | `MI450/kernels/aiter/` |

## Phase 5B: Create Mapping Files

In each output subdirectory under `MI450/kernels/` (from both stages), create a `mapping.json` file that documents which kernel + command produced which `.llir` file. Schema:

```json
{
  "source_manifest": "aiter_model_manifest.json",
  "target_arch": "gfx1250",
  "triton_version": "<triton.__version__ used for this stage>",
  "source_commit": "<triton, aiter or ATOM commit hash>",
  "generated_at": "ISO-8601 timestamp",
  "kernels": [
    {
      "filename": "deepseek_v4_1_gemm_bf16_m1_n7168_k2048.llir",
      "label": "DeepSeek-V4.1 BF16 GEMM M=1 N=7168 K=2048",
      "op_type": "gemm",
      "run_command": "python -m op_tests.op_benchmarks.triton.bench_gemm_a16w16 -M 1 -N 7168 -K 2048",
      "source": "aiter/ops/triton/gemm/basic/gemm_a16w16.py",
      "shapes": { "M": 1, "N": 7168, "K": 2048, "dtype": "bf16" },
      "status": "success",
      "additional_files": []
    },
    {
      "filename": null,
      "label": "Some kernel that failed",
      "op_type": "moe",
      "run_command": "...",
      "source": "...",
      "shapes": {},
      "status": "compilation_failed",
      "error": "brief error description",
      "additional_files": []
    }
  ],
  "summary": {
    "total": 10,
    "success": 8,
    "failed": 2
  }
}
```

### Rules for mapping.json

- **Every kernel entry** from the manifest must appear in the mapping, even if it failed.
- `"status"` is one of: `"success"`, `"cross_compiled"`, `"compilation_failed"`, `"launch_failed_ir_captured"`, `"import_error"`, `"skipped"`, `"deduplicated"`.
- `"cross_compiled"` means the runner compiled the target and collected IR without attempting a launch. Count the IR in the corpus and report native validation separately.
- `"launch_failed_ir_captured"` means the kernel launch failed (no GPU) but the `.llir` was captured from the cache — this is the expected outcome for most kernels during cross-compilation.
- `"deduplicated"` means this kernel produced a `.llir` file identical to another kernel's IR. The original file was removed and `"deduplicated_to"` points to the canonical copy that was kept. This status is set by Phase 6.
- `"filename"` is `null` when no `.llir` was produced (or when deduplicated).
- `"additional_files"` lists any extra `.llir` files from helper kernels.
- `"error"` is included only on failure, with a brief (one-line) description.

---

# Post-Processing (after both stages)

## Phase 6: Deduplicate Kernels

Many kernels compiled with different runtime shape parameters (M, N, K, batch size, dtype) produce identical LLVM IR because those parameters are runtime arguments, not compile-time constants. The same Triton kernel function compiled across different manifests (e.g. aiter model configs mapping to the same gluon kernel) also produces identical IR. This phase removes those redundant copies.

**After both stages complete (all mapping files are written) and before the Final Report**, run the deduplication script:

```bash
cd /root/MI450KernelCorpus
python3 MI450/agent/resources/dedup_kernels.py MI450/kernels
```

The script:
1. Hashes every `.llir` file across all subdirectories
2. Groups files with identical content
3. For each duplicate group, keeps one **canonical** copy based on directory priority: `best` > `OAI` > `gluon` > `aiter` > `triton` > `atom` (within the same directory, alphabetically first wins)
4. Deletes all non-canonical copies
5. Updates each `mapping.json`:
   - Removed primary kernels: sets `"filename": null`, `"status": "deduplicated"`, adds `"deduplicated_to": "<subdir>/<canonical_file>"`
   - Removed helper kernels: removes them from `"additional_files"` and adds them to `"deduplicated_helpers"` with the canonical pointer
   - Updates `"summary"` to include `"unique_ir"` and `"deduplicated"` counts
6. Writes `MI450/kernels/dedup_report.json` with full removal details

The script supports `--dry-run` to preview what would be removed without changing anything. Always run a dry run first if you want to inspect the results.

**Do not skip this phase.** The deduplication is essential — without it, the corpus contains 60%+ redundant files that add no unique IR content.

## Phase 7: Final Report

After processing all manifests, write a Markdown report to `MI450/Report.md` (relative to the MI450KernelCorpus repo root). The report must include:

1. **Header** with generation date, target architecture, upstream Triton commit, aiter commit, and compilation method.
2. **Summary table** with columns: Manifest, Triton Version, Compiled, Deduplicated, Unique IR, Failed, Total — one row per manifest plus a total row. The "Triton Version" column distinguishes which Triton was used (upstream vs. aiter's).
3. **Manifests section** listing each manifest file, its kernel count, and a one-line description.
4. **Kernel directories section** showing the output directory tree with .llir counts.
5. **Failure analysis** — for each manifest, a table of failure categories with counts and root causes. Read each `mapping.json` to extract failure counts grouped by error message. If more than 50% of kernels in any manifest failed, note whether this indicates an environment problem or expected skips (config limitations, OOM, intentional test reductions).
6. **Environment section** documenting Docker image, Python/CMake/compiler versions, both Triton versions (upstream and aiter's), aiter commit, and the cross-compilation method used.
7. **Deduplication summary** — total files before/after dedup, number removed, and a brief explanation of why duplicates arise (runtime-only shape args, same kernel across model configs, same kernel in upstream Triton and aiter, etc.).
8. **Known limitations** — any systemic issues discovered during generation (API drift, memory limits, etc.).

Overwrite `MI450/Report.md` if it already exists. The report is the definitive record of this generation run.

## Important Notes

- **Two Triton versions**: Stage A uses upstream Triton (from the Triton repo). Stage B uses aiter's bundled Triton. These may produce different IR for the same kernel — this is expected and valuable for the corpus.
- **Stage order matters**: Stage A must complete before Stage B starts, because installing aiter overwrites upstream Triton. All upstream Triton IR must be collected first.
- **Cross-compilation**: `TRITON_OVERRIDE_ARCH=gfx1250` tells the Triton compiler to generate code for gfx1250 regardless of what GPU (if any) is visible. The kernel will compile but not run. This is by design — we only want the LLVM IR.
- **Cache clearing is critical**: always `rm -rf ~/.triton/cache` before each kernel command to ensure the `.llir` file you find corresponds to the kernel you just compiled.
- **Kernel launch failures are expected**: the run commands try to launch the kernel on a GPU that isn't present. The compilation happens before the launch, so the IR is produced. Capture stderr to diagnose whether the failure was at launch time (expected) or at compilation time (unexpected).
- **Do not modify the manifests unless the user explicitly requests it.** By default, manifests are the source of truth. If a manifest entry has an invalid command or unsupported config, record it as failed in the mapping and move on — do not fix the manifest. Only modify manifests when the user has explicitly asked for manifest regeneration or fixup.
- **`OAI_kernel_manifest.json` is pre-existing**: it was created before this agent ran and must not be overwritten. The other manifests are generated by subagents.
- **Working directory differs between stages**: Stage A runs from `/root/KernelExtract/triton` (ATOM commands run from the corpus root), Stage B runs from `/root/KernelExtract/aiter`.

### Do NOT use static snapshot scripts for manifest generation

**Never use pre-existing Python scripts to generate triton manifests** (e.g. `gen_triton_manifests.py`, `build_triton_manifest.py`, or any similar scripts that hard-code kernel configurations). These scripts are static snapshots of kernel configurations at a point in time and become stale as the upstream repos evolve. The whole purpose of this corpus is to track upstream changes agentically — static scripts contradict that goal.

Instead, always generate triton manifests agentically by following `extract_triton_kernels.md`. That prompt instructs the agent to explore the actual repo, read `--help` output, and build comprehensive manifests from what currently exists. The `build_aiter_manifest.py` script is an exception — it dynamically reads `model_shapes.json` and CSV configs at runtime rather than hard-coding configurations.

If you find static manifest-generation scripts in the `resources/` directory, **do not run them**. Report their existence to the user so they can be removed.

### Manifest Validation

After manifests are generated (whether by the `extract_triton_kernels.md` subagent or restored from a previous run), validate them against known failure patterns before running IR collection. The `extract_triton_kernels.md` prompt contains a "Known failures and fixes" section that documents common issues — the validation below is a programmatic safety net for cases the subagent might miss.

Run this validation on the gluon, vanilla, and best manifests:

1. **MoE action**: Scan for `--action e2d` — it does not exist. Replace with `--action e2e`.
2. **MXFP GEMM dtype**: Scan for `float8_e2m1` in dtype arguments — replace with `float4`.
3. **MXFP GEMM non-baseline schedules**: Any `mxfp_gemm_cdna5.py` entry using `--schedule sliceMNK`, `sliceNK`, or `sliceK` must include `--scale_preshuffled`. Add it if missing. **Note:** this flag is specific to `mxfp_gemm_cdna5.py` — do NOT add it to other scripts like `moe_cdna5.py` even if they use non-baseline schedules.
4. **F16 GEMM warp-specialized**: Any entry with `--warp-specialized` must use `--num-warps 8`, not `--num-warps 4`.
5. **Warp Pipeline mxfp8**: Any entry using `--dtype mxfp8` must include `--mxfp8-tile` and `--mxfp8-cluster` flags. Default: `--mxfp8-tile 128 --mxfp8-cluster 1`.
6. **triton_kernels API renames**: Check for stale function names — `swiglu_fwd` → `swiglu`, `topk_fwd` → `topk_forward`, `compact` → `compaction`.
7. **StreamK PassManager failure**: The combination `--num-warps 8 --num-buffers 3` causes an internal MLIR PassManager crash. Replace `--num-buffers 3` with `--num-buffers 2` when paired with `--num-warps 8`.

These checks can be automated with a simple Python script that loads each manifest JSON, scans `run_command` fields, and applies fixes. Log every fix applied so the user can review.

### Manifest Fixup (Post-Collection)

**This section only applies when the user has explicitly requested manifest fixup after IR collection.** Do not proactively fix manifests during a normal IR generation run.

For ATOM, follow the MiniMax-M3 adapter update procedure above and retain all three fixed cases. For the other sources, apply this procedure after IR generation completes:

1. **Analyze failures** in each `mapping.json`. Group failures by root cause (missing flags, wrong arguments, API drift, OOM, unsupported arch, upstream bugs).

2. **For fixable config issues** (wrong flags, missing arguments, incorrect parameter combinations):
   - Test the corrected command in the Docker container to confirm it produces a `.llir` file.
   - If successful, recompile the kernel with the corrected command and collect the IR.

3. **For unfixable issues** (GPU OOM, upstream bugs, unsupported architecture):
   - Remove the entry from the manifest entirely. The manifest should only contain kernels that can actually compile.

4. **Write changes back to the manifest files.** After all corrections:
   - Update each manifest JSON file (`MI450/agent/*_manifest.json`) to contain only the kernels that successfully compiled, with their corrected `run_command` values.
   - Preserve the manifest schema and metadata — only modify the kernel entries within `"models"`.
   - Drop any model group that ends up with zero kernels.
   - Do **not** modify `OAI_kernel_manifest.json` unless its entries also failed.

5. **Update the mapping files** to reflect the corrected commands and new compilation results.
