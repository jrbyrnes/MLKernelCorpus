# IR Corpus Agent: Generate LLVM IR Corpus for MI450

## Objective

Orchestrate the full pipeline to generate a library of LLVM IR files for AMDGPU MI450 (gfx1250) kernels. This involves:

1. Setting up a Docker environment with ROCm + PyTorch
2. Cloning and installing Triton from source
3. Generating kernel manifests (via subagents)
4. Cross-compiling every kernel for gfx1250 and collecting the LLVM IR
5. Organizing the IR files into `MI450/kernels/` with meaningful names and mappings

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
> I will cross-compile kernels for gfx1250 inside this container. A gfx1250 GPU is not required — only the compilation toolchain."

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

## Phase 1: Clone / Update Triton

Read `MI450/agent/forks.txt` (relative to the MI450KernelCorpus repo root) to find the Triton repository URL and branch.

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
  git clone --branch <branch> <repo_url> triton
  cd triton
  git submodule update --init
  ```

Record the Triton commit hash for later use in manifests:
```bash
cd /root/KernelExtract/triton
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

## Phase 3: Launch Subagents (Manifest Generation + Triton Install)

Launch **multiple subagents in parallel**. Each subagent operates on different tasks and can run concurrently.

### Subagent 1: Aiter Kernel Manifest

Launch a subagent using the prompt from `MI450/agent/extract_aiter_triton_kernels.md`.

When launching this subagent, provide these additional instructions:

- The Triton repository is already cloned at `/root/KernelExtract/triton` on branch `<branch>` — use this checkout instead of cloning a new one. Set the triton path in your working context accordingly.
- The aiter repository must be cloned separately. Read `MI450/agent/forks.txt` for the aiter repo URL and branch. Clone it to `/root/KernelExtract/aiter`.
- Write the output manifest to `/root/MI450KernelCorpus/MI450/agent/aiter_model_manifest.json`. Overwrite if it already exists.
- Your working directory for reading `forks.txt` is `/root/MI450KernelCorpus/MI450/agent/`.
- A reference script exists at `MI450/agent/resources/build_aiter_manifest.py` that can accelerate manifest generation. It parses aiter CSV configs for gfx1250, maps kernels to Triton sources, and builds run commands. You can run it directly (after adjusting the hardcoded paths at the top: `AITER_ROOT`, `TRITON_ROOT`, `OUTPUT_PATH`, `TRITON_COMMIT`) or use it as a reference for the model-name mapping and kernel-to-source logic. **Known issues in the script's output that must be corrected:** (1) it generates `--target hip:gfx1250:64` in run commands, which is not a valid argparse flag — strip it; (2) it uses `--M`/`--N`/`--K` instead of the correct `-M`/`-N`/`-K` short flags; (3) it does not enforce the 15-invocations-per-kernel-script limit — you must trim the output. See `MI450/agent/knowledge/aiter_configs.md` for the full list of known command sanitization issues.

### Subagent 2: Triton Kernel Manifests

Launch a subagent using the prompt from `MI450/agent/extract_triton_kernels.md`.

When launching this subagent, provide these additional instructions:

- The Triton repository is already cloned at `/root/KernelExtract/triton` on branch `<branch>` — use this checkout instead of cloning a new one.
- Write the three output manifests to `/root/MI450KernelCorpus/MI450/agent/`:
  - `vanilla_kernel_manifest.json`
  - `gluon_kernel_manifest.json`
  - `best_kernel_manifest.json`
- Overwrite any existing manifests.
- Your working directory for reading `forks.txt` is `/root/MI450KernelCorpus/MI450/agent/`.

### Subagent 3: Install Triton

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
- Manifest generation is CPU-only. IR extraction needs a gfx1250 GPU; without
  one, generate the manifest and record its IR entries as `skipped`. No model
  serving environment is required.

**Compatibility and adapter updates**

The workload stays fixed while the implementation mapping can change. Source
body changes with unchanged interfaces can use the existing adapters after
regeneration and validation. Source/test moves and renamed symbols can be
resolved by the builder. Changed helper signatures, tensor layouts or dispatch
policies require the agent to review and update the host adapters; this is not
automatic compatibility with arbitrary ATOM versions.

Follow the update procedure in `extract_minimax_m3_kernels.md`: inspect the
selected ATOM revision, update only the necessary host adapters, regenerate the
manifest, then run native UTs and the three extraction commands. Keep kernel
bodies and accuracy tests in ATOM. Do not disable source-hash checks or report
historical measurements as new validation.

If an ATOM revision no longer provides an equivalent operation or compatible
input/output contract, report the incompatibility. Keep all fixed cases and
record failures/skips in the mapping, including during manifest fixup; do not
silently replace kernels, change shapes or drop cases.

**IR extraction handoff**

Use the recorded ATOM commit, cloning the repository if needed, with compatible
AITER dependencies on `PYTHONPATH`. Run each entry's command from the corpus root.
The runner accepts `--manifest` for outputs generated at another path.

Collect only that case's named `.llir` and JSON result in
`/tmp/minimax-m3-corpus/`, not setup IR from the Triton cache. Require exit 0,
JSON `status=success`, one target launch, a matching IR SHA256 and gfx1250 compiler
metadata. Do not reuse old output after a failed run.

Include `atom` in mappings, deduplication and the final report. Record the workload
hash and selected ATOM commit in its mapping, and report native UTs separately
from trace-shape extraction. Reference metrics retain their original revision.

### Wait for all subagents

Wait for all launched subagents to complete before proceeding to Phase 4. If any subagent fails, report the failure to the user and stop.

After all subagents complete, verify these files exist:

- `MI450/agent/aiter_model_manifest.json`
- `MI450/agent/vanilla_kernel_manifest.json`
- `MI450/agent/gluon_kernel_manifest.json`
- `MI450/agent/best_kernel_manifest.json`
- `MI450/agent/atom_model_manifest.json`
- `MI450/agent/OAI_kernel_manifest.json` (this one was pre-created — do not overwrite it)

Also verify that Triton is importable:
```bash
cd /root/KernelExtract/triton
python3 -c "import triton; print(triton.__version__)"
```

## Phase 4: Generate LLVM IR

This is the core work. For each manifest, compile every kernel and collect the LLVM IR.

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
mkdir -p /root/MI450KernelCorpus/MI450/kernels/{OAI,gluon,triton,best,aiter,atom}
```

### IR Collection Procedure

For each manifest except `atom_model_manifest.json`, process each kernel entry
using the procedure below. For ATOM entries, use the
[MiniMax-M3 IR extraction handoff](#additional-subagent-minimax-m3-manifest).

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

### Manifest-to-Directory Mapping

| Manifest File | Output Directory |
|---------------|-----------------|
| `OAI_kernel_manifest.json` | `MI450/kernels/OAI/` |
| `gluon_kernel_manifest.json` | `MI450/kernels/gluon/` |
| `vanilla_kernel_manifest.json` | `MI450/kernels/triton/` |
| `best_kernel_manifest.json` | `MI450/kernels/best/` |
| `aiter_model_manifest.json` | `MI450/kernels/aiter/` |
| `atom_model_manifest.json` | `MI450/kernels/atom/` |

### Processing Order

Process manifests in this order (OAI kernels are highest priority):

1. `OAI_kernel_manifest.json` → `MI450/kernels/OAI/`
2. `gluon_kernel_manifest.json` → `MI450/kernels/gluon/`
3. `best_kernel_manifest.json` → `MI450/kernels/best/`
4. `vanilla_kernel_manifest.json` → `MI450/kernels/triton/`
5. `aiter_model_manifest.json` → `MI450/kernels/aiter/`
6. `atom_model_manifest.json` → `MI450/kernels/atom/`

## Phase 5: Create Mapping Files

In each output subdirectory under `MI450/kernels/`, create a `mapping.json` file that documents which kernel + command produced which `.llir` file. Schema:

```json
{
  "source_manifest": "OAI_kernel_manifest.json",
  "target_arch": "gfx1250",
  "triton_commit": "<commit_hash>",
  "generated_at": "ISO-8601 timestamp",
  "kernels": [
    {
      "filename": "oai7_gqa_prefill_e4m3_B1_Q8192_K8192.llir",
      "label": "OAI #7 GQA Prefill e4m3/e4m3 B1 Q8192 K8192",
      "op_type": "flash_attention",
      "run_command": "python3 third_party/amd/python/examples/gluon/mxfp_fa_cdna5.py --q_type e4m3 ...",
      "source": "third_party/amd/python/examples/gluon/mxfp_fa_cdna5.py",
      "shapes": { "batch": 1, "seqlen_q": 8192, "..." : "..." },
      "status": "success",
      "additional_files": []
    },
    {
      "filename": null,
      "label": "Some kernel that failed",
      "op_type": "gemm",
      "run_command": "python3 ...",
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
- `"status"` is one of: `"success"`, `"compilation_failed"`, `"launch_failed_ir_captured"`, `"import_error"`, `"skipped"`, `"deduplicated"`.
- `"launch_failed_ir_captured"` means the kernel launch failed (no GPU) but the `.llir` was captured from the cache — this is the expected outcome for most kernels during cross-compilation.
- `"deduplicated"` means this kernel produced a `.llir` file identical to another kernel's IR. The original file was removed and `"deduplicated_to"` points to the canonical copy that was kept. This status is set by Phase 5.5.
- `"filename"` is `null` when no `.llir` was produced (or when deduplicated).
- `"additional_files"` lists any extra `.llir` files from helper kernels.
- `"error"` is included only on failure, with a brief (one-line) description.

## Phase 5.5: Deduplicate Kernels

Many kernels compiled with different runtime shape parameters (M, N, K, batch size, dtype) produce identical LLVM IR because those parameters are runtime arguments, not compile-time constants. The same Triton kernel function compiled across different manifests (e.g. aiter model configs mapping to the same gluon kernel) also produces identical IR. This phase removes those redundant copies.

**After Phase 5 (mapping files are written) and before the Final Report**, run the deduplication script:

```bash
cd /root/MI450KernelCorpus
python3 MI450/agent/resources/dedup_kernels.py MI450/kernels
```

The script:
1. Hashes every `.llir` file across all subdirectories
2. Groups files with identical content
3. For each duplicate group, keeps one **canonical** copy based on directory priority: `best` > `OAI` > `gluon` > `aiter` > `triton` (within the same directory, alphabetically first wins)
4. Deletes all non-canonical copies
5. Updates each `mapping.json`:
   - Removed primary kernels: sets `"filename": null`, `"status": "deduplicated"`, adds `"deduplicated_to": "<subdir>/<canonical_file>"`
   - Removed helper kernels: removes them from `"additional_files"` and adds them to `"deduplicated_helpers"` with the canonical pointer
   - Updates `"summary"` to include `"unique_ir"` and `"deduplicated"` counts
6. Writes `MI450/kernels/dedup_report.json` with full removal details

Other source groups, including `atom`, use the fallback priority after `triton`.

The script supports `--dry-run` to preview what would be removed without changing anything. Always run a dry run first if you want to inspect the results.

**Do not skip this phase.** The deduplication is essential — without it, the corpus contains 60%+ redundant files that add no unique IR content.

## Phase 6: Final Report

After processing all manifests, write a Markdown report to `MI450/Report.md` (relative to the MI450KernelCorpus repo root). The report must include:

1. **Header** with generation date, target architecture, Triton commit, and compilation method.
2. **Summary table** with columns: Manifest, Compiled, Deduplicated, Unique IR, Failed, Total — one row per manifest plus a total row. The "Deduplicated" column shows how many kernels had identical IR to another kernel and were removed. "Unique IR" is the number of distinct `.llir` files remaining after deduplication.
3. **Manifests section** listing each manifest file, its kernel count, and a one-line description.
4. **Kernel directories section** showing the output directory tree with .llir counts.
5. **Failure analysis** — for each manifest, a table of failure categories with counts and root causes. Read each `mapping.json` to extract failure counts grouped by error message. If more than 50% of kernels in any manifest failed, note whether this indicates an environment problem or expected skips (config limitations, OOM, intentional test reductions).
6. **Environment section** documenting Docker image, Python/CMake/compiler versions, Triton version, AMD codegen revision, and the cross-compilation method used.
7. **Deduplication summary** — total files before/after dedup, number removed, and a brief explanation of why duplicates arise (runtime-only shape args, same kernel across model configs, etc.).
8. **Known limitations** — any systemic issues discovered during generation (API drift, memory limits, etc.).

Overwrite `MI450/Report.md` if it already exists. The report is the definitive record of this generation run.

## Important Notes

- **Cross-compilation**: `TRITON_OVERRIDE_ARCH=gfx1250` tells the Triton compiler to generate code for gfx1250 regardless of what GPU (if any) is visible. The kernel will compile but not run. This is by design — we only want the LLVM IR.
- **Cache clearing is critical**: always `rm -rf ~/.triton/cache` before each kernel command to ensure the `.llir` file you find corresponds to the kernel you just compiled.
- **Kernel launch failures are expected**: the run commands try to launch the kernel on a GPU that isn't present. The compilation happens before the launch, so the IR is produced. Capture stderr to diagnose whether the failure was at launch time (expected) or at compilation time (unexpected).
- **Do not modify the manifests unless the user explicitly requests it.** By default, manifests are the source of truth. If a manifest entry has an invalid command or unsupported config, record it as failed in the mapping and move on — do not fix the manifest. Only modify manifests when the user has explicitly asked for manifest regeneration or fixup (e.g. "regenerate manifests", "fix the manifests", "update the manifests with working configs"). See **Manifest Fixup** below for the procedure when this is requested.
- **`OAI_kernel_manifest.json` is pre-existing**: it was created before this agent ran and must not be overwritten. The remaining manifests are generated by their Phase 3 subagents.
- **aiter kernels may require aiter to be installed**: if the aiter manifest references kernels in the aiter repo, you may need to `pip install -e .` from the aiter checkout at `/root/KernelExtract/aiter`. Check the `source` field — if it starts with an aiter path, install aiter first.

### Manifest Fixup

**This section only applies when the user has explicitly requested manifest regeneration or fixup.** Do not proactively fix manifests during a normal IR generation run.

When the user requests manifest fixup, apply this procedure after Phase 4 completes:

1. **Analyze failures** in each `mapping.json`. Group failures by root cause (missing flags, wrong arguments, API drift, OOM, unsupported arch, upstream bugs).

2. **For fixable config issues** (wrong flags, missing arguments, incorrect parameter combinations):
   - Consult `MI450/agent/knowledge/` for known working configurations.
   - Test the corrected command in the Docker container to confirm it produces a `.llir` file.
   - If successful, recompile the kernel with the corrected command and collect the IR.

3. **For unfixable issues** (GPU OOM, upstream bugs, unsupported architecture):
   - Unless the source subagent specifies a fixed-workload exception, remove the entry from the manifest entirely. The manifest should only contain kernels that can actually compile.

4. **Write changes back to the manifest files.** After all corrections:
   - Update each manifest JSON file (`MI450/agent/*_manifest.json`) to contain only the kernels that successfully compiled, with their corrected `run_command` values.
   - Preserve the manifest schema and metadata — only modify the kernel entries within `"models"`.
   - Drop any model group that ends up with zero kernels.
   - Do **not** modify `OAI_kernel_manifest.json` unless its entries also failed.
   - For fixed-workload groups, follow their manifest subagent's case-preservation
     rules instead of dropping unresolved entries or changing shapes.

5. **Update the mapping files** to reflect the corrected commands and new compilation results.

6. **Document findings** in `MI450/agent/knowledge/` — write or update config reference files (e.g. `gluon_configs.md`, `vanilla_triton_configs.md`) documenting which configurations work, which don't, and why.
