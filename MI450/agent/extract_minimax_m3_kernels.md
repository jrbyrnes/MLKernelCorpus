# Generate the MiniMax-M3 manifest

Generate `MI450/agent/atom_model_manifest.json` from the fixed workload in
`MI450/agent/workloads/minimax_m3.json` and the selected ATOM checkout.
Run commands below from the corpus root.

## Workload

The workload file is the saved extraction from the existing trace and breakdown.
It records the three selected cases, shapes, dtypes, sheet rows and kernel hints.
The raw trace and workbook are not needed to regenerate the manifest.
Treat it as an input, not a generated manifest. Do not overwrite it during
manifest refresh, add shapes from current benchmarks, collect a new trace or run
the full model. Updating this workload requires a separate user request.

The trace stack and the implementation used for IR extraction are separate.
The reference measurements in the workload belong to their recorded revisions;
they are not new performance or accuracy results for a refreshed implementation.

## Source mapping

1. Read the `atom` entry in `MI450/agent/forks.txt`. Use the supplied checkout or
   clone it to `/root/KernelExtract/ATOM`. On refresh, update a clean checkout to
   that branch unless the user supplied a specific revision. Record the selected
   commit; do not reset a dirty checkout or change compiler installations.
2. For each workload case, inspect its ATOM wrapper, JIT definition, launch
   policy and native UTs. Start with `kernel_hint` and `accuracy_test_hints`;
   search the current repository if they have moved. Confirm the launch path for
   the fixed shape; finding a matching function name is not enough.
3. Check `resources/run_minimax_m3_compute.py` against those interfaces. Keep
   the fixed shapes and native launch policy. Update only host adapters when
   needed; do not copy kernel bodies or accuracy tests into the corpus.
4. Reuse the native ATOM tests. Their shapes need not match the three corpus
   cases, so report native accuracy tests and trace-shape IR extraction separately.

## Newer ATOM revisions

Regeneration updates source locations, hashes and the recorded commit. It does
not make the host adapters independent of ATOM's interfaces:

- Internal kernel changes with the same launch and tensor contracts can use the
  existing adapter. Validate the selected revision before reporting a new pass.
- Source moves or symbol/test renames can be resolved by the builder and its
  `--resolve`/`--test` options. The runner still contains ATOM-specific imports
  and helper calls; updating a manifest entry alone may not update its launch.
- Helper signatures, layouts or dispatch changes require an adapter update.
  Preserve the fixed logical shapes, dtypes and operation semantics, and use
  the selected revision's native launch policy.
- If the operation was removed, fused into a different contract, or otherwise
  cannot reproduce a fixed case, report it as unsupported. Do not silently pick
  a similar kernel, drop the case or change the workload. A workload change
  requires a separate decision.

For an adapter update:

1. Inspect the wrapper, target JIT definition and native tests at the selected
   commit. Check argument order, output allocation, layout/stride requirements,
   launch configuration and actual dispatch for each fixed shape.
2. Update the necessary imports and calls in `prefill_score`, `packed_topk` or
   `build_case` in `resources/run_minimax_m3_compute.py`. Keep setup outside target
   capture. Do not copy kernel bodies or create replacement accuracy oracles.
3. Regenerate the manifest, using explicit symbol/test overrides where needed.
   Record the selected commit and source/test hashes. Do not disable the runner's
   hash checks to accept a different checkout or overwrite reference results.
4. On gfx1250, run the selected revision's native UTs, then all three trace-shape extraction
   commands. Confirm one target launch and the expected compiled target/IR for
   each case. Report the two validation scopes separately. If native tests lack
   coverage for a changed contract, address that upstream before claiming accuracy.

When native UTs cannot run, record native validation as skipped. Cross-compilation
and the resolver's source-move/rename tests do not establish runtime compatibility
with an untested ATOM revision.

## Generate

```bash
python3 MI450/agent/resources/build_minimax_m3_manifest.py \
  --atom-root /root/KernelExtract/ATOM \
  --output MI450/agent/atom_model_manifest.json
```

The builder reads the workload and source checkout, not the previous manifest.
It resolves JIT definitions, checks tracked source files, records source/test
hashes and commits, and constructs the extraction and native UT commands.
Generation uses no GPU and does not import ATOM, PyTorch or Triton.

If a symbol was renamed or a test moved, inspect the replacement first, update
the host adapter if required, then pass `--resolve CASE=PATH:SYMBOL` or
`--test CASE=PATH`. Paths are relative to the ATOM checkout; repeat `--test` for
multiple test files. Do not edit the workload to repair an implementation mapping.
An unresolved or ambiguous case is an error: report it and leave the previous
manifest intact. Do not drop a fixed case or substitute an unrelated kernel.

## Verify and hand off

- Generate once with the old manifest absent. Confirm the same three case IDs,
  shapes, dtypes and workload attribution are restored and the workload hash is
  unchanged. The checked-in manifest is a generated example, not a fallback.
- Confirm each command points to this generated manifest and the selected source
  revision. If an adapter changed, verify its dispatch before claiming success.
- When a gfx1250 GPU is available, run the recorded native UT command from the
  ATOM checkout and each extraction command from the corpus root. Record actual
  outcomes separately. If AITER detects an unsupported `gfx1250-strict` alias,
  set `GPU_ARCHS=gfx1250` for the native UT command after verifying the host.
  Never carry reference validation forward as a new pass.
- On another HIP GPU, append `--target-arch gfx1250` to each extraction command
  in a fresh process. The runner sets `TRITON_OVERRIDE_ARCH` and `GPU_ARCHS`
  before imports, allocates input tensors and compiles without launching.
  Record `cross_compiled` and `host_architecture` for each verified gfx1250 IR.
  Expect zero target launches and `gpu_completion_confirmed=false`. Mark native
  gfx1250 UTs as skipped.
- Without any visible HIP GPU, still generate and inspect the manifest. Record all
  three IR entries as `skipped` with the hardware requirement in the corpus
  mapping and mark native UTs as skipped. Keep the fixed workload unchanged.
- Return the workload hash, selected ATOM commit, source mapping, generated path
  and validation performed to the main corpus agent. Phase 4A collects the named
  target IR files into `MI450/kernels/atom/`.
