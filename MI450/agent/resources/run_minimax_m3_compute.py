#!/usr/bin/env python3
"""Export LLVM IR for the MiniMax-M3 kernels in the manifest."""

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "atom_model_manifest.json"
TARGET_ARCH = "gfx1250"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefill_score(
    idx_q,
    index_cache,
    block_table,
    seq_lens,
    query,
    cu_seqlens_q,
    prefix_lens,
    score,
):
    import triton

    op = importlib.import_module("atom.model_ops.minimax_m3.index_topk")
    if index_cache.shape[1] != op.SPARSE_BLOCK_SIZE:
        raise ValueError("Manifest kv_block_size does not match ATOM SPARSE_BLOCK_SIZE")
    heads, _, blocks = score.shape
    batch = cu_seqlens_q.numel() - 1
    tiles = triton.cdiv(query, op.SCORE_BLOCK_SIZE_Q)
    chunk = op._score_chunk_blocks(blocks, tiles, batch, heads, idx_q.device)
    warps, stages = op._prefill_score_launch_config(index_cache.dtype)
    op._index_block_score_kernel[(tiles, batch * heads, triton.cdiv(blocks, chunk))](
        idx_q,
        index_cache,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        heads,
        idx_q.shape[-1],
        idx_q.shape[-1] ** -0.5,
        chunk,
        *idx_q.stride(),
        *index_cache.stride(),
        *score.stride(),
        block_table.stride(0),
        BLOCK_SIZE_Q=op.SCORE_BLOCK_SIZE_Q,
        BLOCK_SIZE_K=op.SPARSE_BLOCK_SIZE,
        num_warps=warps,
        num_stages=stages,
    )
    return score


def packed_topk(
    score, topk_idx, cu_seqlens_q, prefix_lens, block_table, emit_args, query
):
    op = importlib.import_module("atom.model_ops.minimax_m3.index_topk")
    op._launch_select(
        score,
        topk_idx,
        cu_seqlens_q,
        prefix_lens,
        cu_seqlens_q.numel() - 1,
        topk_idx.shape[-1],
        0,
        0,
        block_table,
        emit_args,
        score.shape[0],
        rows_per_req=query,
        decode_max_q=0,
        block_size_k=op._prefill_topk_block_size_k(score.shape[-1]),
        num_warps=op.PREFILL_TOPK_NUM_WARPS,
        emit=True,
        block_page_stride=op.PAGES_PER_SPARSE_BLOCK,
        n_valid_column_per_row=None,
    )
    return topk_idx, emit_args[0], emit_args[1]


def find_case(entries, case_id):
    for entry in entries:
        if entry["case_id"] == case_id:
            return entry
    raise ValueError(
        f"Case {case_id!r} missing from manifest. Regenerate the ATOM manifest."
    )


def build_case(entry, entries, cross):
    import torch

    shape = entry["shapes"]
    if not cross:
        torch.manual_seed(0)
    if entry["case_id"].endswith("local_topk"):
        size = (shape["heads"], shape["token_rows"], shape["local_blocks"])
        if cross:
            scores = torch.empty(size, device="cuda", dtype=torch.float32)
            lengths = torch.empty(shape["batch"], dtype=torch.int32, device="cuda")
        else:
            row = torch.arange(
                shape["local_blocks"], device="cuda", dtype=torch.float32
            )
            scores = (row * shape["cp_world"])[None, None].expand(size).contiguous()
            lengths = torch.full(
                (shape["batch"],), shape["context"], dtype=torch.int32, device="cuda"
            )
        op = importlib.import_module(
            "atom.model_ops.minimax_m3.indexer_candidate_exchange"
        )
        return lambda: op.local_candidate_keys(
            scores,
            lengths,
            shape["topk"],
            shape["cp_rank"],
            shape["cp_world"],
            shape["query_per_request"],
            shape["global_blocks"],
            init_blocks=shape["init_blocks"],
            local_blocks=shape["local_keep_blocks"],
        )

    query, heads, blocks = shape["query"], shape["heads"], shape["kv_blocks"]
    score = torch.empty((heads, query, blocks), dtype=torch.float32, device="cuda")
    ints = {"device": "cuda", "dtype": torch.int32}
    if cross:
        block_table = torch.empty((1, blocks), **ints)
        cu_seqlens_q = torch.empty(2, **ints)
        prefix_lens = torch.empty(1, **ints)
    else:
        block_table = torch.randperm(blocks, device="cuda").to(torch.int32)[None]
        cu_seqlens_q = torch.tensor([0, query], **ints)
        prefix_lens = torch.tensor([shape["prefix"]], **ints)

    # The packed selector needs real scores only for a native launch.
    is_score = entry["case_id"] == "minimax_m3.prefill_score"
    if is_score or not cross:
        layout = find_case(entries, "minimax_m3.prefill_score")["shapes"]
        dim = layout["head_dim"]
        cache_shape = (blocks, layout["kv_block_size"], dim)
        if cross:
            idx_q = torch.empty(
                (query, heads, dim), dtype=torch.bfloat16, device="cuda"
            )
            cache = torch.empty(cache_shape, dtype=torch.float8_e4m3fn, device="cuda")
            seq_lens = torch.empty(1, **ints)
        else:
            idx_q = (
                torch.randn(query, heads, dim, dtype=torch.bfloat16, device="cuda")
                * 0.1
            )
            cache = torch.randn(cache_shape, dtype=torch.bfloat16, device="cuda").to(
                torch.float8_e4m3fn
            )
            seq_lens = torch.full((1,), shape["context"], **ints)

        def compute_score():
            return prefill_score(
                idx_q,
                cache,
                block_table,
                seq_lens,
                query,
                cu_seqlens_q,
                prefix_lens,
                score,
            )

        if is_score:
            return compute_score
        compute_score()
    op = importlib.import_module("atom.model_ops.minimax_m3.index_topk")
    _, emit = op._alloc_emit(
        query, heads, shape["topk"], block_table, True, score.device
    )
    indices = torch.empty(
        (heads, query, shape["topk"]), dtype=torch.int32, device="cuda"
    )
    return lambda: packed_topk(
        score,
        indices,
        cu_seqlens_q,
        prefix_lens,
        block_table,
        emit,
        query,
    )


def run(args, result):
    manifest = json.loads(args.manifest.read_text())
    entries = manifest["models"]["minimax-m3"]["kernels"]
    entry = find_case(entries, args.case)
    cross = args.target_arch is not None
    if cross:
        # Triton reads its override at import time. ATOM uses AITER for dispatch.
        os.environ["TRITON_OVERRIDE_ARCH"] = args.target_arch
    elif os.environ.get("TRITON_OVERRIDE_ARCH") not in (None, "", TARGET_ARCH):
        raise ValueError(
            "Conflicting TRITON_OVERRIDE_ARCH for native gfx1250 execution"
        )
    import torch
    import triton

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A visible HIP GPU is required even for cross-compilation")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    host = properties.gcnArchName
    result["host_architecture"] = host
    if not cross and host.split(":")[0] != TARGET_ARCH:
        raise RuntimeError(
            "Native execution requires gfx1250. Use --target-arch gfx1250 to compile only."
        )

    # Select the MI450 dispatch policy before importing ATOM. Some AITER
    # versions do not recognize the gfx1250-strict alias from rocminfo.
    os.environ["GPU_ARCHS"] = TARGET_ARCH
    interface = []
    for source in manifest["metadata"]["native_sources"]:
        module = importlib.import_module(source["module"])
        path = Path(inspect.getfile(module))
        digest = sha256(path)
        if digest != source["sha256"]:
            raise RuntimeError(f"Pinned ATOM source mismatch: {path}")
        interface.append({"module_file": str(path), "source_sha256": digest})
    invoke = build_case(entry, entries, cross)
    implementation = entry.get("gluon") or entry["triton"]
    module_name = implementation["source"].removesuffix(".py").replace("/", ".")
    kernel = getattr(
        importlib.import_module(module_name), implementation["entry_point"]
    )
    native_run = kernel.run
    captured = []

    def capture(*positional, **keywords):
        if cross:
            # JITFunction.warmup calls self.run again. Use the saved method
            # directly and replace the warmup=False supplied by kernel[grid].
            keywords["warmup"] = True
        compiled = native_run(*positional, **keywords)
        captured.append(compiled)
        return compiled

    kernel.run = capture
    try:
        _output = invoke()
    finally:
        kernel.run = native_run
    if len(captured) != 1:
        raise RuntimeError(f"Expected one target kernel, captured {len(captured)}")
    if not cross:
        torch.cuda.synchronize()
        result["gpu_completion_confirmed"] = True
    compiled = captured[0]
    llir = compiled.asm["llir"]
    target = compiled.metadata.target
    # The HIP driver may report the host wave size in target even with an override.
    warp_size = getattr(compiled.metadata, "warp_size", target.warp_size)
    if target.backend != "hip" or target.arch != TARGET_ARCH or warp_size != 32:
        raise RuntimeError(f"Unexpected compiled target: {target}")
    if not llir.strip():
        raise RuntimeError("Target kernel produced empty LLVM IR")
    destination = args.output_dir / (args.case.replace(".", "_") + ".llir")
    destination.write_text(llir)
    result.update(
        status="cross_compiled" if cross else "success",
        cross_compiled=cross,
        filename=destination.name,
        llir_sha256=sha256(destination),
        target_kernel_launches=0 if cross else len(captured),
        compiled_target={
            "backend": target.backend,
            "architecture": target.arch,
            "warp_size": warp_size,
            "num_warps": compiled.metadata.num_warps,
        },
        native_interface=interface,
        versions={
            "torch": torch.__version__,
            "triton": triton.__version__,
            "hip": torch.version.hip,
            "architecture": properties.gcnArchName,
        },
        scope="Target-only IR extraction; accuracy is covered by the native ATOM UT command in the manifest",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--case",
        required=True,
        choices=[
            "minimax_m3.prefill_score",
            "minimax_m3.local_topk",
            "minimax_m3.packed_topk",
        ],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--target-arch",
        choices=[TARGET_ARCH],
        help="Compile for MI450 without launching. Any visible HIP GPU can supply tensors.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "case_id": args.case,
        "status": "error",
        "cross_compiled": False,
        "gpu_completion_confirmed": False,
    }
    try:
        run(args, result)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        path = args.output_dir / (args.case.replace(".", "_") + ".json")
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
