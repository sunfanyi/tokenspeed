"""Run grouped sparse attention directly on TokenSpeed's physical cache slots."""

import logging
import os
from functools import cache, lru_cache, wraps
from pathlib import Path

import torch


class TileLangCompileError(RuntimeError):
    """A TileLang QSA specialization failed to build before its launch."""


@cache
def _configure_host_headers():
    # TVM-FFI compiles both the disk cache and the per-device launcher with the
    # host compiler. The launcher links on first use, after the JIT factory returns.
    include = Path(torch.__file__).resolve().parent / "include"
    if not (include / ".ppu_compat/compatible_wrapper.h").is_file():
        return
    paths = os.environ.get("CPLUS_INCLUDE_PATH", "")
    if str(include) not in paths.split(os.pathsep):
        os.environ["CPLUS_INCLUDE_PATH"] = os.pathsep.join(
            filter(None, (paths, str(include)))
        )


@lru_cache(maxsize=256)
def _cached_build(factory, args, device):
    from tilelang.jit.exceptions import EagerJITBuildError, JITNoBuilderError

    _configure_host_headers()
    try:
        return factory(*args), None
    except torch.cuda.OutOfMemoryError:
        raise
    except (
        AssertionError,
        ValueError,
        RuntimeError,
        FileNotFoundError,
        EagerJITBuildError,
        JITNoBuilderError,
    ) as exc:
        error = (
            f"Failed to compile PPU TileLang QSA {factory.__name__} on {device}: {exc}"
        )
        logging.getLogger(__name__).warning(error)
        return None, error


def cached_build(factory):
    """Cache a tensor-free factory (including failures) per specialization and device."""

    @wraps(factory)
    def build(*args, device):
        kernel, error = _cached_build(factory, args, device)
        if error is not None:
            raise TileLangCompileError(error)
        return kernel

    return build


@cached_build
def _build_attention(
    heads, kv_heads, dim, width, scale, dtype, cfg, wide, q_dtype, packed=False
):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.attention_kernel import (
        sparse_qsa_attention,
    )

    return sparse_qsa_attention(
        heads,
        kv_heads,
        dim,
        width,
        scale,
        dtype,
        block_q=cfg.block_q,
        stages=cfg.stages,
        block_n=cfg.block_n,
        threads=cfg.threads,
        num_splits=cfg.num_splits,
        int64_kv_addr=wide,
        q_dtype=q_dtype,
        packed=packed,
    )


def attention(
    q,
    k,
    v,
    slots,
    *,
    scale,
    queries_per_req,
    batches,
    zeroed_state,
    prefill_metadata=None,
    packed_counts=None,
):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.attention_kernel import (
        split_buffers,
    )
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
        get_optimal_configs,
    )
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_slots,
    )

    rows, width = slots.shape
    heads, dim = q.shape[1:]
    pool, kv_heads = k.shape[:2]
    if not rows or not width:
        return q.new_zeros(q.shape, dtype=torch.bfloat16)
    config = get_optimal_configs(
        heads,
        kv_heads,
        rows,
        k.dtype,
        queries_per_req=queries_per_req,
        slot_width=width,
        packed=packed_counts is not None,
    )
    kernel = _build_attention(
        heads,
        kv_heads,
        dim,
        width,
        scale,
        k.dtype,
        config,
        pool * kv_heads * dim > 2**31 - 1,
        q.dtype,
        packed_counts is not None,
        device=q.device,
    )
    q = q.contiguous()
    if q.data_ptr() % 16:
        # A contiguous slice can start inside a 16-byte vector load.
        q = q.clone()
    if slots.dtype == torch.int64:
        slots = torch.where((slots > 0) & (slots < pool), slots, -1).int()
    if packed_counts is not None:
        # Each tree node already has its own compact prefix and ancestor path.
        slots, masks, counts = slots.contiguous(), None, packed_counts
    else:
        slots, masks, counts = prepare_slots(
            slots.contiguous(), pool, config.block_q, batches, prefill_metadata
        )
    partials = split_buffers(
        rows,
        heads,
        kv_heads,
        dim,
        config.block_q,
        config.num_splits,
        q.device,
        zeroed_state=zeroed_state,
    )
    out = q.new_empty(q.shape, dtype=torch.bfloat16)
    kernel(q, k, v, slots, masks, counts, *partials, out)
    return out
