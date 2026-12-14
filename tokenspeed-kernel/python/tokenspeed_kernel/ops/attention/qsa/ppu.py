# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""PPU FlashAttention adapter for direct-slot QSA."""

from __future__ import annotations

import logging
import subprocess
from functools import cache
from math import gcd, sqrt
from pathlib import Path

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops._ppu_native import load_hgcc
from tokenspeed_kernel.ops.attention.qsa.metadata import PackedQSASlots
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.sail_attention import available, qsa_attention


@triton.jit(
    do_not_specialize=["width", "stride_row", "stride_column", "cache_slots"],
    do_not_specialize_on_alignment=[
        "width",
        "stride_row",
        "stride_column",
        "cache_slots",
    ],
)
def _prepare_qsa_metadata_kernel(
    selected,
    slots,
    counts,
    cu_seqlens_q,
    q_descale,
    k_descale,
    v_descale,
    width,
    stride_row,
    stride_column,
    cache_slots,
    k_scale,
    v_scale,
    KV_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    indices = tl.load(
        selected + row * stride_row + columns.to(tl.int64) * stride_column,
        columns < width,
        other=-1,
    )
    valid = (columns < width) & (indices > 0) & (indices < cache_slots)
    destination = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(slots + row * width + destination, indices.to(tl.int32), valid)
    tl.store(counts + row, tl.sum(valid.to(tl.int32)))
    tl.store(cu_seqlens_q + row, row)
    if row == 0:
        rows = tl.num_programs(0).to(tl.int64)
        tl.store(cu_seqlens_q + rows, rows)
    if q_descale is not None:
        heads = tl.arange(0, triton.next_power_of_2(KV_HEADS))
        offsets = row * KV_HEADS + heads
        tl.store(q_descale + offsets, 1.0, heads < KV_HEADS)
        tl.store(k_descale + offsets, k_scale, heads < KV_HEADS)
        tl.store(v_descale + offsets, v_scale, heads < KV_HEADS)


_COMMON_TRAITS = {
    "head_dim": frozenset({256}),
    "value_head_dim": frozenset({256}),
    "equal_head_dims": frozenset({True}),
    "q_heads_per_kv": frozenset(range(1, 33)),
    "scalar_scales": frozenset({True}),
    "kv_aligned_16": frozenset({True}),
}
_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


def _sparse_decode_splits(q: torch.Tensor, k_cache: torch.Tensor, width: int) -> int:
    """Give small BF16 sparse gathers more independent key partitions.

    The SDK's contiguous-cache occupancy heuristic leaves long sparse rows
    serial at small head counts. Cap each partition near 128 slots while
    retaining SDK selection for larger batches and other data types.
    """
    kv_heads = k_cache.shape[1]
    multiprocessors = torch.cuda.get_device_properties(q.device).multi_processor_count
    if (
        k_cache.dtype == torch.bfloat16
        and q.dtype == torch.bfloat16
        and q.shape[1] // kv_heads <= 4
        and 4 <= q.shape[0]
        and q.shape[0] * kv_heads <= multiprocessors
        and width >= 1024
    ):
        # More than roughly sixteen partition CTAs per SM increases the
        # merge/workspace cost. Keep one-row drafting on the SDK heuristic.
        partition_budget = 16 * multiprocessors // (q.shape[0] * kv_heads)
        partition_cap = 1 << (partition_budget.bit_length() - 1)
        return min(64, partition_cap, triton.next_power_of_2((width + 127) // 128))
    return 0


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_fp8",
    solution="ppu",
    capability=_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(query_dtype),
                k_cache=dense_tensor_format(torch.float8_e4m3fn),
                v_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
            for query_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        }
    ),
    traits=_COMMON_TRAITS,
    availability=available,
    features={"cuda_graph", "q_scale"},
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_bf16",
    solution="ppu",
    capability=_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(torch.bfloat16),
                v_cache=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    traits={**_COMMON_TRAITS, "unscaled_kv": frozenset({True})},
    availability=available,
    features={"cuda_graph", "packed_qsa_slots"},
    priority=Priority.PERFORMANT,
)
def ppu_flash_attention_qsa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    metadata_capacity_rows: int | None,
    k_scale: float | None,
    v_scale: float | None,
    q_scale: float | None = None,
    packed_slots: PackedQSASlots | None = None,
) -> torch.Tensor:
    """Run SDK QSA on independent query rows, including compact MTP rows.

    Non-positive selected slots are padding. FP8 K/V use scalar descales and
    also round Q to E4M3FN with unit scale before native attention.
    """
    del max_seqlen_q, metadata_capacity_rows
    if q_scale is not None:
        scale *= q_scale
    if selected_slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("PPU QSA slots must be int32 or int64")
    rows, width = selected_slots.shape
    if rows == 0 or width == 0:
        dtype = torch.bfloat16 if q.dtype is torch.float8_e4m3fn else q.dtype
        return torch.zeros_like(q, dtype=dtype)
    num_splits = _sparse_decode_splits(q, k_cache, width)
    if packed_slots is not None:
        return qsa_attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            packed_slots.counts,
            scale=scale,
            cu_seqlens_q=packed_slots.cu_seqlens_q,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            num_splits=num_splits,
        )
    slots = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    counts = torch.empty(rows, device=q.device, dtype=torch.int32)
    cu_seqlens_q = torch.empty(rows + 1, device=q.device, dtype=torch.int32)
    kv_heads = k_cache.shape[1]
    if k_cache.dtype == torch.float8_e4m3fn:
        q_descale = torch.empty((rows, kv_heads), device=q.device, dtype=torch.float32)
        k_descale = torch.empty_like(q_descale)
        v_descale = torch.empty_like(q_descale)
    else:
        q_descale = k_descale = v_descale = None
    block = triton.next_power_of_2(width)
    if 4096 <= block <= 16384:
        # A long prefix scan needs more cooperating threads. With multiple
        # row waves, eight warps preserve occupancy better than sixteen.
        multiprocessors = torch.cuda.get_device_properties(
            q.device
        ).multi_processor_count
        warps = 16 if rows <= multiprocessors else 8
        variants = (8, 16) if is_warming_up() else (warps,)
    else:
        variants = (4,)
    for warps in variants:
        _prepare_qsa_metadata_kernel[(rows,)](
            selected_slots,
            slots,
            counts,
            cu_seqlens_q,
            q_descale,
            k_descale,
            v_descale,
            width,
            selected_slots.stride(0),
            selected_slots.stride(1),
            k_cache.shape[0],
            1.0 if k_scale is None else k_scale,
            1.0 if v_scale is None else v_scale,
            KV_HEADS=kv_heads,
            BLOCK=block,
            num_warps=warps,
        )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
        cu_seqlens_q=cu_seqlens_q,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits=num_splits,
    )


def _tilelang_available():
    from ._ppu_tilelang.common import is_available

    return is_available()


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_tilelang_sparse_qsa",
    solution="ppu",
    capability=_CAPABILITY,
    signatures=frozenset(
        format_signature(
            q=dense_tensor_format(q),
            k_cache=dense_tensor_format(k),
            v_cache=dense_tensor_format(k),
        )
        for q, k in (
            (torch.bfloat16, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.bfloat16, torch.bfloat16),
        )
    ),
    traits={
        **_COMMON_TRAITS,
        "ppu_tilelang_layout": frozenset({True}),
        "prefer_ppu_tilelang": frozenset({True}),
    },
    availability=_tilelang_available,
    features={
        "cuda_graph",
        "qsa_sparse_metadata",
        "q_scale",
        "packed_qsa_slots",
    },
    priority=Priority.PERFORMANT + 1,
)
def ppu_tilelang_sparse_qsa(
    q,
    k_cache,
    v_cache,
    selected_slots,
    *,
    scale,
    max_seqlen_q,
    metadata_capacity_rows,
    k_scale,
    v_scale,
    q_scale=None,
    sparse_metadata=None,
    packed_slots: PackedQSASlots | None = None,
    allow_compile_fallback=False,
):
    """Attend to compact tree paths or unions of physical slots."""
    from ._ppu_tilelang.op import TileLangCompileError, attention

    if q_scale is not None:
        scale *= q_scale
    batches = (
        len(sparse_metadata.query_start_loc) - 1
        if sparse_metadata is not None
        else q.shape[0] // (max_seqlen_q or 1)
    )
    try:
        return attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            queries_per_req=max_seqlen_q,
            batches=batches,
            prefill_metadata=sparse_metadata,
            packed_counts=packed_slots.counts if packed_slots is not None else None,
        )
    except TileLangCompileError:
        if not allow_compile_fallback:
            raise
        return ppu_flash_attention_qsa(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=metadata_capacity_rows,
            k_scale=k_scale,
            v_scale=v_scale,
        )


@cache
def _load_fused_qsa_topk():
    source = Path(__file__).with_name("_ppu") / "fused_qsa_topk.cu"
    return load_hgcc(source, "tokenspeed_qsa_topk_")


@register_kernel(
    "attention",
    "qsa_block_topk_select",
    name="ppu_qsa_block_topk_select",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=frozenset({format_signature(logits=dense_tensor_format(torch.float32))}),
    traits={"topk": frozenset({512})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"logits"}),
)
def ppu_qsa_block_topk_select(
    logits: torch.Tensor, topk: int, *, lengths: torch.Tensor, enable_pdl: bool
) -> torch.Tensor:
    """Return logical block IDs using the PPU current stream for dependencies."""
    if logits.ndim != 2 or logits.dtype != torch.float32 or topk != 512:
        raise ValueError("PPU QSA top-512 requires a 2D FP32 score matrix")
    output = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
    _select_blocks_into(logits, lengths, output)
    return output


def _select_blocks_into(
    logits: torch.Tensor, lengths: torch.Tensor, output: torch.Tensor
) -> None:
    rows, cols = logits.shape
    if lengths.shape != (rows,) or lengths.device != logits.device:
        raise ValueError(
            "QSA lengths must have one element per row on the score device"
        )
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA lengths must be int32 or int64")
    if cols > torch.iinfo(torch.int32).max:
        raise ValueError("QSA block IDs must fit in int32")
    if rows == 0 or cols == 0:
        output.fill_(-1)
        return
    with torch.cuda.device(logits.device):
        _load_fused_qsa_topk().fused_qsa_topk(logits, lengths, output)


# Each 256-key span contributes 16 samples. The fused scoring pass keeps
# complete FP32 candidates and logical IDs. The exact repair reuses those slots.
_CANDIDATES = 4096


_prefill_modules = {}


def _build_prefill_topk(dtype):
    directory = Path(__file__).with_name("_ppu")
    headers = tuple(sorted(directory.glob("qsa_*.cuh")))
    try:
        return load_hgcc(
            directory / "fused_qsa_prefill.cu",
            "tokenspeed_qsa_",
            headers,
            defines=("QSA_INDEX_FP8",) if dtype is torch.float8_e4m3fn else (),
        )
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        logging.getLogger(__name__).warning(
            "PPU QSA prefill build/load failed: %s", exc
        )
        return exc.with_traceback(None)


def _load_prefill_topk(device, dtype, *, required: bool = True):
    if dtype not in _prefill_modules:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                if required:
                    raise RuntimeError("Warm up PPU QSA prefill before graph capture")
                return None
        _prefill_modules[dtype] = _build_prefill_topk(dtype)
    module = _prefill_modules[dtype]
    if isinstance(module, Exception):
        if required:
            raise RuntimeError("Could not load PPU QSA prefill") from module
        return None
    return module


def _supports_score_layout(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
) -> bool:
    cols = table.shape[1] * page_size
    platform = current_platform()
    return (
        platform.is_ppu
        and platform.arch_version >= ArchVersion(1, 5)
        and query.shape[1:] == (4, 128)
        and keys.shape[1:] == (1, 128)
        and query.dtype == keys.dtype
        and query.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and table.dtype == owners.dtype == lengths.dtype == torch.int32
        and all(t.device == query.device for t in (keys, table, owners, lengths))
        and query.stride(-1) == keys.stride(-1) == 1
        and query.stride(0) * query.element_size() % 4
        == query.stride(1) * query.element_size() % 4
        == 0
        and keys.stride(0) * keys.element_size() % 16 == 0
        and query.data_ptr() % 4 == 0
        and keys.data_ptr() % 16 == 0
        and page_size > 0
        and page_size % 32 == 0  # Each bulk copy reads up to 32 keys from one page.
        and table.stride(1) == 1
        and table.shape[0] > 0
        and cols <= (1 << 31) - 1 - 512
    )


def can_use_ppu_prefill_topk(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    max_partial_bytes: int,
) -> bool:
    return (
        block_topk == 512
        and _supports_score_layout(
            query, keys, table, owners, lengths, page_size=page_size
        )
        and max_partial_bytes
        >= _prefill_row_bytes(table.shape[1] * page_size, 2 * block_topk)
    )


def can_use_ppu_grouped_scores(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int | None,
) -> bool:
    # With one or two queries, half-empty MMA tiles lose to the portable
    # scorer when requests do not share key pages.
    return (
        queries_per_request is not None
        and queries_per_request >= 3
        and query.shape[0] > 0
        and table.shape[1] > 0
        and _supports_score_layout(
            query, keys, table, owners, lengths, page_size=page_size
        )
        and _load_prefill_topk(query.device, query.dtype, required=False) is not None
    )


@register_kernel(
    "attention",
    "qsa_block_scores",
    name="ppu_qsa_block_scores",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=frozenset(
        {
            format_signature(
                query=dense_tensor_format(torch.float8_e4m3fn),
                key_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
        }
    ),
    traits={"ppu_grouped_scores": frozenset({True})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"logits"}),
)
def ppu_qsa_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int,
    enable_pdl: bool,
) -> torch.Tensor:
    """Score grouped FP8 queries on the current stream, retaining FP32 logits."""
    platform = current_platform()
    scores = query.new_empty(
        (query.shape[0], page_table.shape[1] * page_size), dtype=torch.float32
    )
    if is_warming_up():
        # Later single-row and ragged batches still use the Triton scorer.
        from tokenspeed_kernel.ops.attention.qsa.triton import score_qsa_blocks_into

        score_qsa_blocks_into(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            scores,
            page_size=page_size,
            queries_per_request=queries_per_request,
            enable_pdl=enable_pdl,
        )
    with torch.cuda.device(query.device):
        _load_prefill_topk(query.device, query.dtype).block_scores(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size,
            queries_per_request,
            platform.sm_count * platform.max_threads_per_sm,
            scores,
        )
    return scores


def prefer_ppu_prefill_topk(
    query: torch.Tensor,
    cols: int,
    queries_per_request: int | None,
    num_requests: int,
    *,
    max_partial_bytes: int,
    fits_logits: bool,
) -> bool:
    from tokenspeed_kernel.ops.attention.qsa.triton import ppu_score_query_groups

    rows = query.shape[0]
    if fits_logits and query.dtype == torch.float8_e4m3fn:
        # Native FP8 logits use a separate cost model based on request alignment.
        logits_group = gcd(queries_per_request or 1, 32)
    else:
        tile_rows = rows if fits_logits else min(rows, max_partial_bytes // (cols * 4))
        if tile_rows < 1:
            return True
        logits_group, _ = ppu_score_query_groups(
            query, tile_rows, cols, queries_per_request
        )
    if queries_per_request is None:
        # Tile boundaries and ownership changes each start a ragged group.
        queries_per_tile = max(1.0, rows / ((rows + 31) // 32 + num_requests - 1))
    else:
        queries_per_tile = queries_per_request / ((queries_per_request + 31) // 32)
    # Account for MMA utilization, K reuse, and per-row candidate selection.
    effective_scores = rows * cols * (queries_per_tile / 32)
    score_fraction = cols / (cols + _CANDIDATES)
    effective_scores *= score_fraction * sqrt(queries_per_tile / logits_group)
    return effective_scores > (4 << 20)


def auto_ppu_prefill_topk(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    fits_logits: bool,
) -> bool:
    cols = table.shape[1] * page_size
    preferred = prefer_ppu_prefill_topk(
        query,
        cols,
        queries_per_request,
        table.shape[0],
        max_partial_bytes=max_partial_bytes,
        fits_logits=fits_logits,
    )
    if not (preferred or is_warming_up()) or not can_use_ppu_prefill_topk(
        query,
        keys,
        table,
        owners,
        lengths,
        page_size=page_size,
        block_topk=block_topk,
        max_partial_bytes=max_partial_bytes,
    ):
        return False
    # A short, eligible warmup prepares all tiles while still returning its usual path.
    available = (
        _load_prefill_topk(query.device, query.dtype, required=False) is not None
    )
    return preferred and available


def _prefill_sample_count(cols: int) -> int:
    return ((cols + 255) // 256) * 16


def _prefill_row_bytes(cols: int, capacity: int = _CANDIDATES) -> int:
    return _prefill_sample_count(cols) * 4 + capacity * 8 + 8


def _fused_prefill_into(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    page_size: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
) -> None:
    rows = query.shape[0]
    # A single page-table row guarantees one owner. Each query keeps its frontier.
    if queries_per_request is None and table.shape[0] == 1:
        queries_per_request = rows
    cols = table.shape[1] * page_size
    # Use spare workspace to absorb heavier score tails without an extra row tile.
    capacity = (
        6144
        if rows * _prefill_row_bytes(cols, 6144) <= max_partial_bytes
        else min(_CANDIDATES, (max_partial_bytes - _prefill_row_bytes(cols, 0)) // 8)
    )
    tile_rows = min(rows, max_partial_bytes // _prefill_row_bytes(cols, capacity))
    # Each native CTA must stay inside one request. If the budget cuts a
    # request, process aligned subruns and never cross its last row.
    if queries_per_request is not None and tile_rows >= queries_per_request:
        tile_rows -= tile_rows % queries_per_request
    samples = query.new_empty(
        (tile_rows, _prefill_sample_count(cols)), dtype=torch.float32
    )
    thresholds = query.new_empty((tile_rows,), dtype=torch.float32)
    counts = query.new_empty((tile_rows,), dtype=torch.int32)
    values = query.new_empty((tile_rows, capacity), dtype=torch.float32)
    ids = query.new_empty((tile_rows, capacity), dtype=torch.int32)
    with torch.cuda.device(query.device):
        op = _load_prefill_topk(query.device, query.dtype).fused_prefill_topk
        start = 0
        while start < rows:
            count = min(rows - start, tile_rows)
            if queries_per_request is not None and tile_rows < queries_per_request:
                count = min(count, queries_per_request - start % queries_per_request)
            end = start + count
            op(
                query[start:end],
                keys,
                table,
                owners[start:end],
                lengths[start:end],
                page_size,
                (
                    min(count, queries_per_request)
                    if queries_per_request is not None
                    else 0
                ),
                samples[:count],
                thresholds[:count],
                counts[:count],
                values[:count],
                ids[:count],
                output[start:end],
            )
            start = end


@register_kernel(
    "attention",
    "qsa_block_topk_stream",
    name="ppu_qsa_block_topk_stream",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=frozenset(
        {
            format_signature(
                query=dense_tensor_format(dtype), key_cache=dense_tensor_format(dtype)
            )
            for dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        }
    ),
    traits={"block_topk": frozenset({512}), "ppu_stream_fits": frozenset({True})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"stream"}),
)
def ppu_qsa_block_topk_stream(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    enable_pdl: bool,
    use_native_prefill: bool = True,
) -> torch.Tensor:
    """Select logical blocks in row tiles. See ``qsa_block_topk_stream`` for arguments and returns."""
    from tokenspeed_kernel.ops.attention.qsa.triton import (
        ppu_score_query_groups,
        score_qsa_blocks_into,
    )

    rows = query.shape[0]
    cols = page_table.shape[1] * page_size
    selected = query.new_empty((rows, block_topk), dtype=torch.int32)
    if rows == 0 or cols == 0:
        return selected.fill_(-1)
    if use_native_prefill and can_use_ppu_prefill_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        max_partial_bytes=max_partial_bytes,
    ):
        _fused_prefill_into(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            selected,
            page_size,
            queries_per_request,
            max_partial_bytes,
        )
        return selected
    tile_rows = min(rows, max_partial_bytes // (cols * 4))
    if tile_rows < 1:
        raise ValueError("PPU QSA selection requires scratch for one FP32 score row")
    # Keep every score group within one request even when scratch splits a run.
    run, _ = ppu_score_query_groups(query, tile_rows, cols, queries_per_request)
    tile_rows -= tile_rows % run
    scores = query.new_empty((tile_rows, cols), dtype=torch.float32)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        tile = scores[: end - start]
        lengths = complete_blocks[start:end]
        score_qsa_blocks_into(
            query[start:end],
            key_cache,
            page_table,
            request_indices[start:end],
            lengths,
            tile,
            page_size=page_size,
            queries_per_request=run,
            enable_pdl=enable_pdl,
        )
        _select_blocks_into(tile, lengths, selected[start:end])
    return selected
