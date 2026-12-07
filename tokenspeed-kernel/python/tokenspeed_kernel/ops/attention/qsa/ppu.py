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

from functools import cache
from math import gcd
from pathlib import Path

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops._ppu_native import load_hgcc
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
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
def _compact_slots_kernel(
    selected,
    slots,
    counts,
    width,
    stride_row,
    stride_column,
    cache_slots,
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
    features={"cuda_graph"},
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
    slots = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    counts = torch.empty(rows, device=q.device, dtype=torch.int32)
    _compact_slots_kernel[(rows,)](
        selected_slots,
        slots,
        counts,
        width,
        selected_slots.stride(0),
        selected_slots.stride(1),
        k_cache.shape[0],
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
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
            for dtype in (torch.bfloat16, torch.float16)
        }
    ),
    traits={"block_topk": frozenset({512}), "fits_score_row": frozenset({True})},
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
) -> torch.Tensor:
    """Select logical blocks in row tiles. See ``qsa_block_topk_stream`` for arguments and returns."""
    from tokenspeed_kernel.ops.attention.qsa.triton import score_qsa_blocks_into

    rows = query.shape[0]
    cols = page_table.shape[1] * page_size
    selected = query.new_empty((rows, block_topk), dtype=torch.int32)
    if rows == 0 or cols == 0:
        return selected.fill_(-1)
    tile_rows = min(rows, max_partial_bytes // (cols * 4))
    if tile_rows < 1:
        raise ValueError("PPU QSA selection requires scratch for one FP32 score row")
    # Align tiles to a power-of-two divisor of the request width. An odd
    # scratch capacity must not force independent K loads for every query.
    run = None
    if queries_per_request is not None:
        run = gcd(queries_per_request, 1 << (tile_rows.bit_length() - 1))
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
