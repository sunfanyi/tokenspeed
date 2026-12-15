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

"""Prepare packed physical slots and descales for PPU FlashAttention."""

from __future__ import annotations

from tokenspeed_kernel_ppu._triton import tl, triton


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
