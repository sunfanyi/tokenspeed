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

"""Striped PPU BF16 projection with ordered FP32 reduction."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.gemm.striped import _striped_bf16_mm


@triton.jit(do_not_specialize=["rows"])
def _ordered_hc_epilogue(
    partial,
    activated,
    inject,
    rows,
    scale,
    WIDTH: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    stride = rows.to(tl.int64) * WIDTH
    total = tl.full((BLOCK,), 0, tl.float32)
    # The vendor sums the stripes in order, then rounds once to BF16.
    for split in tl.static_range(SPLITS):
        total += tl.load(partial + split * stride + offset, mask=col < WIDTH, other=0)
    value = total.to(tl.bfloat16).to(tl.float32) * scale
    tl.store(
        activated + row * LOWRANK + col, value * tl.sigmoid(value), mask=col < LOWRANK
    )
    if HAS_INJECT:
        branch = col - LOWRANK
        tl.store(inject + row * HC + branch, value, mask=(branch >= 0) & (branch < HC))


def ordered_projection(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    lowrank: int,
    hc_count: int,
    projection_rows: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project small BF16 rows using the PPU vendor's ordered K stripes.

    ``normalized`` is [rows, K], ``weight`` is [padded output, K]. The caller
    selects a layout whose vendor GEMM uses this stripe schedule. Returns
    scaled SiLU mix activations and optional injection logits in BF16.
    """
    rows, k = normalized.shape
    # Match the reference GEMM's FP32 accumulation order before BF16 rounding.
    if projection_rows == lowrank and k == 8192 and rows in (32, 64):
        # Without injection the 32-row reference has eight output tiles,
        # and partitions K nine ways. At 64 rows both layouts use four.
        bm, bn, bk, stripe_k, stages = 32, 32, 128 if rows == 32 else 64, 256, 4
        splits = 9 if rows == 32 else 4
    elif rows <= 24:
        bm, bn, bk, stripe_k, stages = 16, 64, 32, 32, 2
        splits = triton.cdiv(k, 6 * stripe_k)
    else:
        # Each split consumes two consecutive K tiles before the next stripe.
        bm, bn, bk, stripe_k, stages = 32, 32, 128, 256, 4
        splits = 8 if rows <= 32 else 4
    partial = normalized.new_empty((splits, rows, projection_rows), dtype=torch.float32)
    activated = normalized.new_empty((rows, lowrank))
    inject = (
        normalized.new_empty((rows, hc_count)) if projection_rows > lowrank else None
    )
    _striped_bf16_mm[(triton.cdiv(rows, bm), triton.cdiv(projection_rows, bn), splits)](
        normalized,
        weight,
        partial,
        rows,
        k,
        projection_rows,
        splits,
        bm,
        bn,
        bk,
        stripe_k,
        num_warps=4,
        num_stages=stages,
    )
    # Give each lane of this four-warp CTA a column in the ordered reduction.
    block = 128
    _ordered_hc_epilogue[(rows, triton.cdiv(projection_rows, block))](
        partial,
        activated,
        inject if inject is not None else activated,
        rows,
        scale,
        projection_rows,
        lowrank,
        hc_count,
        inject is not None,
        splits,
        block,
        num_warps=4,
    )
    return activated, inject
