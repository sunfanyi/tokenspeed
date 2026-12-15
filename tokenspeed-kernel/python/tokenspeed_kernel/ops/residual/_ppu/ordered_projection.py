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
from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize=["rows"])
def _striped_hc_projection(
    x,
    weight,
    partial,
    rows,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STRIPE_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    acc = tl.full((BM, BN), 0, tl.float32)
    tiles_per_stripe: tl.constexpr = STRIPE_K // BK
    for step in range(tl.cdiv(K, STRIPE_K * SPLITS) * tiles_per_stripe):
        stripe = step // tiles_per_stripe * SPLITS + split
        offset = stripe * STRIPE_K + step % tiles_per_stripe * BK
        inner = offset + tl.arange(0, BK)
        mask_a = row[:, None] < rows
        mask_b = col[None, :] < WIDTH
        if K % (STRIPE_K * SPLITS) != 0:
            mask_a = mask_a & (inner[None, :] < K)
            mask_b = mask_b & (inner[:, None] < K)
        a = tl.load(x + row[:, None] * K + inner[None, :], mask=mask_a, other=0)
        b = tl.load(
            weight + col[None, :].to(tl.int64) * K + inner[:, None],
            mask=mask_b,
            cache_modifier=".cg" if STRIPE_K > BK else "",
            other=0,
        )
        acc = tl.dot(a, b, acc)
    index = (split.to(tl.int64) * rows + row[:, None]) * WIDTH + col[None, :]
    tl.store(partial + index, acc, mask=(row[:, None] < rows) & (col[None, :] < WIDTH))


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
    if rows <= 24:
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
    _striped_hc_projection[
        (triton.cdiv(rows, bm), triton.cdiv(projection_rows, bn), splits)
    ](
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
