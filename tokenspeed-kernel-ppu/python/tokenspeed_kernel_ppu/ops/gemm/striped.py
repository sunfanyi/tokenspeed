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


@triton.jit(do_not_specialize=["rows"])
def _striped_bf16_mm(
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
def _reduce_stripes(partial, out, rows, N: tl.constexpr, SPLITS: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * 128 + tl.arange(0, 128)
    stride = rows.to(tl.int64) * N
    total = tl.full((128,), 0, tl.float32)
    for split in tl.static_range(SPLITS):
        total += tl.load(partial + split * stride + offset)
    tl.store(out + offset, total)


def striped_bf16_mm(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor | None, splits: int, stripe: int
) -> torch.Tensor:
    """Project A onto rows of B using the specified split-K reduction order."""
    m, k = A.shape
    n = B.shape[0]
    if splits == 1:
        bm, bn, bk, warps = 16, 16, 256, 2
    elif stripe == 32:
        bm, bn, bk, warps = 16, 64, 32, 4
    else:
        bm, bn, bk, warps = 32, 32, 128, 4
    if out is None:
        out = A.new_empty((m, n), dtype=A.dtype)
    partial = out if splits == 1 else A.new_empty((splits, m, n), dtype=torch.float32)
    _striped_bf16_mm[(triton.cdiv(m, bm), n // bn, splits)](
        A,
        B,
        partial,
        m,
        k,
        n,
        splits,
        bm,
        bn,
        bk,
        stripe,
        num_warps=warps,
        num_stages=4,
    )
    if splits > 1:
        _reduce_stripes[(m * n // 128,)](partial, out, m, n, splits, num_warps=4)
    return out
