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

"""PPU MXFP4 input quantization and expert-route finalization."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import _e2m1_encode


@triton.jit(do_not_specialize=["count", "stride_row", "stride_col"])
def _local_route_ids_kernel(
    global_ids,
    local_ids,
    count,
    stride_row,
    stride_col,
    TOPK: tl.constexpr,
    OFFSET: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = (index // TOPK) * stride_row + (index % TOPK) * stride_col
    value = tl.load(global_ids + source, index < count, other=-1).to(tl.int32) - OFFSET
    value = tl.where((value >= 0) & (value < EXPERTS), value, -1)
    tl.store(local_ids + index, value, index < count)


def local_route_ids(
    global_ids: torch.Tensor, expert_offset: int, local_experts: int
) -> torch.Tensor:
    """Return contiguous int32 local expert IDs, with off-shard routes set to -1.

    ``global_ids`` is a strided [tokens, top_k] int32 or int64 tensor.
    ``expert_offset`` is the first global ID owned by this EP rank, and
    ``local_experts`` is its expert count. Inputs and routes are not modified.
    """
    if global_ids.ndim != 2 or global_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("local expert routing requires a 2D integer tensor")
    if not 0 <= expert_offset < 2**31 or not 0 < local_experts <= 2**31 - expert_offset:
        raise ValueError("local expert range must fit nonnegative int32")
    output = torch.empty(global_ids.shape, dtype=torch.int32, device=global_ids.device)
    count = global_ids.numel()
    if count:
        _local_route_ids_kernel[(triton.cdiv(count, 256),)](
            global_ids,
            output,
            count,
            *global_ids.stride(),
            TOPK=global_ids.shape[1],
            OFFSET=expert_offset,
            EXPERTS=local_experts,
            BLOCK=256,
            num_warps=4,
        )
    return output


@triton.jit
def _quantize_mxfp4_kernel(
    x, codes, scales, K: tl.constexpr, SCALE_PAIRS: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    _quantize_mxfp4_block(x, codes, scales, row, block, K, SCALE_PAIRS)


@triton.jit
def _quantize_mxfp4_block(
    x, codes, scales, row, block, K: tl.constexpr, SCALE_PAIRS: tl.constexpr
):
    columns = block * 128 + tl.arange(0, 128)
    values = tl.load(x + row * K + columns, columns < K, other=0).to(tl.float32)
    groups = tl.reshape(values, (4, 32))
    amax = tl.maximum(tl.max(tl.abs(groups), 1), 1.0e-10)
    raw_scale = amax / 6.0
    bits = (raw_scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scaled = tl.reshape(groups / bits.to(tl.float32, bitcast=True)[:, None], (64, 2))
    low, high = tl.split(scaled)
    packed = _e2m1_encode(low) | (_e2m1_encode(high) << 4)
    packed_columns = block * 64 + tl.arange(0, 64)
    tl.store(codes + row * (K // 2) + packed_columns, packed, packed_columns < K // 2)
    exponents = tl.where(block * 4 + tl.arange(0, 4) < tl.cdiv(K, 32), bits >> 23, 0)
    first, second = tl.split(tl.reshape(exponents, (2, 2)))
    pairs = block * 2 + tl.arange(0, 2)
    tl.store(
        scales + row * SCALE_PAIRS + pairs,
        (first | (second << 8)).to(tl.uint16),
        pairs < SCALE_PAIRS,
    )


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-up group32 E8M0, packed E2M1, and row-major uint16 scale pairs."""
    rows, width = x.shape
    if not x.is_contiguous() or width % 32:
        raise ValueError("PPU MXFP4 input requires contiguous rows aligned to 32")
    codes = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty(
        (rows, triton.cdiv(width, 64)), dtype=torch.uint16, device=x.device
    )
    if rows:
        _quantize_mxfp4_kernel[(rows, triton.cdiv(width, 128))](
            x, codes, scales, K=width, SCALE_PAIRS=scales.shape[1], num_warps=4
        )
    return codes, scales


@triton.jit
def _finalize_kernel(
    routes,
    inverse,
    ids,
    weights,
    output,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    FINALIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for slot in range(TOP_K if FINALIZE else 1):
        route = row * TOP_K + slot if FINALIZE else row
        expert = tl.load(ids + route)
        source = tl.load(inverse + route).to(tl.int64)
        valid = (expert >= 0) & (expert < EXPERTS)
        value = tl.load(
            routes + source * HIDDEN + columns,
            valid & (columns < HIDDEN),
            other=0,
        ).to(tl.float32)
        if FINALIZE:
            # Match the deferred finalize's single FP32 rounding per slot.
            weight = tl.load(weights + route, mask=valid, other=0.0).to(tl.float32)
            result = tl.fma(weight, value, result)
        else:
            result = value
    tl.store(output + row * HIDDEN + columns, result, columns < HIDDEN)


def finalize_routes(
    routes: torch.Tensor,
    inverse: torch.Tensor,
    local_ids: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    *,
    finalize: bool,
) -> torch.Tensor:
    """Restore canonical route order, optionally reducing weighted routes in FP32."""
    count = local_ids.shape[0] if finalize else local_ids.numel()
    output = routes.new_empty((count, routes.shape[1]))
    if count:
        _finalize_kernel[(count, triton.cdiv(routes.shape[1], 256))](
            routes,
            inverse,
            local_ids,
            weights,
            output,
            HIDDEN=routes.shape[1],
            TOP_K=local_ids.shape[1],
            EXPERTS=num_experts,
            FINALIZE=finalize,
            BLOCK=256,
            num_warps=4,
        )
    return output
