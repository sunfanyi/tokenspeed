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


"""PPU MXFP4 input quantization and narrow DeepGEMM expert tile descriptors."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _e2m1_encode(x):
    a = tl.minimum(tl.abs(x), 6.0)
    # Nearest, ties to even code, including signed zero.
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return (code | ((x.to(tl.int32, bitcast=True) >> 28) & 8)).to(tl.uint8)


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
def _merge_bits(a, b):
    return a | b


@triton.jit(do_not_specialize=["num_routes", "stride_row", "stride_col"])
def _quantize_and_route_kernel(
    X,
    IDs,
    codes,
    scales,
    local,
    counts,
    blocks,
    num_blocks,
    tokens,
    inverse,
    experts,
    num_routes,
    stride_row,
    stride_col,
    TOPK: tl.constexpr,
    BASE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per expert scans a small top-k matrix. Off-shard slots
    # and the unused suffix have a single writer in program zero.
    pid = tl.program_id(0)
    if pid < E:
        lane = tl.arange(0, BLOCK)
        idx = lane.to(tl.int64)
        src = (idx // TOPK) * stride_row + (idx % TOPK) * stride_col
        route = tl.load(IDs + src, lane < num_routes, other=-1).to(tl.int32) - BASE
        live = (route >= 0) & (route < E)
        take = route == pid
        start = tl.sum((live & (route < pid)).to(tl.int32), 0)
        count = tl.sum(take.to(tl.int32), 0)
        tl.store(counts + pid, count)
        # Distinct top-k IDs and at most 16 rows need one M16 tile per
        # active expert. A single 32-bit mask suffices for small shards.
        positions = tl.arange(0, 32)
        if E <= 32:
            bits = tl.reduce(tl.where(live, 1 << (route & 31), 0), 0, _merge_bits)
            present = (bits >> positions) & 1
            block = tl.sum(tl.where(positions < pid, present, 0), 0)
        else:
            # Program zero counts all active IDs. Other programs only
            # count the IDs below their own to get the compact block index.
            limit = tl.where(pid == 0, E, pid)
            bits = tl.where(live & (route < limit), 1 << (route & 31), 0)
            prefix = 0
            for word in tl.static_range(tl.cdiv(E, 32)):
                mask = tl.reduce(
                    tl.where((route >> 5) == word, bits, 0), 0, _merge_bits
                )
                prefix += tl.sum((mask >> positions) & 1, 0)
            block = tl.where(pid == 0, 0, prefix)
        if pid == 0:
            if E <= 32:
                tl.store(num_blocks, tl.sum(present, 0))
            else:
                tl.store(num_blocks, prefix)
            total = tl.sum(live.to(tl.int32), 0)
            tl.store(local + lane, tl.where(live, route, -1), lane < num_routes)
            tl.store(inverse + lane, -1, (lane < num_routes) & (~live))
            tl.store(experts + lane, -1, (lane < num_routes) & (lane >= total))
        if count > 0:
            pos = start + tl.cumsum(take.to(tl.int32), 0) - 1
            tl.store(blocks + 4 * block, pid)
            tl.store(blocks + 4 * block + 1, count)
            tl.store(blocks + 4 * block + 2, block)
            tl.store(blocks + 4 * block + 3, start)
            tile = tokens + block * 16
            padding = tl.arange(0, 16)
            tl.store(tile + padding, num_routes // TOPK, padding >= count)
            tl.store(tile + (pos - start), lane // TOPK, take)
            tl.store(inverse + lane, pos, take)
            tl.store(experts + pos, pid, take)
    else:
        tile = pid - E
        _quantize_mxfp4_block(
            X,
            codes,
            scales,
            (tile // (K // 128)).to(tl.int64),
            tile % (K // 128),
            K,
            K // 64,
        )


def quantize_and_route(x, ids, base, experts):
    """Use the same launch for independent activation tiles and sorted routes."""
    rows, hidden = x.shape
    size = ids.numel()
    codes = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((rows, hidden // 64), dtype=torch.uint16, device=x.device)
    # Match the grouped GEMM buffer extents even for shapes with few slots.
    capacity = triton.cdiv(size + experts * 15, 16)
    # Align every view to 16 bytes. Otherwise odd rows with e.g. top-10
    # produce a second Triton specialization for the same route kernel.
    stride = triton.cdiv(size, 4) * 4
    padded_experts = triton.cdiv(experts, 4) * 4
    sizes = [stride, stride, stride, padded_experts, capacity * 4, capacity * 16, 1]
    metadata = torch.empty(sum(sizes), dtype=torch.int32, device=x.device)
    local, inverse, owner, counts, blocks, tokens, num_blocks = metadata.split(sizes)
    local, inverse, owner = local[:size], inverse[:size], owner[:size]
    counts = counts[:experts]
    _quantize_and_route_kernel[(experts + rows * (hidden // 128),)](
        x,
        ids,
        codes,
        scales,
        local,
        counts,
        blocks,
        num_blocks,
        tokens,
        inverse,
        owner,
        size,
        *ids.stride(),
        TOPK=ids.shape[1],
        BASE=base,
        E=experts,
        K=hidden,
        BLOCK=triton.next_power_of_2(16 * ids.shape[1]),
        num_warps=4 if experts <= 32 else 1,
    )
    return (
        (codes, scales),
        local.view_as(ids),
        inverse,
        (counts, blocks.view(-1, 4), tokens.view(-1, 16), num_blocks, owner),
    )
