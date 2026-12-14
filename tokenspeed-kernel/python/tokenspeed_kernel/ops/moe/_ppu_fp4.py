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


"""Generate the narrow DeepGEMM expert tile descriptors alongside MXFP4 input."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.moe._ppu import _quantize_mxfp4_block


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
