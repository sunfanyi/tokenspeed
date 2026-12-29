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

"""Branch-local QSA metadata and boundary scores for tree verification and draft lanes."""

from dataclasses import dataclass, replace

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.qsa.metadata import PackedQSASlots


@dataclass
class QSATreeRows:
    # Path entries are request-local physical window offsets in logical depth order.
    path: torch.Tensor
    prefix: torch.Tensor
    self_slots: torch.Tensor
    prefix_blocks: torch.Tensor
    score_lengths: torch.Tensor
    width: int
    packed_slots: PackedQSASlots | None = None


@triton.jit
def _tree_rows(
    mask,
    lengths,
    qtable,
    rtable,
    path,
    self_slots,
    prefix_blocks,
    positions,
    requests,
    qlocs,
    rlocs,
    complete,
    score_lengths,
    stride_q,
    stride_r,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    W: tl.constexpr,
    TILE: tl.constexpr,
    RATIO: tl.constexpr,
    QPAGE: tl.constexpr,
    RPAGE: tl.constexpr,
):
    row = tl.program_id(0)
    req = row // ROWS
    nodes = tl.arange(0, TILE)
    words = tl.load(mask + row * tl.cdiv(W, 64) + nodes // 64, mask=nodes < W, other=0)
    active = ((words.to(tl.uint64) >> (nodes % 64)) & 1).to(tl.int32) * (nodes < W)
    depths = tl.cumsum(active, 0) - 1
    tl.store(path + row * W + depths, nodes, mask=active != 0)
    count = tl.sum(active, 0)
    own = tl.max(tl.where(active != 0, nodes, -1), 0)
    prefix = tl.load(lengths + req).to(tl.int64)
    pos = prefix + count - 1
    valid = (count > 0) & (prefix >= 0)
    qpage = tl.load(qtable + req * stride_q + pos // QPAGE, mask=valid, other=0).to(
        tl.int64
    )
    rpage = tl.load(rtable + req * stride_r + pos // RPAGE, mask=valid, other=0).to(
        tl.int64
    )
    tl.store(positions + row, tl.where(valid, pos, -1))
    tl.store(requests + row, req)
    tl.store(self_slots + row, own)
    end = tl.where(valid, (pos + 1) // RATIO, 0)
    tl.store(prefix_blocks + row, tl.where(end > TOPK, prefix // RATIO, 0))
    tl.store(score_lengths + row, tl.where(end > TOPK, end, 0))
    tl.store(complete + row, end)
    tl.store(qlocs + row, tl.where(qpage > 0, qpage * QPAGE + pos % QPAGE, 0))
    tl.store(rlocs + row, tl.where(rpage > 0, rpage * RPAGE + pos % RPAGE, 0))


def tree_metadata(
    mask,
    prefix,
    rows_per_request,
    width,
    qtable,
    rtable,
    qpage,
    rpage,
    ratio,
    block_topk=0,
):
    rows = prefix.numel() * rows_per_request
    path = torch.empty((rows, width), dtype=torch.int32, device=prefix.device)
    own, prior, requests, complete, score_lengths = (
        path.new_empty(rows) for _ in range(5)
    )
    pos, qloc, rloc = (path.new_empty(rows, dtype=torch.int64) for _ in range(3))
    _tree_rows[(rows,)](
        mask,
        prefix,
        qtable,
        rtable,
        path,
        own,
        prior,
        pos,
        requests,
        qloc,
        rloc,
        complete,
        score_lengths,
        qtable.stride(0),
        rtable.stride(0),
        rows_per_request,
        block_topk,
        width,
        triton.next_power_of_2(width),
        ratio,
        qpage,
        rpage,
    )
    return QSATreeRows(path, prefix, own, prior, score_lengths, width), (
        pos,
        requests,
        qloc,
        rloc,
        complete,
    )


@triton.jit
def _stage_lanes(
    raw,
    rope,
    requests,
    own,
    raw_window,
    rope_window,
    stride_raw,
    stride_dim,
    stride_rope,
    stride_axis,
    W: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    node = tl.load(own + row)
    if node >= 0:
        slot = tl.load(requests + row) * W + node
        d = tl.arange(0, TILE)
        tl.store(
            raw_window + slot * D + d,
            tl.load(raw + row * stride_raw + d * stride_dim, mask=d < D, other=0),
            mask=d < D,
        )
        axis = tl.arange(0, 4)
        tl.store(
            rope_window + slot * 3 + axis,
            tl.load(
                rope + row * stride_rope + axis * stride_axis, mask=axis < 3, other=0
            ),
            mask=axis < 3,
        )


def stage_lanes(raw, rope, requests, tree, raw_window, rope_window):
    d = raw.shape[-1]
    _stage_lanes[(raw.shape[0],)](
        raw,
        rope,
        requests,
        tree.self_slots,
        raw_window,
        rope_window,
        raw.stride(0),
        raw.stride(-1),
        rope.stride(0),
        rope.stride(1),
        tree.width,
        d,
        triton.next_power_of_2(d),
    )


@triton.jit
def _boundary_scores(
    q,
    boundary_keys,
    requests,
    prefix,
    prefix_blocks,
    complete,
    path,
    scores,
    sqr,
    sqh,
    sqd,
    slr,
    W: tl.constexpr,
    RATIO: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TH: tl.constexpr,
    TD: tl.constexpr,
    TB: tl.constexpr,
):
    # Decode scores span the full context capacity even for short prefixes.
    row = tl.program_id(0).to(tl.int64)
    first = tl.load(prefix_blocks + row)
    end = tl.load(complete + row)
    if first < end:
        req = tl.load(requests + row)
        start = tl.load(prefix + req)
        b = first + tl.arange(0, TB)
        depth = (b + 1) * RATIO - 1 - start
        node = tl.load(path + row * W + depth, mask=b < end, other=0)
        h, d = tl.arange(0, TH), tl.arange(0, TD)
        qv = tl.load(
            q + row * sqr + h[:, None] * sqh + d[None, :] * sqd,
            mask=(h[:, None] < H) & (d[None, :] < D),
            other=0.0,
        )
        kv = tl.load(
            boundary_keys + ((req * W + node[None, :]) * D + d[:, None]),
            mask=(d[:, None] < D) & (b[None, :] < end),
            other=0.0,
        )
        dot = tl.dot(qv, kv, out_dtype=tl.float32)
        result = tl.sum(tl.maximum(dot, 0.0), 0)
        tl.store(scores + row * slr + b, result, mask=b < end)


def score_tree_boundaries(q, boundary_keys, requests, complete, tree, ratio, scores):
    _, h, d = q.shape
    _boundary_scores[(q.shape[0],)](
        q,
        boundary_keys,
        requests,
        tree.prefix,
        tree.prefix_blocks,
        complete,
        tree.path,
        scores,
        *q.stride(),
        scores.stride(0),
        tree.width,
        ratio,
        h,
        d,
        max(16, triton.next_power_of_2(h)),
        max(16, triton.next_power_of_2(d)),
        max(16, triton.next_power_of_2(triton.cdiv(tree.width, ratio))),
    )


def select_tree_blocks(
    q,
    cache,
    table,
    requests,
    tree,
    ratio,
    boundary,
    block_topk,
    query_width,
    max_logits_bytes,
):
    """Rank committed and branch-local blocks together, tiling rows to bound logits scratch."""
    from tokenspeed_kernel.ops.attention.qsa import (
        qsa_block_scores,
        qsa_block_topk_select,
    )

    columns = cache.shape[1] * table.shape[1]
    rows = q.shape[0]
    tile = max(1, max_logits_bytes // (4 * columns))
    # Whole request runs share historical K loads. A budget smaller than a run
    # still admits a single query without allocating the complete score matrix.
    tile = (tile // query_width) * query_width if tile >= query_width else tile
    groups = query_width if tile % query_width == 0 else 1
    keys = cache.view(-1, 1, q.shape[-1])
    batches = []
    for start in range(0, rows, tile):
        span = slice(start, min(start + tile, rows))
        prefix_blocks = tree.prefix_blocks[span]
        scores = qsa_block_scores(
            q[span],
            keys,
            table,
            requests[span],
            prefix_blocks,
            page_size=cache.shape[1],
            queries_per_request=groups,
            enable_pdl=False,
            solution=None,
            override=None,
        )
        lengths = tree.score_lengths[span]
        score_tree_boundaries(
            q[span],
            boundary,
            requests[span],
            lengths,
            replace(tree, path=tree.path[span], prefix_blocks=prefix_blocks),
            ratio,
            scores,
        )
        batches.append(
            qsa_block_topk_select(
                scores,
                block_topk,
                lengths=lengths,
                enable_pdl=False,
                solution=None,
                override=None,
            )
        )
        del scores
    return batches[0] if len(batches) == 1 else torch.cat(batches)


@triton.jit
def _tree_slots(
    selected,
    requests,
    positions,
    complete,
    prefix,
    path,
    pages,
    output,
    counts,
    cu,
    st,
    sb,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    W: tl.constexpr,
    TILE: tl.constexpr,
    ALL_FIT: tl.constexpr,
    PACK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    req = tl.load(requests + row)
    base = tl.load(prefix + req)
    full = tl.load(complete + row)
    pos = tl.load(positions + row)
    block = col // RATIO
    if not ALL_FIT:
        if full > TOPK // RATIO:
            block = tl.load(
                selected + row * sb + col // RATIO, mask=col < TOPK, other=-1
            )
    logical = tl.where(
        col < TOPK, block * RATIO + col % RATIO, full * RATIO + col - TOPK
    )
    live = (logical >= 0) & (logical <= pos) & ((col >= TOPK) | (block < full))
    depth = logical - base
    in_tree = live & (depth >= 0)
    node = tl.load(path + row * W + depth, mask=in_tree, other=0)
    slot = tl.where(in_tree, base + node, logical).to(tl.int64)
    phys = tl.load(pages + req * st + slot // PAGE, mask=live, other=0).to(tl.int64)
    width = TOPK + RATIO - 1
    valid = live & (phys > 0) & (col < width)
    physical = phys * PAGE + slot % PAGE
    if PACK:
        count = tl.sum(valid.to(tl.int32))
        dst = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(output + row * width + dst, physical, valid)
        tl.store(output + row * width + count + col, -1, count + col < width)
        tl.store(counts + row, count)
        tl.store(cu + row, row)
        if row == 0:
            rows = tl.num_programs(0)
            tl.store(cu + rows, rows)
    else:
        tl.store(output + row * width + col, tl.where(valid, physical, -1), col < width)


def tree_slots(
    blocks,
    requests,
    positions,
    complete,
    tree,
    pages,
    page_size,
    ratio,
    *,
    block_topk=None,
    pack=False,
):
    topk = (blocks.shape[1] if block_topk is None else block_topk) * ratio
    width = topk + ratio - 1
    rows = requests.numel()
    if pack:
        # One allocation lets recording the slot tensor on the attention stream
        # also protect the two SAIL metadata arrays.
        storage = requests.new_empty(rows * width + 2 * rows + 1)
        slots, counts, cu = storage.split((rows * width, rows, rows + 1))
        out = slots.view(rows, width)
    else:
        out = requests.new_empty((rows, width))
        counts = cu = None
    tile = triton.next_power_of_2(width) if pack else 256
    _tree_slots[(rows, triton.cdiv(width, tile))](
        blocks if blocks is not None else requests,
        requests,
        positions,
        complete,
        tree.prefix,
        tree.path,
        pages,
        out,
        counts,
        cu,
        pages.stride(0),
        blocks.stride(0) if blocks is not None else 0,
        page_size,
        ratio,
        topk,
        tree.width,
        tile,
        blocks is None,
        pack,
    )
    return PackedQSASlots(out, counts, cu) if pack else out


@triton.jit
def _commit_tree_keys(
    raw_ptrs,
    rope_ptrs,
    compressed_ptrs,
    raw,
    rope,
    positions,
    rlocs,
    qlocs,
    compressed,
    path,
    lengths,
    k_layer,
    k_row,
    c_layer,
    raw_page,
    raw_slot,
    raw_dim,
    rope_page,
    c_page,
    c_row,
    c_dim,
    RATIO: tl.constexpr,
    RPAGE: tl.constexpr,
    QROWS: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    req = tl.program_id(0)
    depth = tl.program_id(1)
    layer = tl.program_id(2)
    length = tl.load(lengths + req)
    if depth < length:
        row = req * W + tl.load(path + req * W + depth)
        pos = tl.load(positions + row)
        rloc = tl.load(rlocs + row)
        qloc = tl.load(qlocs + row)
        d = tl.arange(0, TILE)
        if depth >= length - RATIO and rloc > 0:
            raw_ptr = tl.cast(tl.load(raw_ptrs + layer), tl.pointer_type(tl.bfloat16))
            src = tl.load(raw + layer * k_layer + row * k_row + d, mask=d < D, other=0)
            tl.store(
                raw_ptr
                + (rloc // RPAGE) * raw_page
                + pos % RATIO * raw_slot
                + d * raw_dim,
                src,
                mask=d < D,
            )
            if pos % RATIO == 0:
                axis = tl.arange(0, 4)
                rope_ptr = tl.cast(
                    tl.load(rope_ptrs + layer), tl.pointer_type(tl.int64)
                )
                tl.store(
                    rope_ptr + (rloc // RPAGE) * rope_page + axis,
                    tl.load(rope + row * 3 + axis, mask=axis < 3, other=0),
                    mask=axis < 3,
                )
        if (pos + 1) % RATIO == 0 and qloc > 0 and rloc > 0:
            cptr = tl.cast(
                tl.load(compressed_ptrs + layer),
                tl.pointer_type(compressed.dtype.element_ty),
            )
            slot = qloc // RATIO
            vec = tl.load(
                compressed + layer * c_layer + row * D + d, mask=d < D, other=0.0
            )
            tl.store(
                cptr + slot // QROWS * c_page + slot % QROWS * c_row + d * c_dim,
                vec,
                mask=d < D,
            )


def commit_tree_keys(workspace, path, lengths, recent_page_size):
    raw, rope, c = (
        workspace.raw_cache,
        workspace.position_cache,
        workspace.compressed_cache,
    )
    bs, width = path.shape
    d = raw.shape[-1]
    _commit_tree_keys[(bs, width, workspace.raw_addresses.numel())](
        workspace.raw_addresses,
        workspace.position_addresses,
        workspace.compressed_addresses,
        workspace.token_k,
        workspace.position_values,
        workspace.logical_positions,
        workspace.recent_locs,
        workspace.qsa_locs,
        workspace.boundary_keys,
        path,
        lengths,
        workspace.token_k.stride(0),
        workspace.token_k.stride(2),
        workspace.boundary_keys.stride(0),
        raw.stride(0),
        raw.stride(1),
        raw.stride(-1),
        rope.stride(0),
        c.stride(0),
        c.stride(1),
        c.stride(-1),
        raw.shape[1],
        recent_page_size,
        c.shape[1],
        width,
        d,
        triton.next_power_of_2(d),
    )
