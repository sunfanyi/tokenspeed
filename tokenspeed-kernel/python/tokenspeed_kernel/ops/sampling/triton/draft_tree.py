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

"""Select and number the nodes of a dynamic draft tree (EAGLE-2 style).

Drafting records ``E`` scored candidates per request: token, cumulative
log-probability, parent candidate (``-1`` under the root) and depth. The tree
keeps the best ``N - 1`` of them under the root and numbers them depth first,
each node's children best first, so the most likely path is ``0, 1, 2, ..``.
Selection ranks candidates in parallel blocks; ordering runs on the kept nodes only.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

__all__ = ["draft_tree_expand", "draft_tree_finalize", "load_tree_ancestry"]


class TP8TreePlan(NamedTuple):
    """Single-request 5/4/16 decode inputs. All fields depend only on verified rows."""

    frontier: torch.Tensor
    gather_ids: torch.Tensor
    window: torch.Tensor
    positions: torch.Tensor
    starts: torch.Tensor


@triton.jit
def _tp8_tree_plan(
    valid,
    slots,
    accepted,
    output,
    frontier,
    gather,
    window,
    positions,
    starts,
    history,
    write_slots,
    roots,
    BOUND: tl.constexpr,
    CAP: tl.constexpr,
):
    slot = tl.load(slots).to(tl.int64)
    n = tl.load(accepted).to(tl.int32)
    prefix = tl.load(valid + slot).to(tl.int32) + n
    last = tl.load(output + n - 1, (n >= 1) & (n <= 16), 0)
    tl.store(frontier, prefix)
    tl.store(gather, n - 1)
    row = tl.arange(0, 16)
    # The four simultaneous queries share a rotary position but occupy
    # consecutive physical slots. The next step advances those by four.
    tl.store(window + row, last)
    tl.store(positions + row, prefix + row // 4)
    tl.store(starts + row, prefix + row * 4, row < 4)
    if history is not None:
        # The write slot can differ from the slot used to read the prefix.
        # Append the old root and all n packed outputs, including the bonus.
        dst = tl.load(write_slots).to(tl.int64)
        start = prefix.to(tl.int64) - n
        i = tl.arange(0, 32)
        live = (
            (dst >= 0) & (dst < BOUND) & (i <= n) & (start + i >= 0) & (start + i < CAP)
        )
        value = tl.load(output + i - 1, (i > 0) & (i <= n) & (i <= 16), 0)
        tl.store(
            history + dst * CAP + start + i,
            tl.where(i == 0, tl.load(roots), value),
            live,
        )


def tp8_tree_plan(valid, slots, accepted, output, *, append=None) -> TP8TreePlan:
    """Prepare one TP8 tree from its packed verifier output."""
    if (
        slots.numel() != 1
        or accepted.numel() != 1
        or output.numel() != 16
        or not output.is_contiguous()
    ):
        raise ValueError("Expected one packed TP8 16-node tree")
    plan = TP8TreePlan(
        valid.new_empty((1,), dtype=torch.int32),
        valid.new_empty((1,), dtype=torch.int64),
        valid.new_empty((1, 16), dtype=torch.int32),
        valid.new_empty((4, 4), dtype=torch.int64),
        valid.new_empty((4,), dtype=torch.int32),
    )
    history, write_slots, roots = append if append is not None else (None, None, None)
    bound, capacity = history.shape if history is not None else (1, 0)
    _tp8_tree_plan[(1,)](
        valid,
        slots,
        accepted,
        output,
        *plan,
        history,
        write_slots,
        roots,
        bound - 1,
        capacity,
        num_warps=1,
    )
    return plan


@triton.jit
def _tp8_seed_tree(
    scores,
    tokens,
    prefix,
    entry_scores,
    entry_tokens,
    parents,
    depths,
    lane_scores,
    lane_entries,
    lane_mask,
    frontier,
    window_seq_lens,
):
    # Write just row zero of the persistent tables. Subsequent expansions
    # see the same four seed entries as DraftTree.seed.
    idx = tl.arange(0, 4)
    s = tl.load(scores + idx)
    ids = tl.load(tokens + idx)
    p = tl.load(prefix)
    tl.store(entry_scores + idx, s)
    tl.store(entry_tokens + idx, ids)
    tl.store(parents + idx, -1)
    tl.store(depths + idx, 1)
    tl.store(lane_scores + idx, s)
    tl.store(lane_entries + idx, idx)
    tl.store(lane_mask + idx, 1 << idx)
    tl.store(frontier, p)
    tl.store(window_seq_lens, p + 16)


def tp8_seed_tree(
    scores,
    tokens,
    prefix,
    entry_scores,
    entry_tokens,
    parents,
    depths,
    lane_scores,
    lane_entries,
    lane_mask,
    frontier,
    window_seq_lens,
) -> None:
    """Initialize the single TP8 request's four lanes after the first proposal."""
    if scores.shape != (1, 4) or tokens.shape != (1, 4):
        raise ValueError("Expected one four-lane TP8 proposal")
    _tp8_seed_tree[(1,)](
        scores,
        tokens,
        prefix,
        entry_scores,
        entry_tokens,
        parents,
        depths,
        lane_scores,
        lane_entries,
        lane_mask,
        frontier,
        window_seq_lens,
        num_warps=1,
    )


@triton.jit
def _finite_scores(scores_ptr, offs, ok):
    score = tl.load(scores_ptr + offs, mask=ok, other=float("-inf"))
    return tl.where(score == score, score, float("-inf"))


@triton.jit
def _draft_tree_select_kernel(
    scores_ptr,  # [bs, E] float32
    kept_ptr,  # [bs, N - 1] int32 out: kept entry of each global rank
    slot_ptr,  # [bs, E] int32 out: global rank of each kept entry
    E: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Program (req, block): global rank of BLOCK entries -- entries strictly
    better, ties to the lower entry id -- and the best N - 1 by rank."""
    req = tl.program_id(0)
    base = req * E
    ent = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ent_ok = ent < E
    score = _finite_scores(scores_ptr, base + ent, ent_ok)
    rank = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, E, CHUNK):
        other = start + tl.arange(0, CHUNK)
        other_ok = other < E
        other_score = _finite_scores(scores_ptr, base + other, other_ok)
        better = (other_score[None, :] > score[:, None]) | (
            (other_score[None, :] == score[:, None]) & (other[None, :] < ent[:, None])
        )
        rank += tl.sum((better & other_ok[None, :]).to(tl.int32), axis=1)
    # A child never outranks its parent (score <= parent's, ties to the lower id).
    kept = ent_ok & (rank < N - 1)
    tl.store(kept_ptr + req * (N - 1) + rank, ent.to(tl.int32), mask=kept)
    if slot_ptr is not None:
        tl.store(slot_ptr + base + ent, rank, mask=kept)


@triton.jit
def _order_16_kernel(
    parent_ptr,
    depth_ptr,
    tokens_ptr,
    root_ptr,
    kept_ptr,
    out_tokens_ptr,
    out_parent_ptr,
):
    """Number one 5/4/16 tree using a single warp and no global rank lookup."""
    slots = tl.arange(0, 16)
    valid = slots < 15
    ent = tl.load(kept_ptr + slots, valid, -2)
    safe = tl.maximum(ent, 0)
    parent = tl.load(parent_ptr + safe, valid, -1).to(tl.int32)
    level = tl.load(depth_ptr + safe, valid, 5).to(tl.int32)
    token = tl.load(tokens_ptr + safe, valid, 0).to(tl.int32)

    # Slot 15 stands for the root. It has a zero key and points to itself.
    same = parent[:, None] == parent[None, :]
    earlier = slots[None, :] < slots[:, None]
    sibling = tl.sum((same & earlier).to(tl.int32), axis=1)
    match = parent[:, None] == ent[None, :]
    parent_slot = tl.min(tl.where(match, slots[None, :], 15), axis=1)
    # Five six-bit fields fit in int32. Merge disjoint path segments
    # of length 1, 2 and 4 to cover every ancestor and the node itself.
    key = tl.where(valid, (sibling + 1) << ((5 - level) * 6), 0)
    up = parent_slot
    for i in tl.static_range(3):
        key = key | tl.gather(key, up, axis=0)
        if i < 2:
            up = tl.gather(up, up, axis=0)
    before = (key[None, :] < key[:, None]) & valid[None, :]
    node = 1 + tl.sum(before.to(tl.int32), axis=1)
    parent_node = tl.where(parent_slot < 15, tl.gather(node, parent_slot, axis=0), 0)
    tl.store(out_tokens_ptr + node, token, valid)
    tl.store(out_parent_ptr + node, parent_node, valid)
    tl.store(out_tokens_ptr, tl.load(root_ptr).to(tl.int32))
    tl.store(out_parent_ptr, -1)


@triton.jit
def _draft_tree_order_kernel(
    parent_ptr,  # [bs, E] int64 parent candidate, -1 under the root
    depth_ptr,  # [bs, E] int64
    tokens_ptr,  # [bs, E] int64
    root_ptr,  # [bs] root token
    kept_ptr,  # [bs, N - 1] int32 kept entry by global rank
    slot_ptr,  # [bs, E] int32 global rank of each kept entry
    out_tokens_ptr,  # [bs, N] int32
    out_parent_ptr,  # [bs, N] int32
    sibling_ptr,  # [bs, K_PAD] int32 scratch
    pos_ptr,  # [bs, K_PAD] int32 scratch
    root_stride,
    E: tl.constexpr,
    N: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    RANK_BITS: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Number the kept entries depth first, children best first."""
    req = tl.program_id(0)
    base = req * E
    scratch = req * K_PAD
    slots = tl.arange(0, K_PAD)
    ok = slots < N - 1
    ent = tl.load(kept_ptr + req * (N - 1) + slots, mask=ok, other=0)
    parent = tl.load(parent_ptr + base + ent, mask=ok, other=-2)

    # Sibling rank: kept siblings of better global rank.
    ahead = (parent[None, :] == parent[:, None]) & (slots[None, :] < slots[:, None])
    sibling = tl.sum((ahead & ok[None, :]).to(tl.int32), axis=1)
    tl.store(sibling_ptr + scratch + slots, sibling)
    tl.debug_barrier()

    # Depth-first key: (sibling rank + 1) per level from the root down.
    key = tl.zeros([K_PAD], dtype=tl.int64)
    cursor = tl.where(ok, slots, -1)
    for _ in tl.static_range(MAX_DEPTH):
        live = cursor >= 0
        safe = tl.where(live, cursor, 0)
        cur_ent = tl.load(kept_ptr + req * (N - 1) + safe, mask=live, other=0)
        level = tl.load(depth_ptr + base + cur_ent, mask=live, other=0)
        digit = tl.load(sibling_ptr + scratch + safe, mask=live, other=0).to(tl.int64)
        key += tl.where(live, (digit + 1) << ((MAX_DEPTH - level) * RANK_BITS), 0)
        up = tl.load(parent_ptr + base + cur_ent, mask=live, other=-1)
        cursor = tl.where(
            up >= 0,
            tl.load(slot_ptr + base + tl.where(up >= 0, up, 0), mask=up >= 0, other=-1),
            -1,
        )

    pos = tl.sum(((key[None, :] < key[:, None]) & ok[None, :]).to(tl.int32), axis=1)
    tl.store(pos_ptr + scratch + slots, pos)
    tl.debug_barrier()

    has_parent = ok & (parent >= 0)
    parent_slot = tl.load(
        slot_ptr + base + tl.where(has_parent, parent, 0), mask=has_parent, other=0
    )
    parent_pos = tl.load(pos_ptr + scratch + parent_slot, mask=has_parent, other=-1)
    node = pos + 1
    tokens = tl.load(tokens_ptr + base + ent, mask=ok, other=0)
    tl.store(out_tokens_ptr + req * N + node, tokens.to(tl.int32), mask=ok)
    tl.store(out_parent_ptr + req * N + node, parent_pos + 1, mask=ok)
    tl.store(
        out_tokens_ptr + req * N, tl.load(root_ptr + req * root_stride).to(tl.int32)
    )
    tl.store(out_parent_ptr + req * N, -1)


@triton.jit
def _tree_ancestry_kernel(
    parent_ptr,  # [bs, N] int32 out: the gathered parents
    depth_ptr,  # [bs, N] int32
    mask_ptr,  # [bs, N] int64
    parent_map_ptr,  # [pool, N] parents by pool row
    pool_rows_ptr,  # [bs] pool row of each request
    positions_ptr,  # [bs * N] window positions vc + i, made vc + depth
    stride_map,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
):
    req = tl.program_id(0)
    nodes = tl.arange(0, N_PAD)
    ok = nodes < N
    row = tl.load(pool_rows_ptr + req).to(tl.int64)
    tree_ptr = parent_map_ptr + row * stride_map
    mask = tl.full([N_PAD], 1, tl.int64) << nodes.to(tl.int64)
    depth = tl.zeros([N_PAD], dtype=tl.int32)
    cursor = tl.load(tree_ptr + nodes, mask=ok, other=-1)
    tl.store(parent_ptr + req * N + nodes, cursor, mask=ok)
    live = cursor >= 0
    while tl.max(live.to(tl.int32), axis=0) > 0:
        safe = tl.where(live, cursor, 0)
        mask |= tl.where(live, tl.full([N_PAD], 1, tl.int64) << safe.to(tl.int64), 0)
        depth += live.to(tl.int32)
        cursor = tl.where(live, tl.load(tree_ptr + safe, mask=live, other=-1), -1)
        live = cursor >= 0
    tl.store(depth_ptr + req * N + nodes, depth, mask=ok)
    tl.store(mask_ptr + req * N + nodes, mask, mask=ok)
    window = positions_ptr + req * N + nodes
    tl.store(window, tl.load(window, mask=ok) + (depth - nodes), mask=ok)


def load_tree_ancestry(
    parent_map: torch.Tensor,
    pool_rows: torch.Tensor,
    parent: torch.Tensor,
    depth: torch.Tensor,
    mask: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """One launch for a verify step's trees: gather each request's parents
    from ``parent_map`` by pool row, derive every node's depth and
    ancestor-or-self mask, and move the window's positions from ``vc + i`` to
    ``vc + depth``.

    Args:
        parent_map: ``[pool, N]`` int32 parents by pool row (unit inner
            stride): ``-1`` for the root, every parent index below its
            child's; ``N <= 64``.
        pool_rows: ``[bs]`` integer pool row of each request.
        parent: ``[bs, N]`` int32 output, the gathered parents.
        depth: ``[bs, N]`` int32 output.
        mask: ``[bs, N]`` int64 output; bit ``j`` marks node ``j`` as an
            ancestor of, or equal to, the row's node.
        positions: ``[bs * N]`` window positions, shifted in place.
    """
    bs, num_nodes = parent.shape
    if num_nodes > 64:
        raise ValueError(f"a 64-bit mask holds at most 64 nodes, got {num_nodes}")
    if bs == 0:
        return
    _tree_ancestry_kernel[(bs,)](
        parent,
        depth,
        mask,
        parent_map,
        pool_rows,
        positions,
        parent_map.stride(0),
        N=num_nodes,
        N_PAD=max(16, triton.next_power_of_2(num_nodes)),
    )


@triton.jit
def _draft_tree_expand_kernel(
    child_scores_ptr,  # [bs, K * K] float32, lane-major
    child_tokens_ptr,  # [bs, K * K] int64
    lane_scores_ptr,  # [bs, K] float32, updated in place
    lane_entry_ptr,  # [bs, K] int64, updated in place
    entry_scores_ptr,  # [bs, E] float32
    entry_parent_ptr,  # [bs, E] int64
    entry_depth_ptr,  # [bs, E] int64
    entry_tokens_ptr,  # [bs, E] int64
    lane_tokens_ptr,  # [bs, K] int64 out
    lane_mask_ptr,  # [bs, K] int64 lane ancestor masks, updated in place
    hidden_src_ptr,  # [bs * K, HIDDEN] this step's lane hidden rows
    hidden_dst_ptr,  # [bs * K, HIDDEN] next step's lane hidden rows
    stride_hidden_src,
    stride_hidden_dst,
    start,
    depth,
    num_entries,
    mask_bit_base,
    K: tl.constexpr,
    KK_PAD: tl.constexpr,
    PREPARE_NEXT: tl.constexpr,
    HIDDEN: tl.constexpr,
    HBLOCK: tl.constexpr,
    SMALL_TILE: tl.constexpr,
    GATHER_ROWS: tl.constexpr,
):
    req = tl.program_id(0)
    idx = tl.arange(0, KK_PAD)
    ok = idx < K * K
    lane = idx // K
    child = tl.load(child_scores_ptr + req * K * K + idx, mask=ok, other=float("-inf"))
    # A child never scores above its parent, which keeps finalize's kept set a tree.
    child = tl.where(child > 0.0, 0.0, child)
    token = tl.load(child_tokens_ptr + req * K * K + idx, mask=ok, other=0)
    score = tl.load(lane_scores_ptr + req * K + lane, mask=ok, other=0.0) + child
    # NaN (e.g. a padded request's garbage logits) ranks last, so ranks stay a permutation.
    score = tl.where(score == score, score, float("-inf"))
    parent = tl.load(lane_entry_ptr + req * K + lane, mask=ok, other=-1)

    entry = req * num_entries + start + idx
    tl.store(entry_scores_ptr + entry, score, mask=ok)
    tl.store(entry_parent_ptr + entry, parent, mask=ok)
    tl.store(entry_depth_ptr + entry, tl.full([KK_PAD], depth, tl.int64), mask=ok)
    tl.store(entry_tokens_ptr + entry, token, mask=ok)

    # Rank among the K * K children, ties to the lower index; the best K become the lanes.
    if SMALL_TILE:
        # All K² children fit in one warp. Reuse their scores instead of
        # reloading the mutable parent scores for every comparison.
        better = (score[None, :] > score[:, None]) | (
            (score[None, :] == score[:, None]) & (idx[None, :] < idx[:, None])
        )
        rank = tl.sum((better & ok[None, :]).to(tl.int32), axis=1)
    else:
        rank = tl.zeros([KK_PAD], dtype=tl.int32)
        for j in tl.static_range(K * K):
            other_child = tl.load(child_scores_ptr + req * K * K + j)
            other = tl.where(other_child > 0.0, 0.0, other_child) + tl.load(
                lane_scores_ptr + req * K + j // K
            )
            other = tl.where(other == other, other, float("-inf"))
            rank += ((other > score) | ((other == score) & (j < idx))).to(tl.int32)
    if PREPARE_NEXT:
        parent_mask = tl.load(lane_mask_ptr + req * K + lane, mask=ok, other=0)
    tl.debug_barrier()
    best = ok & (rank < K)
    tl.store(lane_scores_ptr + req * K + rank, score, mask=best)
    tl.store(lane_entry_ptr + req * K + rank, (start + idx).to(tl.int64), mask=best)
    tl.store(lane_tokens_ptr + req * K + rank, token, mask=best)
    if PREPARE_NEXT:
        # The next step's lane r: its parent lane's ancestors plus its own lane window slot.
        own_bit = tl.full([KK_PAD], 1, tl.int64) << (mask_bit_base + rank).to(tl.int64)
        tl.store(lane_mask_ptr + req * K + rank, parent_mask | own_bit, mask=best)
    if PREPARE_NEXT and not GATHER_ROWS:
        cols = tl.arange(0, HBLOCK)
        for r in tl.static_range(K):
            src_lane = tl.sum(tl.where(best & (rank == r), lane, 0), axis=0)
            src = hidden_src_ptr + (req * K + src_lane).to(tl.int64) * stride_hidden_src
            dst = hidden_dst_ptr + (req * K + r).to(tl.int64) * stride_hidden_dst
            for c0 in range(0, HIDDEN, HBLOCK):
                c = c0 + cols
                tl.store(dst + c, tl.load(src + c, mask=c < HIDDEN), mask=c < HIDDEN)


@triton.jit
def _gather_lane_rows(
    entries,
    src,
    dst,
    stride_src,
    stride_dst,
    start,
    K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The child index is parent_lane * K + child_lane. The previous launch
    # recorded it in score order, so no extra gather indices or scratch.
    row = tl.program_id(0)
    parent = (tl.load(entries + row) - start) // K
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source = src + (row // K * K + parent) * stride_src
    target = dst + row.to(tl.int64) * stride_dst
    tl.store(target + col, tl.load(source + col, col < HIDDEN), col < HIDDEN)


def draft_tree_expand(
    child_scores: torch.Tensor,
    child_tokens: torch.Tensor,
    lane_scores: torch.Tensor,
    lane_entry: torch.Tensor,
    entry_scores: torch.Tensor,
    entry_parent: torch.Tensor,
    entry_depth: torch.Tensor,
    entry_tokens: torch.Tensor,
    *,
    start: int,
    depth: int,
    next_lanes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Record every lane's ``K`` children and keep the best ``K`` as new lanes.

    Args:
        child_scores: ``[bs, K * K]`` float32 child log-probabilities, lane-major.
        child_tokens: ``[bs, K * K]`` int64 child tokens.
        lane_scores: ``[bs, K]`` float32 cumulative lane scores, updated in place.
        lane_entry: ``[bs, K]`` int64 candidate id of each lane, updated in place.
        entry_scores: ``[bs, E]`` float32 candidate record; children land at
            ``[start, start + K * K)``, as do ``entry_parent`` (int64),
            ``entry_depth`` (int64) and ``entry_tokens`` (int64).
        start: first candidate id of this step's children.
        depth: depth of this step's children.
        next_lanes: ``(lane_mask, hidden_src, hidden_dst)`` to prepare the next
            drafting step, or ``None`` after the last one. ``lane_mask`` is the
            ``[bs, K]`` int64 lane ancestor masks, updated in place: new lane
            ``r`` gets its parent lane's mask plus bit ``depth * K - K + r``
            (its slot in the lane window, counting from the first
            expanded step); ``hidden_dst[b * K + r] = hidden_src[b * K + parent]``.

    Returns:
        ``[bs, K]`` int64 token of each new lane, best first.
    """
    bs, topk = lane_scores.shape
    lane_tokens = torch.empty((bs, topk), dtype=torch.int64, device=lane_scores.device)
    if bs == 0:
        return lane_tokens
    if next_lanes is None:
        lane_mask, hidden_src, hidden_dst = lane_tokens, lane_tokens, lane_tokens
        hidden = 1
    else:
        lane_mask, hidden_src, hidden_dst = next_lanes
        hidden = hidden_src.shape[1]
    small_tile = topk * topk <= 16 and current_platform().is_ppu
    gather_rows = small_tile and next_lanes is not None and hidden >= 2048
    _draft_tree_expand_kernel[(bs,)](
        child_scores,
        child_tokens,
        lane_scores,
        lane_entry,
        entry_scores,
        entry_parent,
        entry_depth,
        entry_tokens,
        lane_tokens,
        lane_mask,
        hidden_src,
        hidden_dst,
        hidden_src.stride(0),
        hidden_dst.stride(0),
        start,
        depth,
        entry_scores.shape[1],
        (depth - 1) * topk,
        K=topk,
        KK_PAD=max(16, triton.next_power_of_2(topk * topk)),
        PREPARE_NEXT=next_lanes is not None,
        HIDDEN=hidden,
        HBLOCK=1024,
        SMALL_TILE=small_tile,
        GATHER_ROWS=gather_rows,
        num_warps=1 if gather_rows else 4,
    )
    if gather_rows:
        block = 512
        _gather_lane_rows[(bs * topk, triton.cdiv(hidden, block))](
            lane_entry,
            hidden_src,
            hidden_dst,
            hidden_src.stride(0),
            hidden_dst.stride(0),
            start,
            topk,
            hidden,
            block,
        )
    return lane_tokens


def draft_tree_finalize(
    scores: torch.Tensor,
    parent: torch.Tensor,
    depth: torch.Tensor,
    tokens: torch.Tensor,
    root_tokens: torch.Tensor,
    *,
    num_nodes: int,
    max_depth: int,
    rank_bits: int,
    parent_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the best ``num_nodes - 1`` candidates under the root, depth first.

    Args:
        scores: ``[bs, E]`` float32 cumulative log-probability per candidate;
            a child never scores above its parent (``draft_tree_expand``
            guarantees it).
        parent: ``[bs, E]`` int64 parent candidate, ``-1`` under the root; a
            parent precedes its children.
        depth: ``[bs, E]`` int64 candidate depth, 1 under the root.
        tokens: ``[bs, E]`` int64 candidate token.
        root_tokens: ``[bs]`` token of node 0, any stride.
        num_nodes: ``N``, nodes including the root; ``N - 1 <= E``.
        max_depth: deepest candidate depth.
        rank_bits: bits per level of the depth-first key; ``max_depth *
            rank_bits <= 62`` and every sibling rank + 1 fits.
        parent_out: Optional contiguous int32 destination of shape [bs, N].

    Returns:
        ``(tokens, parent)``: ``[bs, N]`` int32 node tokens and parent nodes
        (``-1`` for the root).
    """
    bs, num_entries = scores.shape
    if not 1 <= num_nodes - 1 <= num_entries:
        raise ValueError(f"cannot keep {num_nodes - 1} of {num_entries} candidates")
    if max_depth * rank_bits > 62:
        raise ValueError(f"depth {max_depth} x {rank_bits} bits overflows the key")
    device = scores.device
    out_tokens = torch.empty((bs, num_nodes), dtype=torch.int32, device=device)
    out_parent = parent_out
    if out_parent is None:
        out_parent = torch.empty((bs, num_nodes), dtype=torch.int32, device=device)
    elif (
        out_parent.shape != (bs, num_nodes)
        or out_parent.dtype != torch.int32
        or out_parent.device != device
        or not out_parent.is_contiguous()
    ):
        raise ValueError("Expected contiguous int32 parent destination [bs, nodes]")
    if bs == 0:
        return out_tokens, out_parent
    kept = torch.empty((bs, num_nodes - 1), dtype=torch.int32, device=device)
    warp_order = (
        bs == 1
        and num_nodes == 16
        and num_entries == 68
        and max_depth == 5
        and rank_bits == 6
        and current_platform().is_ppu
    )
    slot = (
        None
        if warp_order
        else torch.empty((bs, num_entries), dtype=torch.int32, device=device)
    )
    block = 64
    _draft_tree_select_kernel[(bs, triton.cdiv(num_entries, block))](
        scores,
        kept,
        slot,
        E=num_entries,
        N=num_nodes,
        BLOCK=block,
        CHUNK=64,
    )
    if warp_order:
        _order_16_kernel[(1,)](
            parent,
            depth,
            tokens,
            root_tokens,
            kept,
            out_tokens,
            out_parent,
            num_warps=1,
        )
        return out_tokens, out_parent
    k_pad = max(16, triton.next_power_of_2(num_nodes - 1))
    sibling = torch.empty((bs, k_pad), dtype=torch.int32, device=device)
    pos = torch.empty_like(sibling)
    _draft_tree_order_kernel[(bs,)](
        parent,
        depth,
        tokens,
        root_tokens,
        kept,
        slot,
        out_tokens,
        out_parent,
        sibling,
        pos,
        root_tokens.stride(0),
        E=num_entries,
        N=num_nodes,
        MAX_DEPTH=max_depth,
        RANK_BITS=rank_bits,
        K_PAD=k_pad,
    )
    return out_tokens, out_parent


@triton.jit(do_not_specialize=["num_inputs", "batch"])
def _append_prompt_kernel(
    history,
    slots,
    ids,
    ends,
    prefix,
    num_inputs,
    batch,
    capacity: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + req).to(tl.int64)
    dst = tl.load(prefix + req).to(tl.int64)
    end = tl.load(ends + req).to(tl.int64)
    start = tl.load(ends + req - 1, req > 0, 0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = (
        (slot < batch)
        & (start + i < end)
        & (start + i < num_inputs)
        & (dst + i < capacity)
    )
    x = tl.load(ids + start + i, ok, 0)
    tl.store(history + slot * capacity + dst + i, x, ok)


@triton.jit(do_not_specialize=["batch"])
def _append_branch_kernel(
    history,
    slots,
    ids,
    output,
    frontier,
    accepted,
    batch,
    capacity: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + req).to(tl.int64)
    length = tl.load(accepted + req)
    start = tl.load(frontier + req).to(tl.int64) - length
    i = tl.arange(0, BLOCK)
    root = tl.load(ids + req * N)
    # The sampler packs verified tokens in path order, including the bonus.
    x = tl.load(output + req * N + i - 1, (i > 0) & (i <= length) & (i <= N), 0)
    live = (slot < batch) & (i <= length) & (start + i >= 0) & (start + i < capacity)
    tl.store(history + slot * capacity + start + i, tl.where(i == 0, root, x), live)


def append_proposal_history(
    history, slots, ids, prefix, chunk_lengths, frontier, accepted, output, nodes
):
    """Append prompt chunks and verified path tokens to their respective slot histories."""
    extends = chunk_lengths.numel()
    decodes = slots.numel() - extends
    prefills = ids.numel() - decodes * nodes
    bound, capacity = history.shape
    if extends:
        ends = chunk_lengths.cumsum(0)
        _append_prompt_kernel[(extends, triton.cdiv(prefills, 512))](
            history, slots, ids, ends, prefix, prefills, bound - 1, capacity, 512
        )
    if decodes:
        _append_branch_kernel[(decodes,)](
            history,
            slots[extends:],
            ids[prefills:],
            output[extends:],
            frontier[extends:],
            accepted[extends:],
            bound - 1,
            capacity,
            nodes,
            triton.next_power_of_2(nodes + 1),
            num_warps=1,
        )


@triton.jit
def _suffix_search(
    history,
    slots,
    frontier,
    tokens,
    best,
    CAP: tl.constexpr,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + req).to(tl.int64)
    last = tl.load(frontier + req).to(tl.int64)
    base = history + slot * CAP
    tile = tl.program_id(1)
    pos = tile * BLOCK + tl.arange(0, BLOCK)
    valid = (pos + N <= last + 1) & (last < CAP)
    first = tl.load(tokens + req * N + 1)
    matches = valid & (tl.load(base + pos + 1, valid, -1) == first)
    length = tl.full((BLOCK,), 0, tl.int32)
    for i in tl.static_range(16):
        tail = tl.load(base + last - i, (last >= i) & (last < CAP), -1)
        prior = tl.load(base + pos - i, valid & (pos >= i), -2)
        matches = matches & (tail == prior)
        length += matches.to(tl.int32)
    # Longest suffix first; break ties in favour of the most recent occurrence.
    key = tl.where(valid, length.to(tl.int64) * CAP + pos, 0)
    tl.store(best + req * CHUNKS + tile, tl.max(key, 0))


@triton.jit
def _extend_copy_branch(
    history,
    slots,
    best,
    tokens,
    parents,
    top_k,
    CAP: tl.constexpr,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    SEARCH: tl.constexpr,
    BLOCK: tl.constexpr,
    MIN_MATCH: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + req).to(tl.int64)
    tile = tl.arange(0, SEARCH)
    key = tl.max(tl.load(best + req * CHUNKS + tile, tile < CHUNKS, 0), 0)
    match = key >= MIN_MATCH * CAP
    if top_k is not None:
        # A Sonic pool can mix greedy and sampled requests. Preserve
        # the existing policy for these rows. A pure greedy tree uses
        # deterministic MTP scores and has no sampling pool.
        match = match & (tl.load(top_k + slot) != 1)
    if match:
        start = history + slot * CAP + key % CAP
        tok = tokens + req * N
        par = parents + req * N
        if (tl.load(tok + 1) == tl.load(start + 1)) & (tl.load(par + 2) == 1):
            # Keep both the continuation and the leading model path. They
            # share a prefix until their first disagreement. Preserve every
            # root sibling, including the ones behind a discarded subtree.
            j = tl.arange(0, BLOCK)
            p = tl.load(par + j, j < N, -1)
            old = tl.load(tok + j, j < N, 0)
            copied = tl.load(start + j, j < N, 0)
            leading = tl.cumsum(((j >= 2) & (p != j - 1)).to(tl.int32), 0) == 0
            split = tl.min(tl.where((j >= 2) & leading & (old != copied), j, N), 0)
            alt = leading & (j >= split)
            keep = (j < N) & ((p == 0) | alt) & (j > 1)
            end = N - tl.sum(keep.to(tl.int32), 0)
            dest = end + tl.cumsum(keep.to(tl.int32), 0) - 1
            up = tl.where(p == 0, 0, tl.where(j == split, j - 1, dest - 1))
            tl.debug_barrier()
            tl.store(tok + dest, old, keep)
            tl.store(par + dest, up, keep)
            tl.store(tok + j, copied, (j >= 2) & (j < end))
            tl.store(par + j, j - 1, (j >= 2) & (j < end))


def extend_copy_branch(history, slots, frontier, tokens, parents, top_k, min_match):
    """Fork a verified-history continuation, passing top_k=None for a greedy tree."""
    bs, nodes = tokens.shape
    cap = history.shape[1]
    chunks = triton.cdiv(cap, 512)
    best = history.new_empty((bs, chunks), dtype=torch.int64)
    _suffix_search[(bs, chunks)](
        history, slots, frontier, tokens, best, cap, nodes, chunks, 512, num_warps=4
    )
    _extend_copy_branch[(bs,)](
        history,
        slots,
        best,
        tokens,
        parents,
        top_k,
        cap,
        nodes,
        chunks,
        triton.next_power_of_2(chunks),
        triton.next_power_of_2(nodes),
        min_match,
        num_warps=1,
    )
