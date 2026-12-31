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

"""Small draft tree expansion and TP8 proposal planning on PPU."""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


class TreeDraftPlan(NamedTuple):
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


def tp8_tree_plan(valid, slots, accepted, output) -> TreeDraftPlan:
    """Prepare one TP8 tree from its packed verifier output."""
    if (
        slots.numel() != 1
        or accepted.numel() != 1
        or output.numel() != 16
        or not output.is_contiguous()
    ):
        raise ValueError("Expected one packed TP8 16-node tree")
    plan = TreeDraftPlan(
        valid.new_empty((1,), dtype=torch.int32),
        valid.new_empty((1,), dtype=torch.int64),
        valid.new_empty((1, 16), dtype=torch.int32),
        valid.new_empty((4, 4), dtype=torch.int64),
        valid.new_empty((4,), dtype=torch.int32),
    )
    _tp8_tree_plan[(1,)](
        valid,
        slots,
        accepted,
        output,
        *plan,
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


def tp8_finalize_tree(
    scores, parent, depth, tokens, root_tokens, out_parent
) -> torch.Tensor:
    """Order one 5/4/16 tree directly in the next round's parent buffer."""
    if scores.shape != (1, 68) or out_parent.shape != (1, 16):
        raise ValueError("Expected one TP8 tree with 68 candidates and 16 nodes")
    out_tokens = torch.empty_like(out_parent)
    kept = scores.new_empty((1, 15), dtype=torch.int32)
    _draft_tree_select_kernel[(1, 2)](scores, kept, E=68, N=16, BLOCK=64, CHUNK=64)
    _order_16_kernel[(1,)](
        parent, depth, tokens, root_tokens, kept, out_tokens, out_parent, num_warps=1
    )
    return out_tokens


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
    # All K² children fit in one warp. Reuse their scores instead of
    # reloading the mutable parent scores for every comparison.
    better = (score[None, :] > score[:, None]) | (
        (score[None, :] == score[:, None]) & (idx[None, :] < idx[:, None])
    )
    rank = tl.sum((better & ok[None, :]).to(tl.int32), axis=1)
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


def expand_small_tree(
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
    """Rank the children of up to four draft lanes in one tile."""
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
    gather_rows = next_lanes is not None and hidden >= 2048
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
        KK_PAD=16,
        PREPARE_NEXT=next_lanes is not None,
        HIDDEN=hidden,
        HBLOCK=1024,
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
