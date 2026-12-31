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

"""Sonic draft proposals and per-depth budgets for PPU tree sampling."""

from __future__ import annotations

from tokenspeed_kernel_ppu._triton import tl, triton
from torch import Tensor


@triton.jit(do_not_specialize=["step"])
def _sonic_propose_kernel(
    scores,
    ids,
    slots,
    frontier,
    seeds,
    temperatures,
    top_k,
    top_p,
    result,
    tokens,
    step,
    LANES: tl.constexpr,
    BEAM: tl.constexpr,
    POOL: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SHARED_ALTERNATIVES: tl.constexpr,
    NOISE_STRIDE: tl.constexpr,
    philox_gumbel: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // LANES
    slot = tl.load(slots + req).to(tl.int64)
    temperature = tl.load(temperatures + slot).to(tl.float32)
    greedy = (tl.load(top_k + slot) == 1) | (temperature <= 0.0)
    seed = tl.load(seeds + slot).to(tl.int64)
    # Sonic's decode offset is the committed length plus the new root.
    offset = tl.load(frontier + req).to(tl.int64) + 1
    lo, hi, _, _ = tl.randint4x(seed, offset * NOISE_STRIDE + step)
    key = (hi.to(tl.int64) << 32) | lo.to(tl.int64)
    idx = tl.arange(0, BLOCK)
    pos = row * POOL + idx
    tok = tl.load(ids + pos, idx < POOL, 0).to(tl.int32)
    score = tl.load(scores + pos, idx < POOL, float("-inf"))
    noise = philox_gumbel(key, tok)
    scaled = score / tl.where(greedy, 1.0, temperature)
    # Apply the nucleus rule within the draft shortlist only. Reserve the
    # remaining lanes for likely alternatives when the target disagrees.
    limit = tl.load(top_k + slot)
    active = (idx < POOL) & ((limit <= 0) | (idx < limit))
    weight = tl.where(active, tl.exp(scaled - tl.max(scaled, 0)), 0.0)
    before = tl.cumsum(weight, 0) - weight
    prob = tl.load(top_p + slot)
    nucleus = active & (
        (idx == 0) | (prob >= 1.0) | (before < prob * tl.sum(weight, 0))
    )
    noisy = scaled - noise
    floor = tl.min(tl.where(nucleus, noisy, float("inf")), 0)
    alternative = floor - 1.0 + (scaled - tl.max(scaled, 0))
    if SHARED_ALTERNATIVES:
        # The target's nucleus can include a token outside this shortlist's
        # nucleus. Rank those alternatives with the same depth's noise, but
        # leave the first choice strictly inside the draft nucleus.
        peak = tl.max(tl.where(nucleus, noisy, float("-inf")), 0)
        alternative = tl.where(
            active & ((limit <= 0) | (limit >= POOL)),
            tl.minimum(peak, noisy) - 0.5,
            alternative,
        )
    value = tl.where(greedy, score, tl.where(nucleus, noisy, alternative) * 1.5)
    # Only proposal priorities. The target still samples its own filtered logits.
    m = tl.max(value, 0)
    normalizer = m + tl.log(tl.sum(tl.exp(value - m), 0))
    live = idx < POOL
    for k in tl.static_range(K):
        best = tl.max(tl.where(live, value, float("-inf")), 0)
        match = live & (best == value)
        winner = tl.min(tl.where(match, idx, BLOCK), 0)
        winner = tl.where(winner < BLOCK, winner, tl.min(tl.where(live, idx, BLOCK), 0))
        token = tl.sum(tl.where(idx == winner, tok, 0), 0)
        # Some matrix kernels are faster with an extra physical lane. Its
        # descendants may never compete with those of a retained parent.
        priority = tl.where(row % LANES < BEAM, best - normalizer, float("-inf"))
        tl.store(result + row * K + k, tl.where(greedy, best, priority))
        tl.store(tokens + row * K + k, token)
        live = live & (idx != winner)


def tree_proposal(
    scores,
    ids,
    slots,
    frontier,
    pools,
    step: int,
    k: int,
    beam: int,
    *,
    shared_alternatives: bool,
    noise_stride: int,
    philox_gumbel,
):
    """Rank a draft shortlist against Sonic's position-keyed draws."""
    if shared_alternatives and (
        slots.numel() != 1
        or k != 4
        or scores.shape[1] != 4
        or not 0 <= step < 5
        or beam != (3 if step else 1)
    ):
        raise ValueError("Expected a single PPU TP8 5/4/16 tree with proposal pool 4")
    rows, pool = scores.shape
    lanes = k if step else 1
    if not (
        rows == slots.numel() * lanes
        and ids.shape == scores.shape
        and all(x.is_contiguous() for x in (scores, ids, slots, frontier))
    ):
        raise ValueError("Invalid tree proposal layout")
    result = scores.new_empty((rows, k))
    tokens = ids.new_empty((rows, k))
    _sonic_propose_kernel[(rows,)](
        scores,
        ids,
        slots,
        frontier,
        pools.seed,
        pools.temperature,
        pools.top_k,
        pools.top_p,
        result,
        tokens,
        step,
        lanes,
        beam,
        pool,
        k,
        max(16, triton.next_power_of_2(pool)),
        shared_alternatives,
        noise_stride,
        philox_gumbel,
        num_warps=1,
    )
    return result, tokens


@triton.jit
def _tree_depth_priority_kernel(
    scores,
    slots,
    top_k,
    BUDGET: tl.constexpr,
    STEPS: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1)
    base = req * E + tl.where(d == 0, 0, K + (d - 1) * K * K)
    i = tl.arange(0, BLOCK)
    valid = i < tl.where(d == 0, K, K * K)
    score = tl.load(scores + base + i, valid, float("-inf"))
    score = tl.where(score == score, score, float("-inf"))
    better = (score[None, :] > score[:, None]) | (
        (score[None, :] == score[:, None]) & (i[None, :] < i[:, None])
    )
    rank = tl.sum((better & valid[None, :]).to(tl.int32), 1)
    # Seed lanes use input order (already sorted by tree_proposal). Later
    # expansions explicitly sort by score, with ties to the lower candidate.
    # Mirror that distinction even for padded rows and invalid scores.
    rank = tl.where(d == 0, i, rank)
    lanes = BUDGET // STEPS + (d >= STEPS - BUDGET % STEPS).to(tl.int32)
    priority = tl.where(rank < lanes, -d * K - rank, -E - rank)
    slot = tl.load(slots + req).to(tl.int64)
    tl.store(scores + base + i, priority, valid & (tl.load(top_k + slot) != 1))


def prioritize_tree_lanes(
    scores: Tensor, slots: Tensor, top_k: Tensor, budget: int, k: int, steps: int
) -> None:
    """Set fixed depth budgets in-place so future draws cannot prune an earlier lane."""
    _tree_depth_priority_kernel[(scores.shape[0], steps)](
        scores,
        slots,
        top_k,
        budget,
        steps,
        scores.shape[1],
        k,
        max(16, triton.next_power_of_2(k * k)),
        num_warps=1,
    )
