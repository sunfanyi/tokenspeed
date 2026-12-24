# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

"""Vocabulary-parallel Gumbel-Max and full-vocabulary nucleus membership.

The sampler provides collectives. The random counter uses the global token
ID, never the local column. All draws use the same offsets and retry budget
as the complete-row Triton route, including its final argmax fallback.
"""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.common import TOP_K_DISABLED
from tokenspeed_kernel.ops.sampling.triton.topp import _TOP_P_REPAIR_NUM_ATTEMPTS
from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (
    argmax_key,
    argmax_key_index,
)

_BLOCK = 1024


@triton.jit(do_not_specialize=["count"])
def _pack(
    slots,
    temperatures,
    top_ps,
    seeds,
    offsets,
    top_ks,
    out,
    count,
    TOP_K_DISABLED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    idx = tl.load(slots + i, valid, 0)
    tl.store(out + i * 4, tl.load(seeds + idx), valid)
    tl.store(out + i * 4 + 1, tl.load(offsets + idx), valid)
    temp = tl.load(temperatures + idx)
    p = tl.load(top_ps + idx)
    # A positive top-p can round to zero in the FP32 pool. Reserve -1 for finite K.
    if top_ks is not None:
        p = tl.where(tl.load(top_ks + idx) == TOP_K_DISABLED, p, -1.0)
    tl.store(out + i * 4 + 2, temp.to(tl.int32, bitcast=True), valid)
    tl.store(out + i * 4 + 3, p.to(tl.int32, bitcast=True), valid)


def pack_draws(slots, temperatures, top_ps, seeds, offsets, top_ks):
    """One descriptor per request. Keep the seed and position at full width."""
    out = slots.new_empty((slots.numel(), 4), dtype=torch.int64)
    _pack[(triton.cdiv(slots.numel(), 128),)](
        slots,
        temperatures,
        top_ps,
        seeds,
        offsets,
        top_ks,
        out,
        slots.numel(),
        TOP_K_DISABLED,
        128,
    )
    return out


@triton.jit
def _temperature(meta, row):
    bits = tl.load(meta + row * 4 + 2).to(tl.int32)
    return tl.maximum(bits.to(tl.float32, bitcast=True), 1.0e-20)


@triton.jit
def _pick(scores, ids):
    best = tl.max(scores, 0)
    index = tl.min(tl.where(scores == best, ids, 2147483647), 0)
    return best, index


@triton.jit
def _draw(
    logits,
    meta,
    pending,
    out,
    stride: tl.constexpr,
    start: tl.constexpr,
    size: tl.constexpr,
    MIXED: tl.constexpr,
    FIRST: tl.constexpr,
    ATTEMPTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    if FIRST > 0:
        if tl.load(pending + row) != -1:
            return
    elif MIXED:
        if tl.load(meta + row * 4 + 3).to(tl.int32) < 0:
            return
    seed = tl.load(meta + row * 4)
    pos = tl.load(meta + row * 4 + 1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    ids = cols + start
    mask = cols < size
    v = tl.load(logits + row * stride + cols, mask, -float("inf")).to(tl.float32)
    v = v / _temperature(meta, row)
    base = row * tl.num_programs(1) + block
    for j in tl.static_range(ATTEMPTS):
        u = tl.maximum(tl.rand(tl.randint(seed, pos + FIRST + j), ids), 1.0e-7)
        scores = tl.where(mask, v + (-tl.log(-tl.log(u))), -float("inf"))
        score, token = _pick(scores, ids)
        if ATTEMPTS == 1:
            tl.store(out + base, argmax_key(score, token.to(tl.int64)))
        else:
            # The unperturbed value is the boundary for this proposal.
            value = tl.max(tl.where(ids == token, v, -float("inf")), 0)
            dst = out + (base * (ATTEMPTS + 1) + j) * 3
            tl.store(dst, score)
            tl.store(dst + 1, token)
            tl.store(dst + 2, value)
    if ATTEMPTS > 1:
        peak, winner = _pick(v, ids)
        dst = out + (base * (ATTEMPTS + 1) + ATTEMPTS) * 3
        tl.store(dst, peak)
        tl.store(dst + 1, winner)
        tl.store(dst + 2, peak)


@triton.jit(do_not_specialize=["stride"])
def _merge(
    src,
    out,
    pending,
    stride,
    ROW_MAJOR: tl.constexpr,
    COUNT: tl.constexpr,
    PAD: tl.constexpr,
    ATTEMPTS: tl.constexpr,
    RETRY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if RETRY:
        if tl.load(pending + row) != -1:
            return
    j = tl.program_id(1)
    i = tl.arange(0, PAD)
    # Local proposals are row-major, gathered proposals are rank-major.
    if ROW_MAJOR:
        index = row * COUNT + i
    else:
        index = i.to(tl.int64) * stride + row
    ptr = src + (index * (ATTEMPTS + 1) + j) * 3
    scores = tl.load(ptr, i < COUNT, -float("inf"))
    ids = tl.load(ptr + 1, i < COUNT, 0.0).to(tl.int32)
    ids = tl.where(i < COUNT, ids, 2147483647)
    vals = tl.load(ptr + 2, i < COUNT, -float("inf"))
    best, token = _pick(scores, ids)
    value = tl.max(tl.where((i < COUNT) & (ids == token), vals, -float("inf")), 0)
    dst = out + (row * (ATTEMPTS + 1) + j) * 3
    tl.store(dst, best)
    tl.store(dst + 1, token)
    tl.store(dst + 2, value)


@triton.jit
def _mass(
    logits,
    meta,
    winners,
    pending,
    partial,
    stride: tl.constexpr,
    start: tl.constexpr,
    size: tl.constexpr,
    ATTEMPTS: tl.constexpr,
    RETRY: tl.constexpr,
    MIXED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    if RETRY:
        if tl.load(pending + row) != -1:
            return
    elif MIXED:
        if tl.load(meta + row * 4 + 3).to(tl.int32) < 0:
            return
    cols = block * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(logits + row * stride + cols, cols < size, -float("inf")).to(
        tl.float32
    )
    vals = vals / _temperature(meta, row)
    ptr = winners + row * (ATTEMPTS + 1) * 3
    peak = tl.load(ptr + 3 * ATTEMPTS)
    prob = tl.exp(vals - peak)
    dst = partial + (row * tl.num_programs(1) + block) * (ATTEMPTS + 1)
    for j in tl.static_range(ATTEMPTS):
        threshold = tl.load(ptr + j * 3 + 2)
        token = tl.load(ptr + j * 3 + 1).to(tl.int32)
        before = (vals > threshold) | ((vals == threshold) & (cols + start < token))
        tl.store(dst + j, tl.sum(tl.where(before, prob, 0.0), 0))
    tl.store(dst + ATTEMPTS, tl.sum(prob, 0))


@triton.jit(do_not_specialize=["rows"])
def _accept(
    meta,
    winners,
    masses,
    tokens,
    rows,
    ATTEMPTS: tl.constexpr,
    RETRY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    if RETRY:
        mask = mask & (tl.load(tokens + row, mask, 0) == -1)
    top_p = (
        tl.load(meta + row * 4 + 3, mask, 0).to(tl.int32).to(tl.float32, bitcast=True)
    )
    ptr = winners + row * (ATTEMPTS + 1) * 3
    p = masses + row * (ATTEMPTS + 1)
    target = top_p * tl.load(p + ATTEMPTS, mask, 0)
    token = (
        tl.load(ptr + ATTEMPTS * 3 + 1, mask, 0).to(tl.int32)
        if RETRY
        else tl.full((BLOCK,), -1, tl.int32)
    )
    for j in tl.static_range(ATTEMPTS - 1, -1, -1):
        take = (top_p >= 1.0) | (tl.load(p + j, mask, 0) < target)
        token = tl.where(take, tl.load(ptr + j * 3 + 1, mask, 0).to(tl.int32), token)
    tl.store(tokens + row, tl.where(top_p < 0.0, -2, token), mask)


def distributed_draw(
    logits, meta, start, *, nucleus, mixed, reduce_max, gather, reduce_sum
):
    """Draw one token per global row, in the same order on every rank."""
    rows, size = logits.shape
    blocks = triton.cdiv(size, _BLOCK)
    tokens = logits.new_empty(rows, dtype=torch.int32)
    layout = (logits.stride(0), start, size)
    if not nucleus:
        keys = logits.new_empty((rows, blocks), dtype=torch.int64)
        _draw[(rows, blocks)](logits, meta, tokens, keys, *layout, False, 0, 1, _BLOCK)
        return argmax_key_index(reduce_max(keys.amax(dim=1)), out=tokens)

    # Two draws cover most high-p rows. All ranks launch identical repair
    # collectives, but only unresolved rows read the vocabulary again.
    for first, attempts in ((0, 2), (2, _TOP_P_REPAIR_NUM_ATTEMPTS - 2)):
        retry = first != 0
        init = logits.new_zeros if mixed and not retry else logits.new_empty
        partial = init((rows, blocks, attempts + 1, 3), dtype=torch.float32)
        _draw[(rows, blocks)](
            logits, meta, tokens, partial, *layout, mixed, first, attempts, _BLOCK
        )
        # Skipped rows still participate in the fixed-size graph collectives.
        allocate = partial.new_zeros if retry else partial.new_empty
        local = allocate((rows, attempts + 1, 3))
        _merge[(rows, attempts + 1)](
            partial,
            local,
            tokens,
            1,
            True,
            blocks,
            triton.next_power_of_2(blocks),
            attempts,
            retry,
        )
        peers = gather(local)
        winners = torch.empty_like(local)
        ranks = peers.shape[0]
        _merge[(rows, attempts + 1)](
            peers,
            winners,
            tokens,
            rows,
            False,
            ranks,
            triton.next_power_of_2(ranks),
            attempts,
            retry,
        )
        init_mass = partial.new_zeros if mixed or retry else partial.new_empty
        mass = init_mass((rows, blocks, attempts + 1))
        _mass[(rows, blocks)](
            logits, meta, winners, tokens, mass, *layout, attempts, retry, mixed, _BLOCK
        )
        _accept[(triton.cdiv(rows, 128),)](
            meta,
            winners,
            reduce_sum(mass.sum(1)),
            tokens,
            rows,
            attempts,
            retry,
            128,
        )
    return tokens
