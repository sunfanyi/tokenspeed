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

"""Top-``k`` log-probabilities of every row of a logits matrix.

Equivalent to ``torch.topk(torch.log_softmax(logits.float(), -1), k)`` for
small ``k`` without materialising the float log-softmax. Each row's
vocabulary is split across programs: every split streams its slice once,
keeping an online log-sum-exp and a running top-``k``; a second pass merges
the splits. Draft-tree expansion calls this once per drafting step.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

__all__ = ["logprob_topk", "logprob_topk_partials", "merge_logprob_topk"]

# Vocabulary per split: enough splits to fill the GPU at small row counts.
_SPLIT_VOCAB = 8192


@triton.jit
def _top4_bf16_value(order):
    bits = tl.where(order >= 0x8000, order ^ 0x8000, order ^ 0xFFFF)
    return (bits << 16).to(tl.float32, bitcast=True)


@triton.jit
def _top4_bf16_split(
    logits,
    records,
    stride_row,
    columns,
    vocab_start,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    local = tl.arange(0, BLOCK)
    col = split * BLOCK + local
    valid = col < columns
    x = tl.load(logits + row.to(tl.int64) * stride_row + col, valid, float("-inf"))
    # BF16 order above, reversed local column below. Canonicalize both
    # zeros so that the lowest token id also wins a tie between +0 and -0.
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    bits = tl.where(bits == 0x8000, 0, bits)
    order = tl.where(bits >= 0x8000, bits ^ 0xFFFF, bits ^ 0x8000)
    keys = tl.where(valid, (order << 15) | (0x7FFF - local), -1)
    record = records + (row * SPLITS + split) * 6
    # Each key occurs once. No second reduction to find its column, and
    # no sorting the temporary winners or finding a slot to evict.
    first = tl.max(keys, 0)
    tl.store(record, first)
    peak = tl.where(first >= 0, _top4_bf16_value(first >> 15), 0.0)
    shift = tl.where(peak == float("-inf"), 0.0, peak)
    mass = tl.sum(tl.exp(x.to(tl.float32) - shift), 0)
    keys = tl.where(keys == first, -1, keys)
    for j in tl.static_range(1, 4):
        best = tl.max(keys, 0)
        tl.store(record + j, best)
        keys = tl.where(keys == best, -1, keys)
    tl.store(record + 4, vocab_start + split * BLOCK)
    tl.store(record + 5, mass.to(tl.int32, bitcast=True))


@triton.jit
def _top4_bf16_merge(
    records,
    scores,
    ids,
    stride_rank,
    stride_row,
    SPLITS: tl.constexpr,
    COUNT: tl.constexpr,
    PAD: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, PAD)
    base = records + row * stride_row
    ptr = base + idx // SPLITS * stride_rank + idx % SPLITS * 6
    first = tl.load(ptr, idx < COUNT, -1)
    maximum = tl.where(first >= 0, _top4_bf16_value(first >> 15), float("-inf"))
    mass = tl.load(ptr + 5, idx < COUNT, 0).to(tl.float32, bitcast=True)
    peak = tl.max(maximum, 0)
    shift = tl.where(maximum == float("-inf"), peak, maximum)
    lse = peak + tl.log(tl.sum(mass * tl.exp(shift - peak), 0))

    candidate = tl.arange(0, PAD * 4)
    block = candidate // 4
    addr = base + block // SPLITS * stride_rank + block % SPLITS * 6
    key = tl.load(addr + candidate % 4, block < COUNT, -1)
    start = tl.load(addr + 4, block < COUNT, 0)
    token = start + (0x7FFF - (key & 0x7FFF))
    # Local keys from different shards are incomparable on ties. Include
    # the global token id even if the gather returns ranks in another order.
    order = key >> 15
    for j in tl.static_range(4):
        high = tl.max(order, 0)
        winner = tl.min(tl.where(order == high, token, 0x7FFFFFFF), 0)
        tl.store(scores + row * 4 + j, _top4_bf16_value(high) - lse)
        tl.store(ids + row * 4 + j, winner)
        order = tl.where(token == winner, -1, order)


def _bf16_top4_partials(logits, columns, vocab_start, block, num_warps):
    rows, vocab = logits.shape
    splits = triton.cdiv(vocab, block)
    # Three int64 transport words per block distinguish these records from
    # the generic FP32 layout and keep the exchange aligned for the TP gather.
    parts = torch.empty((rows, splits * 3), device=logits.device, dtype=torch.int64)
    _top4_bf16_split[(rows, splits)](
        logits,
        parts.view(torch.int32),
        logits.stride(0),
        columns,
        vocab_start,
        SPLITS=splits,
        BLOCK=block,
        num_warps=num_warps,
    )
    return parts


@triton.jit
def _logprob_topk_split_kernel(
    logits_ptr,
    part_v_ptr,  # [rows, SPLITS, K_PAD] float32 split top-k logits (-inf padded)
    part_i_ptr,  # [rows, SPLITS, K_PAD] int64
    part_m_ptr,  # [rows, SPLITS] float32 split max
    part_s_ptr,  # [rows, SPLITS] float32 split sum of exp(x - max)
    stride_row,
    vocab,
    split_len,
    SPLITS: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    PACKED: tl.constexpr = False,
    vocab_start=0,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    slots = tl.arange(0, K_PAD)
    # Padding slots hold +inf so the running minimum never picks them.
    best_v = tl.where(slots < K, float("-inf"), float("inf"))
    best_i = tl.zeros([K_PAD], dtype=tl.int64)
    run_max = float("-inf")
    run_sum = 0.0
    lo = split * split_len
    hi = tl.minimum(lo + split_len, vocab)
    for start in range(lo, hi, BLOCK):
        cols = start + offs
        x = tl.load(
            logits_ptr + row.to(tl.int64) * stride_row + cols,
            mask=cols < hi,
            other=float("-inf"),
        ).to(tl.float32)
        new_max = tl.maximum(run_max, tl.max(x, axis=0))
        safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
        run_sum = run_sum * tl.exp(run_max - safe_max) + tl.sum(
            tl.exp(x - safe_max), axis=0
        )
        run_max = new_max
        for _ in tl.static_range(K):
            top = tl.max(x, axis=0)
            kth = tl.min(best_v, axis=0)
            take = top > kth
            col = tl.min(tl.where(x == top, cols, vocab), axis=0)
            replaceable = best_v == kth
            if PACKED:
                # Shard boundaries can cut a tie in different places. Keep
                # the lowest global ids among logits tied at the cutoff.
                last_id = tl.max(tl.where(replaceable, best_i, -1), axis=0)
                replaceable = replaceable & (best_i == last_id)
            slot = tl.min(tl.where(replaceable, slots, K_PAD), axis=0)
            hit = (slots == slot) & take
            best_v = tl.where(hit, top, best_v)
            best_i = tl.where(hit, col.to(tl.int64), best_i)
            x = tl.where(cols == col, float("-inf"), x)
    part = row * SPLITS + split
    if PACKED:
        # The candidate ids travel as raw int32 words alongside fp32
        # values. The whole block can be exchanged in one collective.
        record = part_v_ptr + part * (2 * K_PAD + 2)
        tl.store(record + slots, tl.where(slots < K, best_v, float("-inf")))
        tl.store(
            (record + K_PAD).to(tl.pointer_type(tl.int32)) + slots,
            (best_i + vocab_start).to(tl.int32),
        )
        tl.store(record + 2 * K_PAD, run_max)
        tl.store(record + 2 * K_PAD + 1, run_sum)
    else:
        tl.store(
            part_v_ptr + part * K_PAD + slots,
            tl.where(slots < K, best_v, float("-inf")),
        )
        tl.store(part_i_ptr + part * K_PAD + slots, best_i)
        tl.store(part_m_ptr + part, run_max)
        tl.store(part_s_ptr + part, run_sum)


@triton.jit
def _logprob_topk_merge_kernel(
    part_v_ptr,
    part_i_ptr,
    part_m_ptr,
    part_s_ptr,
    scores_ptr,
    ids_ptr,
    SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    PACKED: tl.constexpr = False,
    RANKS: tl.constexpr = 1,
    stride_rank=0,
    stride_row=0,
):
    row = tl.program_id(0)
    splits = tl.arange(0, SPLITS_PAD)
    split_ok = splits < RANKS * SPLITS
    if PACKED:
        width: tl.constexpr = 2 * K_PAD + 2
        base = part_v_ptr + row * stride_row
        part = base + splits // SPLITS * stride_rank + splits % SPLITS * width
        m = tl.load(part + 2 * K_PAD, mask=split_ok, other=float("-inf"))
        s = tl.load(part + 2 * K_PAD + 1, mask=split_ok, other=0.0)
    else:
        m = tl.load(
            part_m_ptr + row * SPLITS + splits, mask=split_ok, other=float("-inf")
        )
        s = tl.load(part_s_ptr + row * SPLITS + splits, mask=split_ok, other=0.0)
    top_m = tl.max(m, axis=0)
    safe_m = tl.where(m == float("-inf"), top_m, m)
    lse = top_m + tl.log(tl.sum(s * tl.exp(safe_m - top_m), axis=0))

    cand = tl.arange(0, SPLITS_PAD * K_PAD)
    split = cand // K_PAD
    cand_ok = split < RANKS * SPLITS
    if PACKED:
        entry = (
            base + split // SPLITS * stride_rank + split % SPLITS * width + cand % K_PAD
        )
        v = tl.load(entry, mask=cand_ok, other=float("-inf"))
        ids = tl.load(
            (entry + K_PAD).to(tl.pointer_type(tl.int32)), mask=cand_ok, other=0
        )
    else:
        v = tl.load(
            part_v_ptr + row * SPLITS * K_PAD + cand, mask=cand_ok, other=float("-inf")
        )
        ids = tl.load(part_i_ptr + row * SPLITS * K_PAD + cand, mask=cand_ok, other=0)
    # Best first; ties go to the lower candidate slot.
    for j in tl.static_range(K):
        top = tl.max(v, axis=0)
        winner = v == top
        if PACKED:
            first_id = tl.min(tl.where(winner, ids, 0x7FFFFFFF), axis=0)
            winner = winner & (ids == first_id)
        pick = tl.min(tl.where(winner, cand, SPLITS_PAD * K_PAD), axis=0)
        tl.store(scores_ptr + row * K + j, top - lse)
        tl.store(ids_ptr + row * K + j, tl.sum(tl.where(cand == pick, ids, 0), axis=0))
        v = tl.where(cand == pick, float("-inf"), v)


def logprob_topk(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``k`` log-probabilities per row, best first.

    Args:
        logits: ``[rows, vocab]`` logits with unit stride along the vocabulary.
        k: entries to keep per row, at most 16.

    Returns:
        ``(scores, ids)``: ``[rows, k]`` float32 log-probabilities and int64
        vocabulary ids, sorted by descending score.
    """
    if not 1 <= k <= 16:
        raise ValueError(f"logprob_topk keeps 1..16 entries, got {k}")
    if logits.stride(-1) != 1:
        raise ValueError("logprob_topk needs unit stride along the vocabulary")
    rows, vocab = logits.shape
    scores = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, k), dtype=torch.int64, device=logits.device)
    if rows == 0:
        return scores, ids
    splits = triton.cdiv(vocab, _SPLIT_VOCAB)
    k_pad = max(2, triton.next_power_of_2(k))
    part_v = torch.empty(
        (rows, splits, k_pad), dtype=torch.float32, device=logits.device
    )
    part_i = torch.empty((rows, splits, k_pad), dtype=torch.int64, device=logits.device)
    part_m = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
    part_s = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
    _logprob_topk_split_kernel[(rows, splits)](
        logits,
        part_v,
        part_i,
        part_m,
        part_s,
        logits.stride(0),
        vocab,
        _SPLIT_VOCAB,
        SPLITS=splits,
        K=k,
        K_PAD=k_pad,
        BLOCK=min(4096, triton.next_power_of_2(vocab)),
        num_warps=8,
    )
    _logprob_topk_merge_kernel[(rows,)](
        part_v,
        part_i,
        part_m,
        part_s,
        scores,
        ids,
        SPLITS=splits,
        SPLITS_PAD=triton.next_power_of_2(splits),
        K=k,
        K_PAD=k_pad,
    )
    return scores, ids


def logprob_topk_partials(
    logits: torch.Tensor, k: int, *, columns: int, vocab_start: int = 0
) -> torch.Tensor:
    """Top candidates and normalization statistics per vocabulary block.

    Every rank emits the same number of blocks including final-shard padding;
    only `columns` real tokens take part in the reduction.
    """
    if not 1 <= k <= 16:
        raise ValueError(f"logprob_topk keeps 1..16 entries, got {k}")
    if logits.stride(-1) != 1:
        raise ValueError("logprob_topk needs unit stride along the vocabulary")
    rows, vocab = logits.shape
    if (
        k == 4
        and logits.dtype == torch.bfloat16
        and 1 <= rows <= 4
        and vocab >= _SPLIT_VOCAB
        and current_platform().is_ppu
    ):
        # A 31,040-token shard benefits from extra blocks with four lanes,
        # while a single row is faster with the smaller all-gather payload.
        block = 4096 if rows == 4 else _SPLIT_VOCAB
        return _bf16_top4_partials(logits, columns, vocab_start, block, 8)
    splits = triton.cdiv(vocab, _SPLIT_VOCAB)
    k_pad = max(2, triton.next_power_of_2(k))
    parts = torch.empty(
        (rows, splits * (2 * k_pad + 2)), device=logits.device, dtype=torch.float32
    )
    if rows:
        _logprob_topk_split_kernel[(rows, splits)](
            logits,
            parts,
            None,
            None,
            None,
            logits.stride(0),
            columns,
            _SPLIT_VOCAB,
            SPLITS=splits,
            K=k,
            K_PAD=k_pad,
            BLOCK=min(4096, triton.next_power_of_2(vocab)),
            PACKED=True,
            vocab_start=vocab_start,
            num_warps=8,
        )
    return parts


def merge_logprob_topk(
    parts: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge gathered rank-major block summaries into globally normalized candidates."""
    num_ranks, rows, width = parts.shape
    if parts.dtype == torch.int64:
        if k != 4 or width % 3:
            raise ValueError("Packed BF16 records require four candidates per block")
        splits = width // 3
        words = parts.view(torch.int32)
        scores = torch.empty((rows, k), device=parts.device, dtype=torch.float32)
        ids = torch.empty((rows, k), device=parts.device, dtype=torch.int64)
        _top4_bf16_merge[(rows,)](
            words,
            scores,
            ids,
            words.stride(0),
            words.stride(1),
            SPLITS=splits,
            COUNT=num_ranks * splits,
            PAD=triton.next_power_of_2(num_ranks * splits),
            num_warps=1,
        )
        return scores, ids
    k_pad = max(2, triton.next_power_of_2(k))
    splits = width // (2 * k_pad + 2)
    scores = parts.new_empty((rows, k))
    ids = torch.empty((rows, k), device=parts.device, dtype=torch.int64)
    if rows:
        _logprob_topk_merge_kernel[(rows,)](
            parts,
            None,
            None,
            None,
            scores,
            ids,
            PACKED=True,
            RANKS=num_ranks,
            stride_rank=parts.stride(0),
            stride_row=parts.stride(1),
            SPLITS=splits,
            SPLITS_PAD=triton.next_power_of_2(num_ranks * splits),
            K=k,
            K_PAD=k_pad,
        )
    return scores, ids
