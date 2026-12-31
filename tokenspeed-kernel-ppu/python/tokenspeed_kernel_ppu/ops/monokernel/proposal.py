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

"""Flash Next TP8 proposal kernels for one vocabulary-sharded row."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.monokernel._candidates import (
    draw_candidates,
    merge_keys,
    publish_keys,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS


@triton.jit
def _pick_or_offset(
    X,
    Picks,
    Slots,
    TopK,
    Frontier,
    Offsets,
    First,
    Step,
    SPEC_N: tl.constexpr,
    SALT: tl.constexpr,
    shard_topk: tl.constexpr,
):
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        # Same shape as vocab_shard_topk(x, 32, ...): 16 chunks x 1940.
        shard_topk(
            X,
            Picks,
            None,
            None,
            None,
            31040,
            1024,
            0,
            0,
            0,
            31040,
            1940,
            1.0,
            1.0,
            1.0,
            First,
            0,
            32,
            32,
            2048,
            False,
            0,
            False,
            False,
            SKIP_NAN=False,
        )
    else:
        if tl.program_id(1) == 0:
            offset = tl.load(Frontier + slot).to(tl.int64) * SPEC_N + SALT + Step
            tl.store(Offsets + slot, offset)


@triton.jit
def _dense_stats(
    X, Slots, Temp, Seed, Offsets, Packet, First, draft_stats: tl.constexpr
):
    # Both pick kernels store the salted per-step counter before this launch.
    draft_stats(
        X,
        Slots,
        Temp,
        Seed,
        Offsets,
        Packet,
        31040,
        128,
        31040,
        First,
        1.0,
        1.0,
        FIELDS=8,
        BLOCK=2048,
        SCALE=False,
        SOFTCAP=False,
    )


@triton.jit
def _local_or_stats(
    X,
    Picks,
    Slots,
    TopK,
    Temp,
    Seed,
    Offsets,
    Packet,
    First,
    merge_topk: tl.constexpr,
    draft_stats: tl.constexpr,
):
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        if tl.program_id(1) == 0:
            # Merge the chunks in lowest-id-first order into the front half.
            merge_topk(
                Picks,
                Packet + 32,
                Packet,
                tl.full((), 64, tl.int32),
                tl.full((), 1024, tl.int32),
                32,
                32,
                1.0,
                16,
                32,
                32,
                512,
                False,
                SKIP_NAN=False,
                STRIDE_UNIT=1,
            )
            tl.store(Packet + 64 + tl.arange(0, 64), 0.0)
    else:
        _dense_stats(X, Slots, Temp, Seed, Offsets, Packet, First, draft_stats)


@triton.jit
def _merge(
    Packet, Ids, Values, Slots, TopK, SR, SB: tl.constexpr, merge_topk: tl.constexpr
):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        merge_topk(
            Packet,
            Ids,
            Values,
            SR,
            tl.full((), SB, tl.int32),
            32,
            32,
            1.0,
            8,
            32,
            32,
            256,
            False,
            SKIP_NAN=False,
            STRIDE_UNIT=1,
        )


@triton.jit
def _record(
    X,
    Packet,
    Ids,
    Values,
    Slots,
    Writes,
    Temp,
    TopK,
    TopP,
    Seed,
    Frontier,
    Q,
    Token,
    Step,
    First,
    Sentinel,
    SR,
    SB,
    QS: tl.constexpr,
    SPEC_N: tl.constexpr,
    SALT: tl.constexpr,
    draft_record: tl.constexpr,
):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        draw_candidates(
            Values,
            Ids,
            Slots,
            Writes,
            Temp,
            TopK,
            TopP,
            Seed,
            Frontier,
            Q,
            Token,
            Step,
            First,
            Sentinel,
            QS,
            SPEC_N,
            SALT,
            31040,
            2048,
        )
    else:
        draft_record(
            X,
            Packet,
            Slots,
            Writes,
            Temp,
            TopK,
            Q,
            Token,
            31040,
            SR,
            SB,
            QS,
            31040,
            First,
            248320,
            1.0,
            1.0,
            Sentinel,
            8,
            16,
            128,
            128,
            2048,
            False,
            False,
        )


def prepare_candidates(
    x, first, inputs, step, *, salt, shard_topk, merge_topk, draft_stats
):
    """Return one TP rank's proposal packet for a BF16 shard starting at first."""
    slots = inputs.slots
    packet = inputs.stats[:1]
    assert packet.shape == (1, 128) and packet.is_contiguous()
    picks = x.new_empty((1, 1024), dtype=torch.float32)
    _pick_or_offset[(1, 16)](
        x,
        picks,
        slots,
        inputs.top_k,
        inputs.frontier,
        inputs.offsets,
        first,
        step,
        inputs.spec_num_tokens,
        salt,
        shard_topk,
        num_warps=4,
    )
    _local_or_stats[(1, 16)](
        x,
        picks,
        slots,
        inputs.top_k,
        inputs.temperature,
        inputs.seed,
        inputs.offsets,
        packet,
        first,
        merge_topk,
        draft_stats,
        num_warps=8,
    )
    return packet


def finish_candidates(
    x, first, inputs, step, gathered, *, salt, merge_topk, draft_record
):
    """Merge gathered packets, record the proposal distribution and return its draw."""
    slots = inputs.slots
    ids = x.new_empty((1, 32), dtype=torch.int32)
    values = x.new_empty((1, 32), dtype=torch.float32)
    sr, sb = gathered.stride(0), gathered.stride(1)
    _merge[(1,)](
        gathered, ids, values, slots, inputs.top_k, sr, sb, merge_topk, num_warps=1
    )
    return _record_candidates(
        x, first, inputs, step, gathered, ids, values, salt, draft_record
    )


def _record_candidates(
    x, first, inputs, step, gathered, ids, values, salt, draft_record
):
    q = inputs.draft_probs[:, step]
    out = inputs.out[:1]
    _record[(1, 16)](
        x,
        gathered,
        ids,
        values,
        inputs.slots,
        inputs.writes,
        inputs.temperature,
        inputs.top_k,
        inputs.top_p,
        inputs.seed,
        inputs.frontier,
        q,
        out,
        step,
        first,
        inputs.sentinel,
        gathered.stride(0),
        gathered.stride(1),
        q.stride(0),
        inputs.spec_num_tokens,
        salt,
        draft_record,
        num_warps=8,
    )
    return out


@triton.jit
def _pick_keys(
    X,
    Picks,
    Slots,
    TopK,
    Frontier,
    Offsets,
    Step,
    SPEC_N: tl.constexpr,
    SALT: tl.constexpr,
    BLOCK: tl.constexpr,
    ordered_key16: tl.constexpr,
):
    pid = tl.program_id(1)
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        col = pid * BLOCK + tl.arange(0, BLOCK)
        valid = col < 31040
        x = tl.load(X + col, valid, 0.0)
        # BF16 order and the reversed shard-wide column fit in 31 bits.
        key = tl.where(valid, (ordered_key16(x) << 15) | (0x7FFF - col), -1)
        tl.store(Picks + pid * 32 + tl.arange(0, 32), tl.topk(key, 32))
    else:
        if pid == 0:
            offset = tl.load(Frontier + slot).to(tl.int64) * SPEC_N + SALT + Step
            tl.store(Offsets + slot, offset)


@triton.jit(do_not_specialize=["rank"])
def _local_keys(
    X,
    Picks,
    Slots,
    TopK,
    Temp,
    Seed,
    Offsets,
    Packet,
    First,
    Peers,
    rank,
    Epoch,
    COUNT: tl.constexpr,
    draft_stats: tl.constexpr,
):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        if tl.program_id(1) == 0:
            publish_keys(Peers, rank, Epoch, Picks, COUNT)
    else:
        _dense_stats(X, Slots, Temp, Seed, Offsets, Packet, First, draft_stats)


def exchange_candidates(
    x,
    first,
    inputs,
    step,
    peers,
    rank,
    epoch,
    *,
    salt,
    ordered_key16,
    draft_stats,
    draft_record,
):
    """Exchange one BF16 shard's candidates via IPC and return the recorded draw."""
    slots = inputs.slots
    packet = inputs.stats[:1]
    landing = inputs.landing[: 8 * 128].view(8, 1, 128)
    assert packet.shape == (1, 128) and packet.is_contiguous()
    assert first == rank * 31040
    block, warps = 1024, 2
    chunks = 32768 // block
    # 1024-wide chunks leave a completely empty final chunk. Its -1 entries
    # do not survive local selection.
    picks = x.new_empty((chunks * 32,), dtype=torch.int32)
    ids = x.new_empty((1, 32), dtype=torch.int32)
    values = x.new_empty((1, 32), dtype=torch.float32)
    _pick_keys[(1, chunks)](
        x,
        picks,
        slots,
        inputs.top_k,
        inputs.frontier,
        inputs.offsets,
        step,
        inputs.spec_num_tokens,
        salt,
        block,
        ordered_key16,
        num_warps=warps,
    )
    _local_keys[(1, 16)](
        x,
        picks,
        slots,
        inputs.top_k,
        inputs.temperature,
        inputs.seed,
        inputs.offsets,
        packet,
        first,
        peers,
        rank,
        epoch,
        chunks * 32,
        draft_stats,
        num_warps=8,
    )
    merge_keys[(1,)](
        peers,
        rank,
        epoch,
        slots,
        inputs.top_k,
        packet,
        landing,
        ids,
        values,
        num_warps=4,
        extern_libs=SYNC_LIBS,
    )
    return _record_candidates(
        x, first, inputs, step, landing, ids, values, salt, draft_record
    )
