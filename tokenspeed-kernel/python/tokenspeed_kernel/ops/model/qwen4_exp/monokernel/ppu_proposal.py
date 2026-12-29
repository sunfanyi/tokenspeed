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
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.rejection import DRAFT_SAMPLE_OFFSET_SALT
from tokenspeed_kernel.ops.sampling.triton.vocab_shard_draft import (
    VocabShardDraftInputs,
    _vocab_shard_draft_record_kernel,
    _vocab_shard_draft_stats_kernel,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _ordered_key16,
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
)
from tokenspeed_kernel_ppu.ops.monokernel.layout import QWEN38
from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS
from tokenspeed_kernel_ppu.ops.monokernel.top4 import _read, _top4_bf16_value

_DRAFT_SLOT = tl.constexpr(QWEN38.sample)
_DRAFT_WORDS = tl.constexpr(QWEN38.proposal_words)


# For small K the verifier only needs the probability of each token in
# the truncated proposal. Carry a fixed-size packet so every request
# executes the same TP collective on graph replay. Larger K and greedy
# share the ordinary full-support stats/record path.
@triton.jit
def _draw(
    Values,
    Ids,
    Slots,
    Writes,
    Temp,
    TopK,
    TopP,
    Seeds,
    Frontier,
    Q,
    Token,
    Step,
    First,
    Sentinel,
    Q_STRIDE: tl.constexpr,
    SPEC_N: tl.constexpr,
    SALT: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Different CTAs own disjoint dense Q intervals. No inter-CTA synchronization.
    tile = tl.program_id(1)
    lane = tl.arange(0, 32)
    slot = tl.load(Slots)
    write = tl.load(Writes).to(tl.int64)
    temp = tl.maximum(tl.load(Temp + slot).to(tl.float32), 1.0e-20)
    kk = tl.load(TopK + slot)
    pp = tl.load(TopP + slot)
    x = tl.load(Values + lane)
    ids = tl.load(Ids + lane)
    high = tl.max(x, 0)

    # Compute (x - max) / T for the prefix, including
    # the first crossing. top_k returns values descending, lowest id first.
    unnorm = tl.where(lane < kk, tl.exp((x - high) / temp), 0.0)
    mass = tl.sum(unnorm, 0)
    cum = tl.cumsum(unnorm, 0)
    last = tl.minimum(tl.sum((cum < pp * mass).to(tl.int32), 0), kk - 1)
    # +inf and NaNs sort above finite logits. All -inf is also invalid.
    z = x / temp
    bad = tl.sum(((x != x) | (z == float("inf"))).to(tl.int32), 0) > 0
    invalid = bad | (high == -float("inf")) | (high / temp == -float("inf"))
    keep = (lane <= last) & (z > -float("inf")) & ~invalid
    z = tl.where(keep, z, -float("inf"))
    # The full draft sampler uses (x / T) - max(x / T), not (x - max) / T.
    peak = tl.max(z, 0)
    weight = tl.where(keep, tl.exp(z - peak), 0.0)
    q = weight / tl.sum(weight, 0)

    # Clear stale q, including when this slot/frame held dense proposals.
    # Only this CTA will scatter to its interval below.
    start = tile * BLOCK
    cols = start + tl.arange(0, BLOCK)
    dst = Q + write * Q_STRIDE
    tl.store(dst + cols, tl.where(invalid, Sentinel, 0.0), mask=cols < N)
    tl.debug_barrier()
    local = ids - First
    own = (local >= start) & (local < start + BLOCK) & (local < N)
    tl.store(dst + local, q, mask=own & keep)

    if tile == 0:
        seed = tl.load(Seeds + slot).to(tl.int64)
        offset = tl.load(Frontier + slot).to(tl.int64) * SPEC_N + SALT + Step
        u = tl.maximum(tl.rand(tl.randint(seed, offset), ids), 1.0e-7)
        # Subtract the same peak used by q. At low T a common large
        # offset can swallow Gumbel noise and bias ties towards low IDs.
        score = tl.where(keep, (z - peak) - tl.log(-tl.log(u)), -float("inf"))
        best = tl.max(score, 0)
        token = tl.min(tl.where(score == best, ids, 2147483647), 0)
        tl.store(Token, tl.where(invalid, 0, token))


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
):
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        # Same shape as vocab_shard_topk(x, 32, ...): 16 chunks x 1940.
        _vocab_shard_topk_kernel(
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
        )
    else:
        if tl.program_id(1) == 0:
            offset = tl.load(Frontier + slot).to(tl.int64) * SPEC_N + SALT + Step
            tl.store(Offsets + slot, offset)


@triton.jit
def _local_or_stats(X, Picks, Slots, TopK, Temp, Seed, Offsets, Packet, First):
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        if tl.program_id(1) == 0:
            # Merge the chunks in lowest-id-first order into the front half.
            _vocab_topk_merge_kernel(
                Picks,
                Packet + 32,
                Packet,
                64,
                1024,
                32,
                32,
                1.0,
                16,
                32,
                32,
                512,
                False,
            )
            tl.store(Packet + 64 + tl.arange(0, 64), 0.0)
    else:
        _vocab_shard_draft_stats_kernel(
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
            # _pick_or_offset already stored the salted per-step counter.
            offset_bias=0,
            OFFSET_SCALE=0,
            FIELDS=8,
            BLOCK=2048,
            SCALE=False,
            SOFTCAP=False,
        )


@triton.jit
def _merge(Packet, Ids, Values, Slots, TopK, SR, SB: tl.constexpr):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        _vocab_topk_merge_kernel(
            Packet,
            Ids,
            Values,
            SR,
            SB,
            32,
            32,
            1.0,
            8,
            32,
            32,
            256,
            False,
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
):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        _draw(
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
        _vocab_shard_draft_record_kernel(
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


def prepare_candidates(x, first, inputs: VocabShardDraftInputs, step):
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
        DRAFT_SAMPLE_OFFSET_SALT,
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
        num_warps=8,
    )
    return packet


def finish_candidates(x, first, inputs: VocabShardDraftInputs, step, gathered):
    slots = inputs.slots
    ids = x.new_empty((1, 32), dtype=torch.int32)
    values = x.new_empty((1, 32), dtype=torch.float32)
    sr, sb = gathered.stride(0), gathered.stride(1)
    _merge[(1,)](gathered, ids, values, slots, inputs.top_k, sr, sb, num_warps=1)
    return _record_candidates(x, first, inputs, step, gathered, ids, values)


def _record_candidates(x, first, inputs, step, gathered, ids, values):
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
        DRAFT_SAMPLE_OFFSET_SALT,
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
):
    pid = tl.program_id(1)
    slot = tl.load(Slots)
    kk = tl.load(TopK + slot)
    if (kk > 1) & (kk <= 32):
        col = pid * BLOCK + tl.arange(0, BLOCK)
        valid = col < 31040
        x = tl.load(X + col, valid, 0.0)
        # BF16 order and the reversed shard-wide column fit in 31 bits.
        key = tl.where(valid, (_ordered_key16(x) << 15) | (0x7FFF - col), -1)
        tl.store(Picks + pid * 32 + tl.arange(0, 32), tl.topk(key, 32))
    else:
        if pid == 0:
            offset = tl.load(Frontier + slot).to(tl.int64) * SPEC_N + SALT + Step
            tl.store(Offsets + slot, offset)


@triton.jit
def _send_picks(Peers, rank, tag, slot, values, N: tl.constexpr):
    r = tl.arange(0, 8)
    peer = tl.load(Peers + (rank + r) % 8).to(tl.pointer_type(tl.int64))
    ptr = peer[:, None] + slot + rank * N + tl.arange(0, N)[None, :]
    data = (tag.to(tl.int64) << 32) | (values.to(tl.int64) & 0xFFFFFFFF)
    tl.atomic_store(
        ptr, data[None, :] + r[:, None].to(tl.int64) * 0, sem="relaxed", scope="sys"
    )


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
):
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        if tl.program_id(1) == 0:
            keys = tl.load(Picks + tl.arange(0, COUNT))
            tag = tl.load(Epoch) + 1
            slot = _DRAFT_SLOT + (tag & 1) * _DRAFT_WORDS
            _send_picks(Peers, rank, tag, slot, tl.topk(keys, 32), 32)
    else:
        # Offset and stats for a dense sample are identical to the original.
        _vocab_shard_draft_stats_kernel(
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
            offset_bias=0,
            OFFSET_SCALE=0,
            FIELDS=8,
            BLOCK=2048,
            SCALE=False,
            SOFTCAP=False,
        )


@triton.jit(do_not_specialize=["rank"])
def _merge_keys(Peers, rank, Epoch, Slots, TopK, Packet, Landing, Ids, Values):
    tag = tl.load(Epoch) + 1
    slot = _DRAFT_SLOT + (tag & 1) * _DRAFT_WORDS
    me = tl.load(Peers + rank).to(tl.pointer_type(tl.int64)) + slot
    kk = tl.load(TopK + tl.load(Slots))
    if (kk > 1) & (kk <= 32):
        idx = tl.arange(0, 256)
        keys = _read(me + idx, tag)
        # Ranked BF16 order followed by the rank-major tie breaker.
        picked = tl.topk(((keys >> 15) << 8) | (255 - idx), 32)
        src = 255 - (picked & 255)
        key = _read(me + src, tag)
        u = tl.arange(0, 32)
        tl.store(Ids + u, src // 32 * 31040 + (0x7FFF - (key & 0x7FFF)))
        tl.store(Values + u, _top4_bf16_value(key >> 15))
    else:
        # Deferred send because all 16 stats CTAs must complete first.
        data = tl.load(Packet + tl.arange(0, 128)).to(tl.int32, bitcast=True)
        _send_picks(Peers, rank, tag, slot, data, 128)
        tl.debug_barrier()
        j = tl.arange(0, 1024)
        stats = _read(me + j, tag)
        tl.store(Landing + j, stats.to(tl.float32, bitcast=True))
    # Every receiver waits for all eight peers. Before this slot can be
    # reused, all receivers must have started the intervening exchange.
    tl.store(Epoch, tag)


def exchange_candidates(
    x, first, inputs: VocabShardDraftInputs, step, peers, rank, epoch
):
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
        DRAFT_SAMPLE_OFFSET_SALT,
        block,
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
        num_warps=8,
    )
    _merge_keys[(1,)](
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
    return _record_candidates(x, first, inputs, step, landing, ids, values)
