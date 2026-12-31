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

"""TP8 candidate exchange helpers for Flash Next."""

from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.monokernel.layout import QWEN38
from tokenspeed_kernel_ppu.ops.monokernel.sync import wait_tag

_DRAFT_SLOT = tl.constexpr(QWEN38.sample)
_DRAFT_WORDS = tl.constexpr(QWEN38.proposal_words)


@triton.jit
def _read(ptr, tag):
    value = tl.atomic_load(ptr, sem="relaxed", scope="sys")
    return wait_tag(ptr.to(tl.int64), value, tag).to(tl.int32)


@triton.jit
def _top4_bf16_value(order):
    bits = tl.where(order >= 0x8000, order ^ 0x8000, order ^ 0xFFFF)
    return (bits << 16).to(tl.float32, bitcast=True)


@triton.jit
def _send_picks(Peers, rank, tag, slot, values, N: tl.constexpr):
    r = tl.arange(0, 8)
    peer = tl.load(Peers + (rank + r) % 8).to(tl.pointer_type(tl.int64))
    ptr = peer[:, None] + slot + rank * N + tl.arange(0, N)[None, :]
    data = (tag.to(tl.int64) << 32) | (values.to(tl.int64) & 0xFFFFFFFF)
    tl.atomic_store(
        ptr, data[None, :] + r[:, None].to(tl.int64) * 0, sem="relaxed", scope="sys"
    )


@triton.jit
def publish_keys(Peers, rank, Epoch, Picks, COUNT: tl.constexpr):
    keys = tl.load(Picks + tl.arange(0, COUNT))
    tag = tl.load(Epoch) + 1
    slot = _DRAFT_SLOT + (tag & 1) * _DRAFT_WORDS
    _send_picks(Peers, rank, tag, slot, tl.topk(keys, 32), 32)


@triton.jit(do_not_specialize=["rank"])
def merge_keys(Peers, rank, Epoch, Slots, TopK, Packet, Landing, Ids, Values):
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


# For small K the verifier only needs the probability of each token in
# the truncated proposal. Carry a fixed-size packet so every request
# executes the same TP collective on graph replay. Larger K and greedy
# share the ordinary full-support stats/record path.
@triton.jit
def draw_candidates(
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
