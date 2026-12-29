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
