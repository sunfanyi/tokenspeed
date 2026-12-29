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

"""Qwen TP8 tree scoring, with direct publication of per-shard Top-4."""

from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.monokernel.layout import TREE_TOP4_ROW_WORDS
from tokenspeed_kernel_ppu.ops.monokernel.sync import wait_tag

_ROW_WORDS = tl.constexpr(TREE_TOP4_ROW_WORDS)


@triton.jit
def _read(ptr, tag):
    value = tl.atomic_load(ptr, sem="relaxed", scope="sys")
    return wait_tag(ptr.to(tl.int64), value, tag).to(tl.int32)


@triton.jit
def _top4_bf16_value(order):
    bits = tl.where(order >= 0x8000, order ^ 0x8000, order ^ 0xFFFF)
    return (bits << 16).to(tl.float32, bitcast=True)


# Match logprob_topk's BF16 branch, including its split sizes, reduction
# order and tie breaking. Each split sends four keys and its FP32 mass.
# The block's first token is implicit in its rank and split.
@triton.jit(do_not_specialize=["rank"])
def tree_top4_split(
    logits,
    peers,
    rank,
    epochs,
    stride_row,
    columns,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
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
    # Each key occurs once. No second reduction to find its column, and
    # no sorting the temporary winners or finding a slot to evict.
    first = tl.max(keys, 0)
    peak = tl.where(first >= 0, _top4_bf16_value(first >> 15), 0.0)
    shift = tl.where(peak == float("-inf"), 0.0, peak)
    mass = tl.sum(tl.exp(x.to(tl.float32) - shift), 0)
    keys = tl.where(keys == first, -1, keys)
    second = tl.max(keys, 0)
    keys = tl.where(keys == second, -1, keys)
    third = tl.max(keys, 0)
    fourth = tl.max(tl.where(keys == third, -1, keys), 0)

    # A rank can be one call ahead. Reusing the older slot requires a
    # complete intervening exchange, including a send by every reader.
    tag = tl.load(epochs + row) + 1
    slot = OFFSET + ((tag & 1) * 4 + row) * _ROW_WORDS
    u = tl.arange(0, 64)
    dest = tl.load(peers + u // 8).to(tl.pointer_type(tl.int64))
    val = tl.where(u % 8 == 0, first, second)
    val = tl.where(u % 8 == 2, third, val)
    val = tl.where(u % 8 == 3, fourth, val)
    # Pad the aligned 8-word record with copies of the mass.
    val = tl.where(u % 8 >= 4, mass.to(tl.int32, bitcast=True), val)
    ptr = dest + slot + (rank * SPLITS + split) * 8 + u % 8
    word = (tag.to(tl.int64) << 32) | (val.to(tl.int64) & 0xFFFFFFFF)
    tl.atomic_store(ptr, word, sem="relaxed", scope="sys")


@triton.jit(do_not_specialize=["rank"])
def tree_top4_merge(
    peers,
    rank,
    epochs,
    scores,
    ids,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
):
    row = tl.program_id(0)
    tag = tl.load(epochs + row) + 1
    slot = OFFSET + ((tag & 1) * 4 + row) * _ROW_WORDS
    local = tl.load(peers + rank).to(tl.pointer_type(tl.int64)) + slot
    idx = tl.arange(0, 8 * SPLITS)
    ptr = local + idx * 8
    first = _read(ptr, tag)
    maximum = tl.where(first >= 0, _top4_bf16_value(first >> 15), float("-inf"))
    mass = _read(ptr + 4, tag).to(tl.float32, bitcast=True)
    peak = tl.max(maximum, 0)
    shift = tl.where(maximum == float("-inf"), peak, maximum)
    lse = peak + tl.log(tl.sum(mass * tl.exp(shift - peak), 0))

    candidate = tl.arange(0, 8 * SPLITS * 4)
    block = candidate // 4
    key = _read(local + block * 8 + candidate % 4, tag)
    start = block // SPLITS * 31040 + block % SPLITS * BLOCK
    token = start + (0x7FFF - (key & 0x7FFF))
    order = key >> 15
    for j in tl.static_range(4):
        high = tl.max(order, 0)
        winner = tl.min(tl.where(order == high, token, 0x7FFFFFFF), 0)
        tl.store(scores + row * 4 + j, _top4_bf16_value(high) - lse)
        tl.store(ids + row * 4 + j, winner)
        order = tl.where(token == winner, -1, order)
    # Each CTA owns its row epoch, including when widths alternate 1/4.
    tl.store(epochs + row, tag)
