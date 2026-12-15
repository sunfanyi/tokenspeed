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

"""Prepare packed GDN bias and state slots for PLA decode."""

from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit(do_not_specialize=["B"])
def _prepare_packed_decode(
    bias,
    bias_bf16,
    reads,
    writes,
    slots,
    B,
    HV: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    heads = tl.arange(0, HEAD_BLOCK)
    original = tl.load(bias + heads, mask=heads < HV, other=0).to(tl.float32)
    packed = original.to(tl.bfloat16)
    # PLA consumes BF16 bias. This check also covers live FP32 weight updates
    # in already-captured graphs, without reading a device value on the host.
    exact = tl.sum((packed.to(tl.float32) != original).to(tl.int32), 0) == 0
    if tl.program_id(0) == 0:
        tl.store(bias_bf16 + heads, packed, mask=heads < HV)
    row = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    src = tl.load(reads + row, mask=row < B, other=-1)
    dst = tl.load(writes + row, mask=row < B, other=-1)
    tl.store(slots + row, tl.where(exact & (src == dst), dst, -1), mask=row < B)
