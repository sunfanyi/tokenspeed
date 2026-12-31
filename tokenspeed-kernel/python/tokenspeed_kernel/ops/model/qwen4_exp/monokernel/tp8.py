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

"""Select one TP8 plan before packing the target or draft.

Each plan owns a compatible set of layer kernels, scratch and peer mailboxes.
They must use the same layout throughout the forward pass.
"""

from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext as flash_next
from tokenspeed_kernel_ppu.ops.monokernel.layer import PagedCache
from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4 as qwen4
from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

__all__ = ["PagedCache", "pack_matrix", "for_hidden_size", "qwen4", "flash_next"]


def for_hidden_size(hidden_size: int):
    if hidden_size == qwen4.LAYOUT.hidden:
        return qwen4
    if hidden_size == flash_next.LAYOUT.hidden:
        return flash_next
    raise ValueError(f"Unsupported Qwen TP8 hidden size {hidden_size}")
