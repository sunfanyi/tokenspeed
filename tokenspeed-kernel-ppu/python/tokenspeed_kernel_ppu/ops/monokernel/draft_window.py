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

"""Prepare the accepted prefix and paged draft locations for TP8 chains."""

from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _draft_chain_window(
    ids,
    accepted,
    pools,
    valid,
    table,
    window,
    selected,
    lengths,
    pos,
    slots,
    num_slots,
    capacity,
    PAGE: tl.constexpr,
    ROWS: tl.constexpr = 4,
    first_pos=None,
    saved_ids=None,
    saved_pos=None,
    POS_STRIDE: tl.constexpr = 0,
):
    # D2H clamps the verifier's output in place and the following batch
    # refills positions. Snapshot both before handing off to the host stream.
    tl.static_assert(ROWS == 4 or ROWS == 6)
    if saved_ids is not None:
        tl.static_assert(ROWS == 4)
        j = tl.arange(0, 4)
        tl.store(saved_ids + j, tl.load(ids + j))
        tl.store(saved_pos + j, tl.load(first_pos + j))
        if POS_STRIDE != 0:
            for axis in tl.static_range(1, 3):
                tl.store(
                    saved_pos + axis * 4 + j,
                    tl.load(first_pos + axis * POS_STRIDE + j),
                )
    # A stopped row still needs an in-bounds catch-up token.
    count = tl.load(accepted)
    n = tl.maximum(1, tl.minimum(count, ROWS))
    req = tl.load(pools).to(tl.int64)
    in_pool = (req >= 0) & (req < num_slots)
    base = tl.load(valid + req, mask=in_pool, other=0).to(tl.int64)
    live = in_pool & (count == n) & (base >= 0) & (base <= capacity - n)
    end = tl.where(live, base + n, 0)
    tl.store(window, tl.load(ids + n - 1))
    tl.store(selected, n - 1)
    tl.store(lengths, end)
    # The catch-up locations already belong to the backend. Only
    # the follow-ups advance from the accepted prefix, possibly onto a new page.
    idx = tl.arange(0, ROWS - 2)
    p = end + idx
    # The last allocated page can extend beyond the logical context. A
    # zero length suppresses the follow-up's compressed key writes as well.
    active = live & (p < capacity)
    tl.store(lengths + 1 + idx, tl.where(active, p + 1, 0))
    tl.store(pos + idx, tl.where(active, p, 0))
    page = tl.load(table + p // PAGE, mask=active, other=0).to(tl.int64)
    tl.store(slots + idx, tl.where(page > 0, page * PAGE + p % PAGE, 0))
