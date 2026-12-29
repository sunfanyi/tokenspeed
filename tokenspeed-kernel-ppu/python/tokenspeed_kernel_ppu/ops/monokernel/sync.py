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

"""Device synchronization for the Qwen cooperative Gluon kernels.

Pass SYNC_LIBS as extern_libs at each launch so the PPU backend links
the barrier and mailbox polling code from the installed kernel package.
"""

from pathlib import Path

from tokenspeed_kernel_ppu._triton import gl, gluon, tl

SYNC_LIBS = {"tokenspeed_sync": str(Path(__file__).with_name("sync.ll"))}


@tl.core.extern
def grid_sync(addr, step, _semantic=None):
    """Synchronize the resident CTAs that share this counter.

    Each participating CTA calls once per round with all threads active.
    The int32 counter starts at zero. Increments total 2**31 per round,
    so the sign bit flips only after the last arrival.
    """
    if not _semantic.builder.options.launch_cooperative_grid:
        raise ValueError("grid_sync requires launch_cooperative_grid=True")
    if addr.type != tl.int64 or step.type != tl.int32:
        raise TypeError("grid_sync requires an int64 address and an int32 increment")
    signatures = {(tl.int64, tl.int32): ("__tokenspeed_ppu_grid_sync", tl.int32)}
    return tl.core.extern_elementwise(
        "", "", [addr, step], signatures, is_pure=False, _semantic=_semantic
    )


@tl.core.extern
def wait_tag(addr, value, tag, _semantic=None):
    """Poll each system-scope atomic 64-bit word until the top 32 bits equal tag.

    value must be an atomic snapshot of the same aligned address. The returned
    snapshot includes the payload. This relaxed operation does not order other data.
    """
    signatures = {
        (tl.int64, tl.int64, tl.int32): ("__tokenspeed_ppu_wait_tag", tl.int64)
    }
    return tl.core.extern_elementwise(
        "", "", [addr, value, tag], signatures, is_pure=False, _semantic=_semantic
    )


@gluon.jit
def _sync(counter, PARTICIPANTS: gl.constexpr = None, FIRST: gl.constexpr = 0):
    # All CTAs are resident. Each round adds exactly 2**31, flipping the sign.
    total = gl.num_programs(0) if PARTICIPANTS is None else PARTICIPANTS
    step = gl.where(gl.program_id(0) == FIRST, 2147483647 - (total - 2), 1)
    grid_sync(counter.to(gl.int64), step)


@gluon.jit
def _publish(
    counter, READERS: gl.constexpr, TOTAL: gl.constexpr = None, FIRST: gl.constexpr = 0
):
    # All TOTAL producers arrive. Only CTAs [FIRST, FIRST + READERS) wait.
    # All participants must meet at a different barrier before reusing this word.
    pid = gl.program_id(0)
    if (pid >= FIRST) & (pid < FIRST + READERS):
        _sync(counter, TOTAL, FIRST)
    else:
        # Match the CTA fence and unit arrival of a nonleader _sync participant.
        gl.barrier()
        gl.atomic_add(counter, 1, sem="release", scope="gpu")


@gluon.jit
def _sync_first(counter, COUNT: gl.constexpr):
    # The other CTAs can already be waiting at the next grid barrier.
    # Use a separate cache line and keep the same participants until
    # the full grid meets again.
    if gl.program_id(0) < COUNT:
        _sync(counter + 32, COUNT)


@gluon.jit
def _row_sync(c, row, part, parts):
    step = gl.where(part == 0, 2147483647 - (parts - 2), 1)
    # Reserve counters 8, 16 and 24 for the peer and MoE barriers.
    grid_sync((c + 4 + row + (row // 4) * 4).to(gl.int64), step)
