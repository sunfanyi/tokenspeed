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

"""Launch and warm up deferred GDN verification on PPU."""

from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import current_platform


def launch_gdn_deferred_verify(
    q,
    k,
    v,
    *,
    a,
    b,
    A_log,
    dt_bias,
    initial_state,
    initial_state_indices,
    pending,
    scale,
    use_qk_l2norm,
):
    from tokenspeed_kernel_ppu.ops.attention.gdn.deferred_verify import (
        gdn_deferred_verify_kernel,
    )

    batch, tokens, heads, dim = q.shape
    vheads = v.shape[2]
    if (
        initial_state.stride()[1:] != (dim * dim, dim, 1)
        or initial_state.stride(0) < vheads * dim * dim
    ):
        raise ValueError("pending replay requires dense K-last state rows")
    out = q.new_empty((batch, tokens, vheads, dim))
    if not batch:
        return out
    bv = 16
    args = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        initial_state_indices,
        pending.payload[:, pending.layer],
        pending.rows,
        pending.steps,
        pending.pages[:, pending.layer],
        out,
        dim**-0.5 if scale is None else scale,
        pending.pages.shape[2],
        pending.payload.stride(0),
        pending.pages.stride(0),
        q.stride(),
        k.stride(),
        v.stride(),
        a.stride(),
        b.stride(),
        initial_state.stride(0),
        initial_state_indices.stride(0),
        A_log.stride(0),
        dt_bias.stride(0),
        heads,
        vheads,
        dim,
        tokens,
        bv,
        pending.steps.shape[0] == 1,
        use_qk_l2norm,
    )
    # Split the V axis only while more CTAs help hide state reads. Each
    # extra CTA repeats the per-head triangular solve.
    head_tiles = dim // bv
    heads_per_grid = batch * vheads
    cus = current_platform().sm_count
    split_tiles = head_tiles // 4
    if heads_per_grid < 4 * cus or (tokens == 4 and heads_per_grid == 4 * cus):
        tiles = split_tiles
    elif tokens == 4 and heads_per_grid <= 8 * cus:
        tiles = head_tiles // 2
    else:
        tiles = head_tiles
    # Two stages prefetch one state tile. Deeper pipelines spill registers.
    num_stages = 2
    if is_warming_up():
        groups = (split_tiles, head_tiles)
        if tokens == 4:
            groups += (head_tiles // 2,)
        for group in groups:
            grid = (head_tiles // group, vheads, batch)
            compiled = gdn_deferred_verify_kernel.warmup(
                *args, group, grid=grid, num_warps=1, num_stages=num_stages
            )
            if compiled is not None:
                compiled._init_handles()
    grid = (head_tiles // tiles, vheads, batch)
    gdn_deferred_verify_kernel[grid](*args, tiles, num_warps=1, num_stages=num_stages)
    return out
