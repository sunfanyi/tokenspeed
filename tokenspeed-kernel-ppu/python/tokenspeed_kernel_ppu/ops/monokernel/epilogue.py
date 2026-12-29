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

"""TP8 layer epilogues and unquantized MTP experts."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.exchange import (
    _early_reduce_2560,
    exchange_2048,
    exchange_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.hc import (
    _prefetch_owned_hc_2560,
    _stage_chain_up_2560,
    mixer_2048,
    mixer_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.moe import (
    _qwen4_moe_tp8,
    _route_top8_2048,
    _route_top10_2560,
    fragment,
    tree_moe_tp8_2048,
    tree_moe_tp8_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    bf,
    lanes,
    mma,
    prefetch_weight,
    sigmoid,
)
from tokenspeed_kernel_ppu.ops.monokernel.projection import (
    _draft_publish_2560,
    project_tiles_2048,
    project_tiles_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import _publish, _sync


@gluon.jit
def finish_2048(
    c,
    peers,
    rank,
    x,
    y,
    w,
    experts,
    t,
    s,
    first,
    R: gl.constexpr,
    WIDTH: gl.constexpr,
    DRAFT: gl.constexpr,
    out_scale,
    projected=None,
    next_hc=None,
    continuation=None,
    active: gl.constexpr = None,
    block_hc: gl.constexpr = False,
):
    if DRAFT:
        # The BF16 projection reduces its splits in projection order before
        # rounding. A peer-layout sum changes the accepted row's logits.
        exchange_2048(c, peers, rank, t.local, t.reduced, R, 0)
    else:
        prefetched = exchange_2048(
            c,
            peers,
            rank,
            projected,
            t.reduced,
            R,
            0,
            t.scale,
            out_scale,
            residual=x,
            post_hc=w,
            WIDTH=WIDTH,
            active=active,
        )
    mixer_2048(
        c,
        x,
        w,
        t,
        R,
        WIDTH,
        first,
        True,
        next_projection=experts[0] if DRAFT else experts.router,
        router_width=448 if DRAFT else 256,
        prefetched=None if DRAFT else prefetched,
        block_hc=block_hc,
        active=active,
    )
    if DRAFT:
        draft_moe_2048(c, t, experts, s, R)
    elif R == 16:
        pairs = tree_moe_tp8_2048(
            t.mixed,
            experts,
            s,
            t.local,
            c,
            next_hc,
            prefetched[2],
            active,
            REGISTER_PAIR=True,
            packed_router=t.partial,
        )
    else:
        gl.static_assert(R == 4)
        _qwen4_moe_tp8(
            t.mixed,
            experts.router,
            experts.shared_gate,
            experts.shared_up,
            experts.shared_up_scale,
            experts.shared_down,
            experts.shared_down_scale,
            experts.gate_up,
            experts.gate_up_scales,
            experts.down,
            experts.down_scales,
            t.local,
            s.ids,
            s.probs,
            s.packed,
            s.scales,
            s.parts,
            s.proj,
            s.x8,
            s.xscale,
            s.mid,
            s.midscale,
            s.gate,
            c,
            R,
            2,
            next_hc,
            projection_tile=prefetched[2],
            active=active,
        )
    # Each tree CTA owns a complete TP publication in its registers.
    DIRECT: gl.constexpr = R == 16 and not DRAFT
    if not DIRECT:
        gl.barrier()
        source = t.local
    else:
        source = pairs
    if continuation is None:
        exchange_2048(
            c,
            peers,
            rank,
            source,
            y,
            R,
            1,
            None,
            None,
            t.residual,
            t.inject,
            next_hc=next_hc,
            REGISTER_PAIR=DIRECT,
        )
    else:
        # The MoE sum feeds the next layer's input HC. Preserve the four
        # residual streams in y and leave mixed activations and gates in t.
        follow, projection = continuation
        incoming = exchange_2048(
            c,
            peers,
            rank,
            source,
            t.reduced,
            R,
            1,
            residual=t.residual,
            post_hc=follow,
            next_hc=next_hc,
            REGISTER_PAIR=DIRECT,
        )
        mixer_2048(
            c,
            t.residual,
            follow,
            t,
            R,
            8192,
            0,
            True,
            next_projection=projection,
            prefetched=incoming,
            outgoing=y,
            block_hc=block_hc,
        )


@gluon.jit
def dense_expert(
    x, w, ids, out, UP: gl.constexpr, R: gl.constexpr, HIDDEN: gl.constexpr
):
    # Eight K splits per route on the way up. Down also handles the shared expert.
    ROUTES: gl.constexpr = 8 if HIDDEN == 2048 else 10
    SHARED: gl.constexpr = 256 if HIDDEN == 2048 else 512
    UP_TILES: gl.constexpr = 2 if HIDDEN == 2048 else 3
    idx = lanes(128)
    lane = idx % 32
    steps: gl.constexpr = HIDDEN // 128 if UP else HIDDEN // 512
    tiles: gl.constexpr = UP_TILES * 8 if UP else HIDDEN // 64
    count: gl.constexpr = ROUTES if UP else ROUTES + 1
    a = x.to(gl.pointer_type(gl.int32))
    b = w.to(gl.pointer_type(gl.int32))
    for job in range(gl.program_id(0), R * count * tiles, gl.num_programs(0)):
        row = job // (count * tiles)
        task = job // tiles % count
        expert = gl.load(ids + row * ROUTES + task, task < ROUTES, SHARED)
        if UP:
            start = job % tiles // UP_TILES * steps
            base = (expert * UP_TILES + job % UP_TILES) * (HIDDEN // 16) + start
        else:
            start = task * steps
            base = (expert * tiles + job % tiles) * steps
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        for j in gl.static_range(steps):
            p = (
                a
                + row * (HIDDEN // 2 if UP else count * steps * 8)
                + (start + j) * 8
                + lane % 4
            )
            v = fragment(b, (base + j) * 4)
            acc = mma(gl.load(p), gl.load(p + 4), v, acc, False)
        for j in gl.static_range(4):
            n = idx // 32 * 16 + lane % 4 * 2 + j % 2 + j // 2 * 8
            gl.store(out + job * 64 + n, acc[j % 2 + j // 2 * 4], lane < 4)


@gluon.jit
def _draft_projection_2048(parts, N: gl.constexpr, R: gl.constexpr = 1):
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    split = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, N, layout=gl.SliceLayout(0, L))
    return gl.sum(gl.load(parts + split[:, None] * R * 448 + col[None, :]), 0)


@gluon.jit
def _draft_down_fragment(a, w, expert, tile, lane, task, HIDDEN: gl.constexpr):
    STEPS: gl.constexpr = HIDDEN // 512
    zero = gl.full((128,), 0.0, gl.float32, layout=lane.type.layout)
    acc = (zero,) * 8
    for j in gl.static_range(STEPS):
        p = a + (task * STEPS + j) * 8 + lane % 4
        v = fragment(w, ((expert * (HIDDEN // 64) + tile) * STEPS + j) * 4)
        acc = mma(gl.load(p), gl.load(p + 4), v, acc, False)
    return (acc[0], acc[1], acc[4], acc[5])


@gluon.jit
def _draft_tree_down_2048(t, weight, s):
    pid = gl.program_id(0)
    if pid < 128:
        # One CTA publishes 64 channels for one row. Accumulate in the same
        # order as the shared path and eight stored expert projections.
        lane = lanes(128)
        row = pid // 32
        tile = pid % 32
        a = t.normal.to(gl.pointer_type(gl.int32)) + row * 288
        down = weight.to(gl.pointer_type(gl.int32))
        shared = _draft_down_fragment(a, down, 256, tile, lane, 8, 2048)
        factor = sigmoid(gl.load(t.qkv + 384 + row).to(gl.float32))
        total = ()
        for i in gl.static_range(4):
            total += (shared[i] * factor,)
        for start in range(0, 8, 4):
            for j in gl.static_range(4):
                route = start + j
                expert = gl.load(s.ids + row * 8 + route)
                prob = gl.load(s.probs + row * 8 + route)
                value = _draft_down_fragment(a, down, expert, tile, lane, route, 2048)
                updated = ()
                for i in gl.static_range(4):
                    updated += (total[i] + value[i] * prob,)
                total = updated
        for i in gl.static_range(4):
            n = lane // 32 * 16 + lane % 4 * 2 + i % 2 + i // 2 * 8
            gl.store(t.local + pid * 64 + n, total[i], lane % 32 < 4)


@gluon.jit
def draft_moe_2048(c, t, w, s, R: gl.constexpr = 1):
    # A tree step projects the four live branches together. Routing and
    # BF16 rounding still apply separately to each branch.
    gl.static_assert(R == 1 or R == 4)
    pid = gl.program_id(0)
    project_tiles_2048(t.mixed, w[0], None, t.partial, R, 448, 2048, 16, False)
    # Only the routing, activation and final mixing CTAs need to wait.
    # A full grid barrier separates successive uses of c + 48.
    if R == 1:
        _publish(c + 48, 3)
    else:
        _sync(c)
    row = pid % R
    parts = t.partial + row * 448
    if pid < R:
        scores = bf(_draft_projection_2048(parts, 256, R))
        _route_top8_2048(scores, s.ids + row * 8, s.probs + row * 8)
    if (pid >= R) & (pid < 2 * R):
        gate = bf(_draft_projection_2048(parts + 256, 64, R))
        up = bf(_draft_projection_2048(parts + 320, 64, R))
        j = gl.arange(0, 64, layout=gate.type.layout)
        gl.store(t.normal + row * 576 + 512 + j, gate * sigmoid(gate) * up)
    if (pid >= 2 * R) & (pid < 3 * R):
        weight = _draft_projection_2048(parts + 384, 64, R)
        j = gl.arange(0, 64, layout=weight.type.layout)
        gl.store(t.qkv + 384 + row + j, weight, j == 0)
    _sync(c)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    dense_expert(t.mixed, w[1], s.ids, s.parts, True, R, 2048)
    if R == 1:
        _publish(c + 48, 8)
    else:
        _sync(c)
    if pid < R * 8:
        sp = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        ptr = s.parts + (pid * 8 + sp[:, None]) * 128 + d[None, :]
        g = bf(gl.sum(gl.load(ptr), 0))
        u = bf(gl.sum(gl.load(ptr + 64), 0))
        gl.store(t.normal + (pid + pid // 8) * 64 + d, g * sigmoid(g) * u)
    elif R == 1:
        # Warm the selected experts' BF16 down matrices as eight CTAs
        # finish the SwiGLU. Each helper touches exactly two 64x64 tiles.
        if pid < 136:
            pair = pid - 8
            expert = gl.load(s.ids + pair // 16)
            base = (expert * 16 + pair % 16) * 8192
            prefetch_weight(w[2] + base, 0, 1, 16384)
    _sync(c)
    if R == 4:
        _draft_tree_down_2048(t, w[2], s)
    else:
        dense_expert(t.normal, w[2], s.ids, t.partial, False, R, 2048)
        _publish(c + 48, 16)
        # For one live row, spread the nine projections over the whole grid.
        if pid < 16:
            i = pid * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, L))
            base = t.partial + i
            v = gl.load(base + 8 * 2048) * sigmoid(gl.load(t.qkv + 384).to(gl.float32))
            for k in gl.static_range(8):
                v += gl.load(base + k * 2048) * gl.load(s.probs + k)
            gl.store(t.local + i, v)


@gluon.jit
def finish_2560(
    c,
    peers,
    rank,
    x,
    y,
    w,
    experts,
    t,
    s,
    first,
    R: gl.constexpr,
    WIDTH: gl.constexpr,
    DRAFT: gl.constexpr,
    out_scale,
    projected=None,
    next_hc=None,
    continuation=None,
    active: gl.constexpr = None,
    block_hc: gl.constexpr = False,
    direct_draft: gl.constexpr = False,
):
    if direct_draft:
        gl.static_assert(DRAFT and R == 1)
    if block_hc:
        gl.static_assert(R == 6 and not DRAFT)
        _early_reduce_2560(c, peers, rank, 0)
        _prefetch_owned_hc_2560(w[1], rank)
    else:
        prefetch_weight(w[1], gl.program_id(0), 132, 336 * 10240 * 2)
    chain: gl.constexpr = not DRAFT and R != 16
    up = (_stage_chain_up_2560(w[2], rank), peers, rank) if chain else None
    if not block_hc:
        exchange_2560(
            c,
            peers,
            rank,
            None if chain or direct_draft else t.local,
            t.reduced,
            R,
            0,
            active=active,
            CHAIN=chain,
        )
    mixer_2560(
        c,
        x,
        w,
        t,
        R,
        WIDTH,
        first,
        True,
        next_projection=None if DRAFT else experts.router,
        active=active,
        up_tile=up,
        block_hc=block_hc,
    )
    if DRAFT:
        draft_moe_2560(c, t, experts, s, R, (peers, rank) if direct_draft else None)
    else:
        tree_moe_tp8_2560(
            t.mixed,
            experts,
            s,
            t.local,
            c,
            active=active,
            R=R,
            rank=rank,
            peers=peers if chain else None,
            block_hc=block_hc,
        )
    if block_hc and continuation is not None:
        _early_reduce_2560(c, peers, rank, 1)
        _prefetch_owned_hc_2560(continuation[0][1], rank)
    elif next_hc is not None:
        prefetch_weight(next_hc[0], gl.program_id(0), 132, 336 * 10240 * 2)
    # With direct scatter every CTA has already published all its own
    # tiles. receive() waits on each sender's epoch, so there is no
    # local cross-CTA dependency before the peer reduction.
    if not chain and not direct_draft:
        _sync(c, active)
    if continuation is None:
        exchange_2560(
            c,
            peers,
            rank,
            None if chain or direct_draft else t.local,
            y,
            R,
            1,
            t.residual,
            t.inject,
            active=active,
            CHAIN=chain,
        )
    else:
        follow, projection = continuation
        follow_up = (
            (_stage_chain_up_2560(follow[2], rank), peers, rank) if chain else None
        )
        if not block_hc:
            exchange_2560(
                c,
                peers,
                rank,
                None if chain or direct_draft else t.local,
                t.reduced,
                R,
                1,
                active=active,
                CHAIN=chain,
            )
        mixer_2560(
            c,
            t.residual,
            follow,
            t,
            R,
            10240,
            0,
            True,
            next_projection=projection,
            outgoing=y,
            up_tile=follow_up,
            block_hc=block_hc,
            active=active,
        )


@gluon.jit
def _draft_projection_2560(parts, N: gl.constexpr, R: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    split = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, N, layout=gl.SliceLayout(0, L))
    ptr = parts + split[:, None] * (R * 704) + col[None, :]
    valid = (split[:, None] < 10) & (col[None, :] < (80 if N == 128 else N))
    return gl.sum(gl.load(ptr, valid, 0.0), 0)


@gluon.jit
def _draft_tree_down_2560(t, weight, s):
    for job in range(gl.program_id(0), 4 * 40, gl.num_programs(0)):
        # The shared path and all ten routes contribute to a single
        # 64-column tile. Avoid materializing eleven down projections.
        lane = lanes(128)
        row = job // 40
        tile = job % 40
        a = t.normal.to(gl.pointer_type(gl.int32)) + row * 440
        down = weight.to(gl.pointer_type(gl.int32))
        shared = _draft_down_fragment(a, down, 512, tile, lane, 10, 2560)
        factor = sigmoid(gl.load(t.qkv + 672 + row).to(gl.float32))
        total = ()
        for i in gl.static_range(4):
            total += (shared[i] * factor,)
        for start in range(0, 10, 2):
            for j in gl.static_range(2):
                route = start + j
                expert = gl.load(s.ids + row * 10 + route)
                prob = gl.load(s.probs + row * 10 + route)
                value = _draft_down_fragment(a, down, expert, tile, lane, route, 2560)
                updated = ()
                for i in gl.static_range(4):
                    updated += (total[i] + value[i] * prob,)
                total = updated
        for i in gl.static_range(4):
            n = lane // 32 * 16 + lane % 4 * 2 + i % 2 + i // 2 * 8
            gl.store(t.local + job * 64 + n, total[i], lane % 32 < 4)


@gluon.jit
def draft_moe_2560(c, t, w, s, R: gl.constexpr = 1, draft_send=None):
    gl.static_assert(R == 1 or R == 4)
    pid = gl.program_id(0)
    project_tiles_2560(t.mixed, w[0], None, t.partial, R, 704, 2560, 10, False)
    _sync(c)
    row = pid % R
    parts = t.partial + row * 704
    if pid < R:
        scores = bf(_draft_projection_2560(parts, 512, R))
        _route_top10_2560(scores, s.ids + row * 10, s.probs + row * 10)
    if (pid >= R) & (pid < 2 * R):
        gate = bf(_draft_projection_2560(parts + 512, 128, R))
        up = bf(_draft_projection_2560(parts + 592, 128, R))
        j = gl.arange(0, 128, layout=gate.type.layout)
        gl.store(t.normal + row * 880 + 800 + j, gate * sigmoid(gate) * up, j < 80)
    if (pid >= 2 * R) & (pid < 3 * R):
        weight = _draft_projection_2560(parts + 672, 32, R)
        j = gl.arange(0, 32, layout=weight.type.layout)
        gl.store(t.qkv + 672 + row + j, weight, j == 0)
    _sync(c)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    dense_expert(t.mixed, w[1], s.ids, s.parts, True, R, 2560)
    _sync(c)
    if pid < R * 10:
        sp = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        ptr = s.parts + (pid * 8 + sp[:, None]) * 192 + d[None, :]
        g = bf(gl.sum(gl.load(ptr, d[None, :] < 80, 0.0), 0))
        u = bf(gl.sum(gl.load(ptr + 80, d[None, :] < 80, 0.0), 0))
        gl.store(t.normal + (pid + pid // 10) * 80 + d, g * sigmoid(g) * u, d < 80)
    _sync(c)
    if R == 4:
        _draft_tree_down_2560(t, w[2], s)
    else:
        dense_expert(t.normal, w[2], s.ids, t.partial, False, R, 2560)
        _sync(c)
        if pid < 20:
            i = pid * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, L))
            base = t.partial + i
            v = gl.load(base + 10 * 2560) * sigmoid(gl.load(t.qkv + 672).to(gl.float32))
            for k in gl.static_range(10):
                v += gl.load(base + k * 2560) * gl.load(s.probs + k)
            if draft_send is not None:
                links, sender = draft_send
                _draft_publish_2560(c, links, sender, pid, v, 128, 1)
            else:
                gl.store(t.local + i, v)
