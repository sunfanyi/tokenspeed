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

"""Hyper-connection projection and mixing for TP8 verification and draft."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.exchange import _collect_reply_2560
from tokenspeed_kernel_ppu.ops.monokernel.moe import (
    _store_projection4_2048,
    fragment,
    stage_tile_2048,
)
from tokenspeed_kernel_ppu.ops.monokernel.peer import receive
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _hc_a_offset,
    bf,
    lanes,
    mma,
    mma_rows,
    prefetch_weight,
    sigmoid,
    unpack_fragment,
)
from tokenspeed_kernel_ppu.ops.monokernel.projection import reduce_tiles_2560
from tokenspeed_kernel_ppu.ops.monokernel.sync import _publish, _sync, _sync_first


@gluon.jit
def _hc_up_fragments_2048(weight, tile):
    pid = gl.program_id(0)
    if tile is None:
        w = weight.to(gl.pointer_type(gl.int32))
        direct = ()
        for u in gl.static_range(16):
            direct += (fragment(w, (pid % 128 * 16 + u) * 4),)
        return direct
    else:
        # Defer the wait until the down projection has published its partials.
        gl.ppu.ppu0015.async_copy.wait_group(0)
        gl.barrier()
        # The remaining four CTAs only participate in synchronization here.
        if pid < 128:
            layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
            staged = ()
            for u in gl.static_range(16):
                staged += (unpack_fragment(tile.slice(u * 128, 128).load(layout)),)
        else:
            staged = ((lanes(128) * 0,) * 4,) * 16
        return staged


@gluon.jit
def mix_up_2048(
    low,
    pre,
    normal,
    out,
    R: gl.constexpr,
    packed: gl.constexpr = False,
    draft_pairs: gl.constexpr = False,
    router_input=None,
):
    # Each lane accumulates all four streams in order without a CTA reduction.
    idx = lanes(128)
    lane = idx % 32
    row = lane // 4 % R
    off = lane % 4
    xx = low.to(gl.pointer_type(gl.int32))
    tile = gl.program_id(0)
    if tile < 128:
        n = tile * 16 + idx // 32 * 4 + off
        if R != 16:
            residual = ()
            for v in gl.static_range(4):
                residual += (gl.load(normal + row * 8192 + v * 2048 + n),)
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        for j in gl.static_range(16):
            b = pre[j]
            if R == 16:
                # All warps use the same A tile, with different B tiles.
                a = fragment(xx, j, 0)
                acc = mma(a[0], a[2], b, acc, False, a[1], a[3])
            else:
                ai = xx + (row * 16 + j) * 8 + off
                acc = mma_rows(ai, b, acc, False, 16, False)
        values = ()
        for h in gl.static_range(2 if R == 16 else 1):
            rr = row + 8 * h
            total = gl.full((128,), 0.0, gl.float32, layout=idx.type.layout)
            for v in gl.static_range(4):
                if R == 16:
                    if packed:
                        z_idx = _hc_a_offset(rr, v * 2048 + n)
                    else:
                        z_idx = rr * 8192 + v * 2048 + n
                    z = gl.load(normal + z_idx).to(gl.float32)
                else:
                    z = residual[v].to(gl.float32)
                part = z * sigmoid(bf(acc[v % 2 + v // 2 * 4 + 2 * h]))
                total = total + part
            if draft_pairs:
                # Per K step, place columns (2i, 2i+1, 2i+8, 2i+9)
                # next to one another for a single load in _draft_pair.
                gl.static_assert(R == 4)
                loc = tile * 64 + rr * 16 + n % 8 // 2 * 4 + n % 16 // 8 * 2 + n % 2
            else:
                loc = rr * 2048 + n
            activated = (total * 0.25).to(gl.bfloat16)
            gl.store(out + loc, activated, lane // 4 < R)
            if router_input is not None:
                values += (activated,)
        if router_input is not None:
            # The router consumes the same BF16 values in MMA operand order.
            # Reuse 64 KiB of completed HC-down partials until routing ends.
            gl.static_assert(R == 16)
            for h in gl.static_range(2):
                gl.store(router_input + _hc_a_offset(row + h * 8, n), values[h])


@gluon.jit
def _hc_down(x, w, tmp, R: gl.constexpr, packed: gl.constexpr, HIDDEN: gl.constexpr):
    U: gl.constexpr = 16 if HIDDEN == 2048 else 8
    TILES: gl.constexpr = HIDDEN // 128 + 1
    STEPS: gl.constexpr = HIDDEN // 64
    STRIDE: gl.constexpr = HIDDEN // 8 + 64
    pid = gl.program_id(0)
    idx = lanes(128)
    lane = idx % 32
    off = lane % 4
    row = gl.minimum(lane // 4, 5) if R == 6 else lane // 4 % R
    ordinal = pid * 4 + idx // 32
    split = ordinal // TILES
    n0 = ordinal % TILES * 16 + off * 2
    xx = x.to(gl.pointer_type(gl.int32))
    ww = w.to(gl.pointer_type(gl.int32))
    if packed:
        # One CTA can straddle two split groups.
        L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        i = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
        word = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
        k_base = (pid * 4 + i // 32) // TILES * 128 + i % 32 * 4
        a_tile = xx + k_base[:, None] + word[None, :]
    # 16 K splits times TILES column tiles, packed four per CTA.
    if pid < 4 * TILES:
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        for start in range(0, STEPS, U):
            for j in gl.static_range(U):
                if packed:
                    a = unpack_fragment(gl.load(a_tile + (start + j) * 16 * 128))
                    b = fragment(ww, (pid * STEPS + start + j) * 4)
                    acc = mma(a[0], a[2], b, acc, False, a[1], a[3])
                else:
                    ai = xx + (row * (HIDDEN // 4) + split + (start + j) * 16) * 8 + off
                    # Start activation reads before fetching the weight fragment.
                    a0 = gl.load(ai)
                    a2 = gl.load(ai + 4)
                    b = fragment(ww, (pid * STEPS + start + j) * 4)
                    if R == 16:
                        a1 = gl.load(ai + 8 * (HIDDEN // 4) * 8)
                        a3 = gl.load(ai + 8 * (HIDDEN // 4) * 8 + 4)
                        acc = mma(a0, a2, b, acc, False, a1, a3)
                    else:
                        acc = mma(a0, a2, b, acc, False)
        if R == 16:
            # Each lane's eight accumulators are already in the order needed
            # by the next projection. Adjacent lane records form one stripe.
            even = gl.join(gl.join(acc[0], acc[4]), gl.join(acc[2], acc[6]))
            odd = gl.join(gl.join(acc[1], acc[5]), gl.join(acc[3], acc[7]))
            data = gl.reshape(gl.join(even, odd), (1024,))
            word_slot = gl.arange(0, 1024, layout=gl.BlockedLayout([8], [32], [4], [0]))
            addr = pid * 1024 + word_slot
            gl.store(tmp + addr, gl.convert_layout(data, word_slot.type.layout))
        elif HIDDEN == 2048 and R == 4:
            _store_projection4_2048(tmp, (split * R + row) * STRIDE, n0, lane, acc)
        else:
            for u in gl.static_range(4):
                n = n0 + u % 2 + u // 2 * 8
                gl.store(
                    tmp + (split * R + row) * STRIDE + n,
                    acc[u % 2 + u // 2 * 4],
                    lane // 4 < R,
                )


@gluon.jit
def _reduce_hc_stripes(t, HIDDEN: gl.constexpr):
    TILES: gl.constexpr = HIDDEN // 128 + 1
    pid = gl.program_id(0) - 4 * TILES
    # Each K split has contiguous 16x16 fragments in HC-up order.
    # The readers reduce two 128-value stripes per fragment.
    B: gl.constexpr = 128
    if (pid >= 0) & (pid < 2 * TILES):
        L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
        i = gl.arange(0, B, layout=gl.SliceLayout(0, L))
        split = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
        j = pid * B + i
        v = bf(
            gl.sum(gl.load(t.partial + split[:, None] * (256 * TILES) + j[None, :]), 0)
        )
        if pid < HIDDEN // 64:
            gl.store(t.low + j, v * sigmoid(v))
        else:
            # The last fragment has only four valid injection weights per row.
            lane = j % 256 // 8
            r = lane // 4 + i // 2 % 2 * 8
            q = lane % 4 * 2 + i % 2 + i // 4 % 2 * 8
            gl.store(t.inject + r * 4 + q, 2.0 * sigmoid(v), q < 4)


@gluon.jit
def mixer_2048(
    c,
    x,
    w,
    t,
    R: gl.constexpr,
    WIDTH: gl.constexpr,
    first,
    POST: gl.constexpr,
    next_projection=None,
    prefetched=None,
    router_width: gl.constexpr = 256,
    outgoing=None,
    active: gl.constexpr = None,
    block_hc: gl.constexpr = False,
):
    pid = gl.program_id(0)
    up_tile = prefetched[2] if prefetched is not None else None
    if pid < R * 4:
        r = pid // 4
        b = pid % 4
        d = gl.arange(0, 2048, layout=gl.BlockedLayout([8], [32], [4], [0]))
        if prefetched is not None:
            v, g = prefetched[0], prefetched[1]
        else:
            v = gl.load(x + (first + r) * WIDTH + b * 2048 % WIDTH + d)
            g = gl.load(w[0] + b * 2048 + d)
        v = v.to(gl.float32)
        if POST:
            v = bf(
                v
                + gl.load(t.inject + (first + r) * 4 + b)
                * gl.load(t.reduced + r * 2048 + d).to(gl.float32)
            )
            dst = t.residual if outgoing is None else outgoing
            gl.store(dst + pid * 2048 + d, v)
        inv = gl.rsqrt(gl.sum(v * v, 0) / 2048.0 + 1.0e-6)
        g = g.to(gl.float32)
        if R == 16 and up_tile is not None:
            # Each adjacent BF16 pair stays together in the packed A tile.
            normal = (v * inv * (1.0 + g)).to(gl.bfloat16).to(gl.uint16, bitcast=True)
            lo, hi = gl.split(gl.reshape(normal, (1024, 2)))
            packed = lo.to(gl.uint32) | (hi.to(gl.uint32) << 16)
            j = gl.arange(0, 1024, layout=gl.BlockedLayout([4], [32], [4], [0]))
            pos = _hc_a_offset(r, b * 2048 + 2 * j) // 2
            gl.store(
                t.normal.to(gl.pointer_type(gl.uint32)) + pos,
                gl.convert_layout(packed, j.type.layout),
            )
        else:
            gl.store(t.normal + pid * 2048 + d, v * inv * (1.0 + g))
    mix_normalized_2048(
        c,
        w,
        t,
        R,
        POST and outgoing is None,
        next_projection,
        router_width,
        up_tile,
        handoff=outgoing is not None,
        active=active,
        block_hc=block_hc,
    )


@gluon.jit
def _reduce_hc_2048(partial, low, inject, R: gl.constexpr, FIRST: gl.constexpr = 0):
    # Each of the four warps owns 32 distinct output channels. As in
    # reduce_tiles, all 16 split-K values stay in their original order
    # within one lane. A final CTA handles all four gates for every row.
    pid = gl.program_id(0) - FIRST
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    split = gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    if pid < R * 2:
        col = pid % 2 * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
        row = pid // 2
        base = partial + split[:, None] * R * 320 + row * 320
        value = bf(gl.sum(gl.load(base + col[None, :]), 0))
        gl.store(low + row * 256 + col, value * sigmoid(value))
    if pid == R * 2:
        gate = gl.arange(0, R * 4, layout=gl.SliceLayout(0, layout))
        offset = gate // 4 * 320 + 256 + gate % 4
        gates = gl.load(partial + split[:, None] * R * 320 + offset[None, :])
        gl.store(inject + gate, 2.0 * sigmoid(bf(gl.sum(gates, 0))))


@gluon.jit
def mix_normalized_2048(
    c,
    w,
    t,
    R: gl.constexpr,
    POST: gl.constexpr,
    next_projection=None,
    router_width: gl.constexpr = 256,
    up_tile=None,
    handoff: gl.constexpr = False,
    active: gl.constexpr = None,
    draft_pairs: gl.constexpr = False,
    block_hc: gl.constexpr = False,
):
    pid = gl.program_id(0)
    # Only a staged mixer has a matching producer of packed activations.
    packed: gl.constexpr = R == 16 and up_tile is not None
    # Only the first 68 CTAs produce or consume the down projection.
    # The others can start reading up weights while it runs.
    _sync_first(c, 68)
    _hc_down(t.normal, w[1], t.partial, R, packed, 2048)
    if R == 16:
        # CTAs 0..67 publish without waiting. Let 68..101 load the up
        # weights during the down projection before joining this counter.
        if pid < 68:
            _publish(c + 48, 34, 102, 68)
    elif block_hc:
        # Release HC-down partials before waiting for staged HC-up weights.
        # CTAs 68..76 have no down projection and can prepare their own
        # HC-up fragments while the 68 producers finish.
        gl.static_assert(R == 4)
        if pid < 68:
            _publish(c + 48, 9, 77, FIRST=68)
    else:
        # Two low-rank tiles per row and one CTA for all injection gates.
        if pid < 68:
            _publish(c + 48, 2 * R + 1, 68)
    pre = _hc_up_fragments_2048(w[2], up_tile)
    # Only target post-attention HC has a staged tile and feeds a router.
    stage_router: gl.constexpr = POST and up_tile is not None
    if next_projection is not None and not stage_router:
        if pid >= 68:
            size: gl.constexpr = router_width * 2048 * 2 if POST else 1536 * 2048
            prefetch_weight(next_projection, pid - 68, 64, size)
    if R == 16:
        # Only the 34 reducers wait. All CTAs meet at the subsequent
        # grid barrier before the counter or the partials can be reused.
        if (pid >= 68) & (pid < 102):
            _publish(c + 48, 34, 102, 68)
        _reduce_hc_stripes(t, 2048)
    elif block_hc:
        if (pid >= 68) & (pid < 77):
            _publish(c + 48, 9, 77, FIRST=68)
            _reduce_hc_2048(t.partial, t.low, t.inject, R, FIRST=68)
    else:
        _reduce_hc_2048(t.partial, t.low, t.inject, R)
    _sync(c, active)
    router_input = (
        t.partial.to(gl.pointer_type(gl.bfloat16)) if R == 16 and stage_router else None
    )
    mix_up_2048(t.low, pre, t.normal, t.mixed, R, packed, draft_pairs, router_input)
    if stage_router:
        # HC-up has consumed the tile. Start the 16 KiB BF16 router read
        # before waiting for the other input channels to be published.
        if pid < 64:
            gl.barrier()
            stage_tile_2048(up_tile, next_projection, pid % 4 * 16 + pid // 4, 8)
    # A following launch on this stream already sees every tile and gate.
    if not handoff:
        _sync(c, active)


@gluon.jit
def _chain_tile_2560(pid, rank):
    # Each partner computes all common tiles plus one half of the tail.
    # 132 CTAs -> shared 0..103, then either 104..131 or 132..159.
    # 144 CTAs -> shared 0..127, then either 128..143 or 144..159.
    grid = gl.num_programs(0)
    count = 160 - grid
    return pid + gl.where(pid >= grid - count, (rank % 2) * count, 0)


@gluon.jit
def _stage_chain_up_2560(weight, rank):
    # A CTA owns 20 steps of 2 KiB each. Start the first 16 steps before
    # the TP reduction and finish them while HC-down uses the MMA units.
    layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4, per_phase=1, max_phase=1, order=[1, 0]
    )
    tile = gl.allocate_shared_memory(gl.int32, [2048, 4], layout)
    L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    i = gl.arange(0, 2048, layout=gl.SliceLayout(1, L))
    j = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
    src = (
        weight.to(gl.pointer_type(gl.int32))
        + _chain_tile_2560(gl.program_id(0), rank) * 20 * 512
    )
    gl.ppu.ppu0015.async_copy.async_load(
        tile.slice(0, 2048), src + i[:, None] * 4 + j[None, :]
    )
    gl.ppu.ppu0015.async_copy.commit_group()
    return tile


@gluon.jit
def _chain_up_pre_2560(weight, rank):
    pid = _chain_tile_2560(gl.program_id(0), rank)
    ww = weight.to(gl.pointer_type(gl.int32))
    suffix = ()
    for j in gl.static_range(16, 20):
        suffix += (fragment(ww, (pid * 20 + j) * 4),)
    gl.ppu.ppu0015.async_copy.wait_group(0)
    gl.barrier()
    return suffix


@gluon.jit
def _tail_up_2560(t, R: gl.constexpr, c, info, suffix, handoff: gl.constexpr):
    staged, peers, rank = info
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    count = 160 - grid
    shared = grid - count
    tag = gl.load(c + 1)
    off: gl.constexpr = 212992 + (16384 if handoff else 0)
    idx = lanes(128)
    lane = idx % 32
    row = gl.minimum(lane // 4, R - 1)
    tile = _chain_tile_2560(pid, rank)
    n = tile * 16 + idx // 32 * 4 + lane % 4
    xx = t.low.to(gl.pointer_type(gl.int32)) + row * 160 + lane % 4
    L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
    norm = ()
    for band in gl.static_range(4):
        norm += (gl.load(t.normal + row * 10240 + band * 2560 + n).to(gl.float32),)
    for step in gl.static_range(20):
        if step < 16:
            b = unpack_fragment(staged.slice(step * 128, 128).load(L))
        else:
            b = suffix[step - 16]
        acc = mma_rows(xx + step * 8, b, acc, False, 20, False)
    total = gl.full((128,), 0.0, gl.float32, layout=idx.type.layout)
    for h in gl.static_range(4):
        value = norm[h] * sigmoid(bf(acc[h % 2 + h // 2 * 4]))
        total += value
    out = (total * 0.25).to(gl.bfloat16)
    gl.store(t.mixed + row * 2560 + n, out, lane // 4 < R)
    if pid >= shared:
        peer = gl.load(peers + (rank ^ 1)).to(gl.pointer_type(gl.int64)) + off
        word = (tag.to(gl.int64) << 32) | out.to(gl.uint16, bitcast=True).to(gl.int64)
        gl.atomic_store(
            peer + (pid - shared) * 128 + idx,
            word,
            mask=lane // 4 < R,
            sem="relaxed",
            scope="sys",
        )
    if pid < count:
        # Dedicated readers never send. All producer CTAs are resident.
        me = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + off
        pos = pid * 128 + idx - gl.where(lane // 4 < R, 0, 16)
        data = receive(me + pos, tag)
        val = data.to(gl.uint16).to(gl.bfloat16, bitcast=True)
        peer_tile = shared + (1 - rank % 2) * count + pid
        col = peer_tile * 16 + idx // 32 * 4 + lane % 4
        gl.store(t.mixed + row * 2560 + col, val, lane // 4 < R)


@gluon.jit
def mix_up_2560(
    low, weight, normal, out, R: gl.constexpr, packed: gl.constexpr = False, staged=None
):
    # Each lane accumulates all four streams in order without a CTA reduction.
    idx = lanes(128)
    lane = idx % 32
    row = gl.minimum(lane // 4, 5) if R == 6 else lane // 4 % R
    off = lane % 4
    xx = low.to(gl.pointer_type(gl.int32))
    ww = weight.to(gl.pointer_type(gl.int32))
    staged_layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    for wave in gl.static_range(2):
        if staged is not None and wave == 1:
            tile = gl.program_id(0) + 160 - gl.num_programs(0)
            valid = tile >= gl.num_programs(0)
        else:
            tile = gl.program_id(0) + wave * gl.num_programs(0)
            valid = tile < 160
        if valid:
            acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
            for j in gl.static_range(20):
                if staged is None:
                    b = fragment(ww, (tile * 20 + j) * 4)
                elif wave == 1:
                    b = staged[2][j] if j < 16 else fragment(ww, (tile * 20 + j) * 4)
                elif j < 16:
                    b = unpack_fragment(
                        staged[0].slice(j * 128, 128).load(staged_layout)
                    )
                else:
                    b = staged[1][j - 16]
                if R == 16:
                    # All warps use the same A tile, with different B tiles.
                    a = fragment(xx, j, 0)
                    acc = mma(a[0], a[2], b, acc, False, a[1], a[3])
                else:
                    ai = xx + (row * 20 + j) * 8 + off
                    acc = mma_rows(ai, b, acc, False, 20, False)
            n = tile * 16 + idx // 32 * 4 + off
            for h in gl.static_range(2 if R == 16 else 1):
                rr = row + 8 * h
                total = gl.full((128,), 0.0, gl.float32, layout=idx.type.layout)
                for v in gl.static_range(4):
                    if packed:
                        z_idx = _hc_a_offset(rr, v * 2560 + n)
                    else:
                        z_idx = rr * 10240 + v * 2560 + n
                    z = gl.load(normal + z_idx).to(gl.float32)
                    part = z * sigmoid(bf(acc[v % 2 + v // 2 * 4 + 2 * h]))
                    total = total + part
                gl.store(out + rr * 2560 + n, total * 0.25, lane // 4 < R)


@gluon.jit
def mixer_2560(
    c,
    x,
    w,
    t,
    R: gl.constexpr,
    WIDTH: gl.constexpr,
    first,
    POST: gl.constexpr,
    next_projection=None,
    outgoing=None,
    active: gl.constexpr = None,
    up_tile=None,
    block_hc: gl.constexpr = False,
):
    pid = gl.program_id(0)
    r = pid // 4
    b = pid % 4
    d = gl.arange(0, 4096, layout=gl.BlockedLayout([8], [32], [4], [0]))
    src = x + (first + r) * WIDTH + b * 2560 % WIDTH
    if block_hc:
        # The six-row verifier already published its TP partials. Load the
        # independent HC operands while their reduction is still in flight.
        gl.static_assert(POST and R == 6 and up_tile is not None)
        valid = (pid < R * 4) & (d < 2560)
        raw = gl.load(src + d, valid, 0.0)
        gamma = gl.load(w[0] + b * 2560 + d, valid, 0.0)
        inj = gl.load(t.inject + first * 4 + pid, pid < R * 4, 0.0)
        _collect_reply_2560(
            c, up_tile[1], up_tile[2], t.reduced, 0 if outgoing is None else 1
        )
    if pid < R * 4:
        if not block_hc:
            raw = gl.load(src + d, d < 2560, 0.0)
            gamma = gl.load(w[0] + b * 2560 + d, d < 2560, 0.0)
        g = gamma
        v = raw.to(gl.float32)
        if POST:
            v = bf(
                v
                + (inj if block_hc else gl.load(t.inject + (first + r) * 4 + b))
                * gl.load(t.reduced + r * 2560 + d, d < 2560, 0.0).to(gl.float32)
            )
            dst = t.residual if outgoing is None else outgoing
            gl.store(dst + pid * 2560 + d, v, d < 2560)
        inv = gl.rsqrt(gl.sum(v * v, 0) / 2560.0 + 1.0e-6)
        g = g.to(gl.float32)
        if R == 16:
            # Each adjacent BF16 pair stays together in the packed A tile.
            normal = (v * inv * (1.0 + g)).to(gl.bfloat16).to(gl.uint16, bitcast=True)
            lo, hi = gl.split(gl.reshape(normal, (2048, 2)))
            packed = lo.to(gl.uint32) | (hi.to(gl.uint32) << 16)
            j = gl.arange(0, 2048, layout=gl.BlockedLayout([4], [32], [4], [0]))
            pos = _hc_a_offset(r, b * 2560 + 2 * j) // 2
            gl.store(
                t.normal.to(gl.pointer_type(gl.uint32)) + pos,
                gl.convert_layout(packed, j.type.layout),
                j < 1280,
            )
        else:
            gl.store(t.normal + pid * 2560 + d, v * inv * (1.0 + g), d < 2560)
    mix_normalized_2560(
        c,
        w,
        t,
        R,
        next_projection,
        POST and outgoing is None,
        handoff=outgoing is not None,
        active=active,
        up_tile=up_tile,
        block_hc=block_hc,
    )


@gluon.jit
def _owned_hc_ordinal_2560(local, rank):
    # A receiver recovers every low channel from exactly one TP peer.
    local_tile = local % 6
    return local // 6 * 21 + gl.where(local_tile == 5, 20, local_tile + (rank % 4) * 5)


@gluon.jit
def _prefetch_owned_hc_2560(weight, rank):
    # Each CTA issues a round of 128-byte line hints. Every round
    # covers four 512-byte warp fragments across eight K steps.
    pid = gl.program_id(0)
    if pid < 120:
        idx = lanes(128)
        base = weight.to(gl.pointer_type(gl.int32))
        local = (pid // 5) * 4 + idx // 4 % 4
        ordinal = _owned_hc_ordinal_2560(local, rank)
        k = pid % 5 * 8 + idx // 16
        word = ((ordinal // 4 * 40 + k) * 4 + ordinal % 4) * 128
        gl.inline_asm_elementwise(
            "ppu.prefetch.global.L2 [$1 + 0];",
            constraints="=r,l",
            args=((base + word + idx % 4 * 32).to(gl.int64),),
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )


@gluon.jit
def _sharded_hc_down_2560(x, w, tmp, rank):
    pid = gl.program_id(0)
    if pid < 24:
        idx = lanes(128)
        lane = idx % 32
        off = lane % 4
        row = gl.minimum(lane // 4, 5)
        ordinal = _owned_hc_ordinal_2560(pid * 4 + idx // 32, rank)
        split = ordinal // 21
        n0 = ordinal % 21 * 16 + off * 2
        xx = x.to(gl.pointer_type(gl.int32))
        ww = w.to(gl.pointer_type(gl.int32))
        # Keep the checkpoint's 21-warp K-split packing. Reconstruct
        # the original warp address for the selected tiles.
        L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        i = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
        j = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
        at = _owned_hc_ordinal_2560(pid * 4 + i // 32, rank)
        base = (at // 4 * 160 + at % 4) * 128 + i % 32 * 4
        source = ww + base[:, None] + j[None, :]
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        for start in range(0, 40, 8):
            for step in gl.static_range(8):
                ai = xx + (row * 640 + split + (start + step) * 16) * 8 + off
                a0 = gl.load(ai)
                a2 = gl.load(ai + 4)
                b = unpack_fragment(gl.load(source + (start + step) * 512))
                acc = mma(a0, a2, b, acc, False)
        for u in gl.static_range(4):
            n = n0 + u % 2 + u // 2 * 8
            gl.store(
                tmp + (split * 6 + row) * 384 + n,
                acc[u % 2 + u // 2 * 4],
                lane // 4 < 6,
            )


@gluon.jit
def _exchange_hc_low_2560(c, t, peers, rank, handoff: gl.constexpr):
    # HC-up uses at most 28 * 128 words per 16384-word bank. The upper
    # half is reserved for low stripes. The producer ID is part of
    # the offset, giving every writer disjoint epoch-tagged words.
    offset: gl.constexpr = 212992 + 8192 + (16384 if handoff else 0)
    pid = gl.program_id(0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    pair = gl.arange(0, 32, layout=gl.SliceLayout(0, L))
    # Each rank finishes reading its low channels at the following grid
    # fence before publishing the next TP result. The subsequent TP
    # reduction observes all senders before this bank can be reused.
    epoch = gl.load(c + 1)
    reducer = pid - 60
    if (reducer >= 0) & (reducer < 18):
        row = reducer % 6
        block = reducer // 6
        is_gate = block == 2
        base = gl.where(is_gate, 320, (rank % 4) * 5 * 16 + block * 64)
        n = gl.where(is_gate, 4, 80 - block * 64)
        s = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
        ptr = t.partial + s[:, None] * 2304 + row * 384 + base + d[None, :]
        val = bf(gl.sum(gl.load(ptr, d[None, :] < n, 0.0), 0))
        if is_gate:
            gl.store(t.inject + row * 4 + d, 2.0 * sigmoid(val), d < 4)
        else:
            low = (val * sigmoid(val)).to(gl.bfloat16)
            gl.store(t.low + row * 320 + base + d, low, d < n)
            # Preserve the BF16 payloads exactly. Each system-scope
            # atomic carries two adjacent channels and their shared epoch.
            adjacent: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
            bits = gl.convert_layout(low.to(gl.uint16, bitcast=True), adjacent)
            lo, hi = gl.split(gl.reshape(bits, (32, 2)))
            payload = lo.to(gl.uint32) | (hi.to(gl.uint32) << 16)
            data = gl.convert_layout(payload, pair.type.layout)
            word = (epoch.to(gl.int64) << 32) | (data.to(gl.int64) & 0xFFFFFFFF)
            target = offset + ((rank % 4) * 12 + reducer) * 32
            for hop in gl.static_range(1, 4):
                peer = gl.load(peers + (rank ^ hop)).to(gl.pointer_type(gl.int64))
                gl.atomic_store(
                    peer + target + pair,
                    word,
                    mask=pair < n // 2,
                    sem="relaxed",
                    scope="sys",
                )
    if (pid >= 84) & (pid < 120):
        slot = pid - 84
        owner_id = rank ^ (1 + slot // 12)
        row_peer = slot % 6
        part = slot % 12 // 6
        n_peer = 40 - part * 32
        me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
        inbox = offset + (owner_id % 4 * 12 + slot % 12) * 32
        pos = gl.where(pair < n_peer, pair, 0)
        word = receive(me + inbox + pos, epoch)
        dest = row_peer * 160 + (owner_id % 4) * 40 + part * 32
        gl.store(
            t.low.to(gl.pointer_type(gl.uint32)) + dest + pair,
            word.to(gl.uint32),
            pair < n_peer,
        )


@gluon.jit
def mix_normalized_2560(
    c,
    w,
    t,
    R: gl.constexpr,
    next_projection=None,
    POST: gl.constexpr = False,
    handoff: gl.constexpr = False,
    active: gl.constexpr = None,
    up_tile=None,
    block_hc: gl.constexpr = False,
):
    pid = gl.program_id(0)
    # The full HC-down computes 21 fragments in each of 16 K splits.
    # The other CTAs can prefetch HC up while the producers prepare HC down.
    if up_tile is None and pid >= 84:
        prefetch_weight(w[2], pid - 84, 48, 320 * 10240 * 2)
    if block_hc:
        # Only the normalizers supply t.normal. The full grid fence
        # before HC-up retires all participants before counter reuse.
        gl.static_assert(R == 6 and up_tile is not None)
        _sync_first(c, 24)
        _sharded_hc_down_2560(t.normal, w[1], t.partial, up_tile[2])
        if pid < 24:
            _publish(c + 48, 18, 42, FIRST=60)
    else:
        _sync_first(c, 84)
        _hc_down(t.normal, w[1], t.partial, R, R == 16, 2560)
    if up_tile is not None:
        # Non-producers skip _sync_first and _hc_down. They arrive here
        # while the producers are still computing partials.
        suffix = _chain_up_pre_2560(w[2], up_tile[2])
    if block_hc:
        # CTAs 60..77 can preload the HC-up suffix while CTAs 0..23
        # compute HC-down. Only the dedicated reducers wait.
        if (pid >= 60) & (pid < 78):
            _publish(c + 48, 18, 42, FIRST=60)
        _exchange_hc_low_2560(c, t, up_tile[1], up_tile[2], handoff)
    elif R == 16:
        if pid < 126:
            _publish(c + 48, 42, 126, 84)
        _reduce_hc_stripes(t, 2560)
    else:
        if pid < 84:
            _publish(c + 48, R * 6, 84)
        reduce_tiles_2560(t.partial, t.low, None, None, R, 384, 16, t.inject)
    if next_projection is not None:
        if POST:
            prefetch_weight(next_projection, pid, 132, 512 * 2560 * 2)
        else:
            prefetch_weight(next_projection, pid, 132, 2048 * 2560)
    _sync(c, active)
    if up_tile is not None:
        _tail_up_2560(t, R, c, up_tile, suffix, handoff)
    else:
        mix_up_2560(t.low, w[2], t.normal, t.mixed, R, R == 16)
    if not handoff:
        _sync(c, active)
