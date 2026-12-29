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

"""TP8 residual, token and embedding exchanges."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.layout import (
    QWEN4,
    QWEN38,
    VERIFY_EPOCH_WORDS,
)
from tokenspeed_kernel_ppu.ops.monokernel.moe import stage_tile_2048
from tokenspeed_kernel_ppu.ops.monokernel.peer import begin, exchange_argmax, receive
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _bf16_key,
    bf,
    lanes,
    prefetch_weight,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import (
    _publish,
    _sync,
    grid_sync,
    wait_tag,
)

_VERIFY_MAX_OFFSET_2048 = gl.constexpr(QWEN4.verify_max)


_VERIFY_EPOCH_WORDS = gl.constexpr(VERIFY_EPOCH_WORDS)


_EMBED_OFFSET_2048 = gl.constexpr(QWEN4.embedding)


_VERIFY_MAX_OFFSET_2560 = gl.constexpr(QWEN38.verify_max)


_EMBED_OFFSET_2560 = gl.constexpr(QWEN38.embedding)


@gluon.jit
def exchange_2048(
    c,
    peers,
    rank,
    src,
    dst,
    R: gl.constexpr,
    PHASE: gl.constexpr,
    xs=None,
    ws=None,
    residual=None,
    inject=None,
    post_hc=None,
    next_hc=None,
    WIDTH: gl.constexpr = 8192,
    active: gl.constexpr = None,
    REGISTER_PAIR: gl.constexpr = False,
):
    # Pair the epoch and two BF16 lanes in one system-scope publication.
    tag = gl.load(c + 1)
    me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
    L: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [4, 1] if R >= 4 else [2, 2], [1, 0]
    )
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    # Adjacent lanes publish adjacent 64-bit words. Keep the same column
    # layout in project_o so the split reduction feeds the peer stores directly.
    B: gl.constexpr = R * 8 if R >= 4 else 64
    d = gl.arange(0, B, layout=gl.SliceLayout(0, L))
    job = gl.program_id(0)
    write_streams: gl.constexpr = PHASE == 1 and post_hc is None
    if post_hc is not None:
        channels = gl.arange(0, 2048, layout=gl.BlockedLayout([8], [32], [4], [0]))
        stream = gl.full((2048,), 0.0, gl.bfloat16, layout=channels.type.layout)
        norm = stream
        # The next HC consumes exactly 128 tiles for either verify width.
        gl.static_assert(R == 4 or R == 16)
        layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=4, per_phase=1, max_phase=1, order=[1, 0]
        )
        up_tile = gl.allocate_shared_memory(gl.int32, [2048, 4], layout)
    if job < R * (1024 // B):
        i = job * B + d
        row = job // (1024 // B)
        dst_i = i
        if PHASE == 0 and ws is not None:
            # Publish contiguous words. Restore row-major order only at the
            # destination, using the same lane mapping as project_o.
            if R == 16:
                # project_o joins the MMA fragments as [0, 2, 4, 6].
                row = d // 16 + d % 2 * 8
                pair = job * 8 + d // 2 % 2 * 4 + d // 4 % 4
            else:
                gl.static_assert(R == 4)
                row = d // 4 % 4
                pair = job * 8 + d // 16 * 4 + d % 4
            dst_i = row * 1024 + pair
            scale = gl.load(xs + row)
            x, y = src
            x *= scale * gl.load(ws + pair * 2)
            y *= scale * gl.load(ws + pair * 2 + 1)
        elif REGISTER_PAIR:
            x, y = src
        else:
            x = gl.load(src + i * 2).to(gl.float32)
            y = gl.load(src + i * 2 + 1).to(gl.float32)
        lo = x.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        hi = y.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        word = (tag.to(gl.int64) << 32) | (hi << 16) | lo
        if R == 16:
            # Each of eight peers reduces 16 pairs. Keep the first three
            # 4-row channels free for the chain and draft. Each tree phase
            # has one 16K-word input buffer and one 16K-word reply buffer.
            ix = lanes(128)
            rs_offset = 3 * 8 * 4096 + PHASE * (2 * 16384) + job * 128
            owner = gl.load(peers + ix // 16).to(gl.pointer_type(gl.int64))
            # Pair ranks (0,4), (1,5), ... inside each warp to preserve
            # the original eight-way FP32 reduction order.
            sender = rank % 4 * 2 + rank // 4
            gl.atomic_store(
                owner + rs_offset + sender * 16 + ix % 16,
                gl.convert_layout(word, ix.type.layout),
                sem="relaxed",
                scope="sys",
            )
            # An early snapshot overlaps the local IPC loads with HC staging.
            # Poll stale epochs only after all four warps have published.
            M: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
            peer_id = gl.arange(0, 8, layout=gl.SliceLayout(1, M))
            stripe = gl.arange(0, 16, layout=gl.SliceLayout(0, M))
            addr = me + rs_offset + peer_id[:, None] * 16 + stripe[None, :]
            initial = gl.atomic_load(addr, sem="relaxed", scope="sys")
        else:
            targets = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64))
            gl.atomic_store(
                targets[:, None] + (PHASE * 8 + rank) * 4096 + i[None, :],
                word[None, :] + u[:, None].to(gl.int64) * 0,
                sem="relaxed",
                scope="sys",
            )
        if post_hc is not None:
            if job < R * 4:
                offset = job // 4 * WIDTH + job % 4 * 2048 % WIDTH
                stream = gl.load(residual + offset + channels)
                norm = gl.load(post_hc[0] + job % 4 * 2048 + channels)
        # A chained mixer stages its up tiles directly in shared memory.
        if next_hc is not None:
            prefetch_weight(next_hc[0] + 8192 * 144, job, 128, 8192 * 128 * 2)
            if next_hc[1] is not None:
                prefetch_weight(next_hc[1] + 8192 * 128, job, 128, 8192 * 128 * 2)
        if write_streams:
            residual_tiles = ()
            for h in gl.static_range(4):
                n = (row * 4 + h) * 2048 + i * 2 % 2048
                residual_tiles += (
                    (
                        gl.load(inject + row * 4 + h),
                        gl.load(residual + n).to(gl.float32),
                        gl.load(residual + n + 1).to(gl.float32),
                    ),
                )
        # Copy the independent up weights while peers publish their tiles.
        if post_hc is not None:
            stage_tile_2048(up_tile, post_hc[2], job, 16)
        gl.barrier()
        if R == 16:
            data = wait_tag(addr.to(gl.int64), initial, tag).to(gl.int32)
            # One rank reduction for both BF16 channels. The two columns
            # retain their independent FP32 sums and original rank order.
            low = (data << 16).to(gl.float32, bitcast=True)
            high = (data & -65536).to(gl.float32, bitcast=True)
            joined = gl.sum(gl.join(low, high), 0)
            q0, q1 = gl.split(joined)
            v0 = gl.convert_layout(q0, stripe.type.layout)
            v1 = gl.convert_layout(q1, stripe.type.layout)
            b0 = v0.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
            b1 = v1.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
            reply = (tag.to(gl.int64) << 32) | (b1 << 16) | b0
            target = gl.load(peers + (rank + peer_id) % 8).to(gl.pointer_type(gl.int64))
            gl.atomic_store(
                target[:, None] + rs_offset + 16384 + rank * 16 + stripe[None, :],
                reply[None, :] + peer_id[:, None].to(gl.int64) * 0,
                sem="relaxed",
                scope="sys",
            )
            gl.barrier()
            v = receive(me + rs_offset + 16384 + ix, tag).to(gl.int32)
            if post_hc is not None:
                # The reduction already returned two adjacent BF16 channels.
                # Keep one word per lane through the local publication.
                if PHASE == 0 and ws is not None:
                    reply_row = ix // 16 + ix % 2 * 8
                    reply_pair = job * 8 + ix // 2 % 2 * 4 + ix // 4 % 4
                    reply_index = reply_row * 1024 + reply_pair
                else:
                    reply_index = job * 128 + ix
                gl.store(dst.to(gl.pointer_type(gl.int32)) + reply_index, v)
            else:
                a0 = gl.convert_layout(
                    (v << 16).to(gl.float32, bitcast=True), d.type.layout
                )
                a1 = gl.convert_layout(
                    (v & -65536).to(gl.float32, bitcast=True), d.type.layout
                )
        else:
            v = receive(me + (PHASE * 8 + u[:, None]) * 4096 + i[None, :], tag).to(
                gl.int32
            )
            # Reduce the two independent lanes together in the original rank order.
            low = (v << 16).to(gl.float32, bitcast=True)
            high = (v & -65536).to(gl.float32, bitcast=True)
            q0, q1 = gl.split(gl.sum(gl.join(low, high), 0))
            a0 = gl.convert_layout(q0, d.type.layout)
            a1 = gl.convert_layout(q1, d.type.layout)
        if write_streams:
            for h in gl.static_range(4):
                n = (row * 4 + h) * 2048 + i * 2 % 2048
                weight, y0, y1 = residual_tiles[h]
                gl.store(dst + n, y0 + weight * bf(a0))
                gl.store(dst + n + 1, y1 + weight * bf(a1))
        elif R != 16:
            # t.reduced has consecutive BF16 pairs in both projections.
            v0 = a0.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
            v1 = a1.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
            gl.store(dst.to(gl.pointer_type(gl.uint32)) + dst_i, v0 | (v1 << 16))
        elif post_hc is None:
            gl.store(dst + dst_i * 2, a0)
            gl.store(dst + dst_i * 2 + 1, a1)
    if R == 16 and not write_streams:
        # Only CTAs 0..127 wrote reply tiles. The first 64 consume them
        # in the mixer, and the full grid rejoins before HC-up.
        if job < 128:
            _publish(c + 16, 64, 128)
    elif not write_streams:
        # Only the four residual streams per row need the reduced output.
        _publish(c + 16, R * 4, active)
    if post_hc is not None:
        return stream, norm, up_tile


@gluon.jit
def _exchange_chain_2048(
    peers, rank, peak, tag, offset, candidates, predict, length, path
):
    # The four row CTAs publish their peaks concurrently. Rank zero sends
    # the three proposals alongside them, so every peer decides on its data
    # even when the incoming draft IDs disagree. No second collective.
    row = gl.program_id(0)
    u = lanes(8)
    dest = gl.load(peers + u).to(gl.pointer_type(gl.int64)) + offset
    high = tag.to(gl.int64) << 32
    if rank == 0:
        draft = gl.load(candidates + row + 1, row < 3, 0)
        gl.atomic_store(
            dest + 32 + row,
            (high | draft.to(gl.uint32).to(gl.int64)) + u.to(gl.int64) * 0,
            sem="relaxed",
            scope="sys",
        )
    gl.atomic_store(
        dest + row * 8 + rank,
        (high | peak.to(gl.uint32).to(gl.int64)) + u.to(gl.int64) * 0,
        sem="relaxed",
        scope="sys",
    )
    gl.barrier()
    if row == 0:
        # All four CTAs are resident. Receive the four rows on one CTA to
        # reduce the accepted prefix without a second grid synchronization.
        local = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
        L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        r = gl.arange(0, 4, layout=gl.SliceLayout(1, L))
        p = gl.arange(0, 8, layout=gl.SliceLayout(0, L))
        keys = receive(local + r[:, None] * 8 + p[None, :], tag).to(gl.int32)
        values = keys & -65536
        best = gl.max(values, 1)
        indices = p[None, :] * 31040 + 31039 - (keys & 65535)
        token = gl.min(gl.where(values == best[:, None], indices, 248320), 1)
        token = gl.where(best == -2147483648, -1, token)
        proposal = receive(local + 32 + r, tag).to(gl.int32)
        n = gl.min(gl.where((r < 3) & (proposal != token), r + 1, 4), 0)
        gl.store(predict + r, token)
        gl.store(length, n)
        gl.store(path + r, gl.where(r < n, r, -1))


@gluon.jit(do_not_specialize=["rank"])
def qwen4_verify_argmax_tp8(
    c,
    peers,
    rank,
    logits,
    partial,
    tokens,
    R: gl.constexpr = 4,
    candidates=None,
    length=None,
    path=None,
):
    begin(c)
    pid = gl.program_id(0)
    gl.static_assert(R == 4 or R == 16)
    tiles: gl.constexpr = 128 // R
    width: gl.constexpr = 32768 // tiles
    row = pid // tiles
    j = pid % tiles * width + lanes(width)
    scores = gl.load(logits + row * 31040 + j, j < 31040, 0.0).to(gl.float32)
    valid = (j < 31040) & (scores == scores)
    key = _bf16_key(scores, j, 31039)
    gl.store(partial + pid, gl.max(gl.where(valid, key, -2147483648), 0))
    _sync(c)
    if pid < R:
        peak = gl.max(gl.load(partial + pid * tiles + lanes(tiles)), 0)
        tag = gl.load(c + 1)
        # Ping-pong between epochs so a fast rank cannot overwrite a word
        # that another rank is still reading from the previous launch.
        offset = _VERIFY_MAX_OFFSET_2048 + (tag & 1) * _VERIFY_EPOCH_WORDS
        if candidates is None:
            token = exchange_argmax(peers, rank, peak, tag, offset + pid * 8)
            gl.store(tokens + pid, token)
        else:
            gl.static_assert(R == 4)
            _exchange_chain_2048(
                peers, rank, peak, tag, offset, candidates, tokens, length, path
            )


@gluon.jit(do_not_specialize=["rank"])
def qwen4_embedding_tp8(
    epochs, peers, rank, x, output, B: gl.constexpr, R: gl.constexpr = 4
):
    # Each CTA owns a fixed slice and advances its own generation. Each
    # rank publishes before reading all eight contributors for that slice.
    pid = gl.program_id(0)
    tag = gl.load(epochs + pid) + 1
    gl.static_assert(R == 4 or R == 16)
    width: gl.constexpr = B * (R // 4)
    offset = _EMBED_OFFSET_2048 + (tag & 1) * 8 * 16384
    me = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
    L: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [128 // width, width // 32], [1, 0]
    )
    r = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    i = pid * width + gl.arange(0, width, layout=gl.SliceLayout(0, L))
    src = x.to(gl.pointer_type(gl.uint32))
    data = gl.load(src + i).to(gl.int64)
    word = (tag.to(gl.int64) << 32) | data
    targets = gl.load(peers + (rank + r) % 8).to(gl.pointer_type(gl.int64)) + offset
    gl.atomic_store(
        targets[:, None] + rank * 16384 + i[None, :],
        word[None, :] + r[:, None].to(gl.int64) * 0,
        sem="relaxed",
        scope="sys",
    )
    gl.barrier()
    v = receive(me + r[:, None] * 16384 + i[None, :], tag).to(gl.int32)
    a0 = gl.sum((v << 16).to(gl.float32, bitcast=True), 0)
    a1 = gl.sum((v & -65536).to(gl.float32, bitcast=True), 0)
    gl.store(output + i * 2, a0)
    gl.store(output + i * 2 + 1, a1)
    gl.barrier()
    gl.store(epochs + pid, tag)


@gluon.jit
def exchange_2560(
    c,
    peers,
    rank,
    src,
    dst,
    R: gl.constexpr,
    PHASE: gl.constexpr,
    residual=None,
    inject=None,
    active: gl.constexpr = None,
    CHAIN: gl.constexpr = False,
):
    # Pair the epoch and two BF16 lanes in one system-scope publication.
    tag = gl.load(c + 1)
    me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
    L: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [4, 1] if R >= 4 else [2, 2], [1, 0]
    )
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    B: gl.constexpr = 256 if R == 16 else (128 if CHAIN else 64)
    d = lanes(B) if CHAIN else gl.arange(0, B, layout=gl.SliceLayout(0, L))
    write_streams: gl.constexpr = inject is not None
    for original in range(gl.program_id(0), R * (1280 // B), gl.num_programs(0)):
        if CHAIN and not write_streams:
            # The four normalizers of each row also produce that row's
            # first four stripes; the next 6*R CTAs supply its other six.
            extra = original - R * 4
            job = gl.where(
                original < R * 4,
                original // 4 * 10 + original % 4,
                extra // 6 * 10 + extra % 6 + 4,
            )
        else:
            job = original
        i = job * B + d
        row = job // (1280 // B)
        if src is not None:
            x = gl.load(src + i * 2).to(gl.float32)
            y = gl.load(src + i * 2 + 1).to(gl.float32)
            lo = x.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
            hi = y.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
            word = (tag.to(gl.int64) << 32) | (hi << 16) | lo
        if R == 16 or CHAIN:
            # Each peer reduces 16 pairs per stripe. Keep the first three
            # direct channels free for the draft. Each reduction phase
            # has one 20K-word input buffer and one 20K-word reply buffer.
            ix = lanes(B)
            rs_offset = 3 * 8 * 5120 + PHASE * (2 * 20480) + job * B
            if src is not None:
                owner = gl.load(peers + ix // 16 % 8).to(gl.pointer_type(gl.int64))
                # Pair ranks (0,4), (1,5), ... inside each warp to preserve
                # the original eight-way FP32 reduction order.
                sender = rank % 4 * 2 + rank // 4
                gl.atomic_store(
                    owner + rs_offset + (ix // 128) * 128 + sender * 16 + ix % 16,
                    gl.convert_layout(word, ix.type.layout),
                    sem="relaxed",
                    scope="sys",
                )
        elif src is not None:
            targets = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64))
            gl.atomic_store(
                targets[:, None] + (PHASE * 8 + rank) * 5120 + i[None, :],
                word[None, :] + u[:, None].to(gl.int64) * 0,
                sem="relaxed",
                scope="sys",
            )
        if write_streams:
            residual_tiles = ()
            for h in gl.static_range(4):
                n = (row * 4 + h) * 2560 + i * 2 % 2560
                residual_tiles += (
                    (
                        gl.load(inject + row * 4 + h),
                        gl.load(residual + n).to(gl.float32),
                        gl.load(residual + n + 1).to(gl.float32),
                    ),
                )
        gl.barrier()
        if R == 16 or CHAIN:
            # One load per lane, two rank contributions in each warp.
            M: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
            peer_id = gl.arange(0, 8, layout=gl.SliceLayout(1, M))
            stripe = gl.arange(0, 16, layout=gl.SliceLayout(0, M))
            # Preserve the rank-pair reduction order within each half tile.
            for half in gl.static_range(B // 128):
                addr = (
                    me
                    + rs_offset
                    + half * 128
                    + peer_id[:, None] * 16
                    + stripe[None, :]
                )
                data = receive(addr, tag).to(gl.int32)
                v0 = gl.sum((data << 16).to(gl.float32, bitcast=True), 0)
                v1 = gl.sum((data & -65536).to(gl.float32, bitcast=True), 0)
                b0 = v0.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
                b1 = v1.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
                reply = (tag.to(gl.int64) << 32) | (b1 << 16) | b0
                target = gl.load(peers + (rank + peer_id) % 8).to(
                    gl.pointer_type(gl.int64)
                )
                gl.atomic_store(
                    target[:, None]
                    + rs_offset
                    + half * 128
                    + 20480
                    + rank * 16
                    + stripe[None, :],
                    reply[None, :] + peer_id[:, None].to(gl.int64) * 0,
                    sem="relaxed",
                    scope="sys",
                )
            gl.barrier()
            v = receive(me + rs_offset + 20480 + ix, tag).to(gl.int32)
            a0 = gl.convert_layout(
                (v << 16).to(gl.float32, bitcast=True), d.type.layout
            )
            a1 = gl.convert_layout(
                (v & -65536).to(gl.float32, bitcast=True), d.type.layout
            )
        else:
            v = receive(me + (PHASE * 8 + u[:, None]) * 5120 + i[None, :], tag).to(
                gl.int32
            )
            a0 = gl.sum((v << 16).to(gl.float32, bitcast=True), 0)
            a1 = gl.sum((v & -65536).to(gl.float32, bitcast=True), 0)
        if write_streams:
            for h in gl.static_range(4):
                n = (row * 4 + h) * 2560 + i * 2 % 2560
                weight, y0, y1 = residual_tiles[h]
                gl.store(dst + n, y0 + weight * bf(a0))
                gl.store(dst + n + 1, y1 + weight * bf(a1))
        else:
            gl.store(dst + i * 2, a0)
            gl.store(dst + i * 2 + 1, a1)
            if CHAIN:
                # Every reduction owner publishes two packed BF16 halves.
                # Only the four readers of this row wait for its ten
                # stripes. All 10*R participants subsequently rendezvous at
                # the first mixer fence before reusing the row counters.
                arrival = c + 20 + row
                if original < R * 4:
                    step = gl.where(original % 4 == 0, 2147483647 - 8, 1)
                    grid_sync(arrival.to(gl.int64), step)
                else:
                    gl.barrier()
                    gl.atomic_add(arrival, 1, sem="release", scope="gpu")
    if not write_streams and not CHAIN:
        if R == 1 and src is None:
            # Only four normalization CTAs read this row. Each of the
            # twenty receive CTAs joins _sync_first(c, 84) before HC
            # can reuse partials or the next phase can use this counter.
            if gl.program_id(0) < 20:
                _publish(c + 20, 4, 20)
        else:
            _sync(c, active)


@gluon.jit(do_not_specialize=["rank"])
def qwen38_verify_argmax_tp8(
    c, peers, rank, logits, partial, tokens, R: gl.constexpr = 4
):
    begin(c)
    pid = gl.program_id(0)
    gl.static_assert(R == 4 or R == 16)
    tiles: gl.constexpr = 128 // R
    width: gl.constexpr = 32768 // tiles
    row = pid // tiles
    j = pid % tiles * width + lanes(width)
    scores = gl.load(logits + row * 31040 + j, j < 31040, 0.0).to(gl.float32)
    valid = (j < 31040) & (scores == scores)
    key = _bf16_key(scores, j, 31039)
    gl.store(partial + pid, gl.max(gl.where(valid, key, -2147483648), 0))
    _sync(c)
    if pid < R:
        peak = gl.max(gl.load(partial + pid * tiles + lanes(tiles)), 0)
        tag = gl.load(c + 1)
        # Ping-pong between epochs so a fast rank cannot overwrite a word
        # that another rank is still reading from the previous launch.
        offset = _VERIFY_MAX_OFFSET_2560 + (tag & 1) * _VERIFY_EPOCH_WORDS + pid * 8
        gl.store(tokens + pid, exchange_argmax(peers, rank, peak, tag, offset))


@gluon.jit
def _early_reduce_2560(c, peers, rank, PHASE: gl.constexpr):
    # Enter directly after publishing the local output, before this
    # CTA's HC prefetches. At 144 CTAs all 24 idle MoE slots help here.
    job = gl.program_id(0) - (gl.num_programs(0) - 60)
    if job >= 0:
        tag = gl.load(c + 1)
        me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
        start = 3 * 8 * 5120 + PHASE * (2 * 20480) + job * 128
        gl.barrier()
        # Preserve the exact rank-pair arrangement from exchange().
        M: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
        peer_id = gl.arange(0, 8, layout=gl.SliceLayout(1, M))
        stripe = gl.arange(0, 16, layout=gl.SliceLayout(0, M))
        data = receive(me + start + peer_id[:, None] * 16 + stripe[None, :], tag).to(
            gl.int32
        )
        v0 = gl.sum((data << 16).to(gl.float32, bitcast=True), 0)
        v1 = gl.sum((data & -65536).to(gl.float32, bitcast=True), 0)
        b0 = v0.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        b1 = v1.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        reply = (tag.to(gl.int64) << 32) | (b1 << 16) | b0
        target = gl.load(peers + (rank + peer_id) % 8).to(gl.pointer_type(gl.int64))
        gl.atomic_store(
            target[:, None] + start + 20480 + rank * 16 + stripe[None, :],
            reply[None, :] + peer_id[:, None].to(gl.int64) * 0,
            sem="relaxed",
            scope="sys",
        )


@gluon.jit
def _collect_reply_2560(c, peers, rank, reduced, PHASE: gl.constexpr):
    pid = gl.program_id(0)
    offset: gl.constexpr = 3 * 8 * 5120 + PHASE * (2 * 20480) + 20480
    if pid < 60:
        extra = pid - 24
        job = gl.where(
            pid < 24, pid // 4 * 10 + pid % 4, extra // 6 * 10 + extra % 6 + 4
        )
        tag = gl.load(c + 1)
        me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
        at = job * 128 + lanes(128)
        packed = receive(me + offset + at, tag).to(gl.int32)
        gl.store(reduced.to(gl.pointer_type(gl.int32)) + at, packed)
        arrival = c + 20 + job // 10
        if pid < 24:
            step = gl.where(pid % 4 == 0, 2147483647 - 8, 1)
            grid_sync(arrival.to(gl.int64), step)
        else:
            gl.barrier()
            gl.atomic_add(arrival, 1, sem="release", scope="gpu")


@gluon.jit(do_not_specialize=["rank"])
def qwen38_embedding_tp8(
    epochs, peers, rank, x, output, B: gl.constexpr, R: gl.constexpr = 4
):
    # Each CTA owns a fixed slice and advances its own generation. Each
    # rank publishes before reading all eight contributors for that slice.
    gl.static_assert(R == 4 or R == 6 or R == 16)
    width: gl.constexpr = 64 if R == 6 else B * (R // 4)
    for pid in range(gl.program_id(0), R * 1280 // width, gl.num_programs(0)):
        tag = gl.load(epochs + pid) + 1
        offset = _EMBED_OFFSET_2560 + (tag & 1) * 8 * 20480
        me = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
        L: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 32], [128 // width, width // 32], [1, 0]
        )
        r = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        i = pid * width + gl.arange(0, width, layout=gl.SliceLayout(0, L))
        src = x.to(gl.pointer_type(gl.uint32))
        data = gl.load(src + i).to(gl.int64)
        word = (tag.to(gl.int64) << 32) | data
        targets = gl.load(peers + (rank + r) % 8).to(gl.pointer_type(gl.int64)) + offset
        gl.atomic_store(
            targets[:, None] + rank * 20480 + i[None, :],
            word[None, :] + r[:, None].to(gl.int64) * 0,
            sem="relaxed",
            scope="sys",
        )
        gl.barrier()
        v = receive(me + r[:, None] * 20480 + i[None, :], tag).to(gl.int32)
        a0 = gl.sum((v << 16).to(gl.float32, bitcast=True), 0)
        a1 = gl.sum((v & -65536).to(gl.float32, bitcast=True), 0)
        gl.store(output + i * 2, a0)
        gl.store(output + i * 2 + 1, a1)
        gl.barrier()
        gl.store(epochs + pid, tag)
