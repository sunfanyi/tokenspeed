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

"""Single-request BF16 NextN decode with a vocabulary-parallel head."""

from typing import NamedTuple

import torch
from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.epilogue import finish_2048, finish_2560
from tokenspeed_kernel_ppu.ops.monokernel.hc import (
    mix_normalized_2048,
    mix_normalized_2560,
    mixer_2048,
    mixer_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.layout import QWEN4
from tokenspeed_kernel_ppu.ops.monokernel.moe import fragment, stage_tile_2048
from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
from tokenspeed_kernel_ppu.ops.monokernel.peer import begin, exchange_argmax, receive
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _hc_a_offset,
    _int_product,
    _signed_byte,
    bf,
    lanes,
    mma,
    prefetch_weight,
    unpack_fragment,
)
from tokenspeed_kernel_ppu.ops.monokernel.projection import (
    project_tiles_2048,
    project_tiles_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.qsa import attention_2048, attention_2560
from tokenspeed_kernel_ppu.ops.monokernel.sync import _publish, _sync

_DRAFT_MAX_OFFSET = gl.constexpr(QWEN4.draft_max)


@gluon.jit
def _publish_embedding(
    peers, rank, embedding, tok, tag, job, ROWS: gl.constexpr, HIDDEN: gl.constexpr
):
    # Phase 2 follows the two TP reductions in the peer buffer.
    pairs: gl.constexpr = HIDDEN // 2
    pitch: gl.constexpr = pairs * (16 if ROWS > 4 else 4)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    i = job * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    src = embedding.to(gl.pointer_type(gl.uint32))
    word = gl.load(src + (tok % 31040) * pairs + i % pairs)
    payload = (tag.to(gl.int64) << 32) | (word.to(gl.int64) & 0xFFFFFFFF)
    targets = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64))
    gl.atomic_store(
        targets[:, None] + (16 + rank) * pitch + i[None, :],
        payload[None, :] + u[:, None].to(gl.int64) * 0,
        sem="relaxed",
        scope="sys",
    )


@gluon.jit
def _receive_embedding_2048(peers, rank, ids, t, tag, ROWS: gl.constexpr):
    pid = gl.program_id(0)
    for wave in gl.static_range(2 if ROWS == 16 else 1):
        job = pid + wave * gl.num_programs(0)
        if job < ROWS * 16:
            tok = gl.load(ids + job // 16)
            owner = tok // 31040
            i = job * 64 + lanes(64)
            if (tok >= 0) & (owner < 8):
                me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
                gl.barrier()
                msg = receive(
                    me + (16 + owner) * (16384 if ROWS == 16 else 4096) + i, tag
                ).to(gl.int32)
            else:
                msg = gl.full((64,), 0, gl.int32, layout=i.type.layout)
            gl.store(t.reduced.to(gl.pointer_type(gl.int32)) + i, msg)


@gluon.jit
def _project_hidden_2048(x, w, dst):
    # Sixteen streams per tile, four interleaved K splits. Each lane reads
    # all four BF16 pairs from the normalized activation in one transaction.
    pid = gl.program_id(0)
    i = lanes(128)
    col = pid % 32
    split = pid // 32
    row = i % 32 // 4
    xx = x.to(gl.pointer_type(gl.int32))
    ww = w.to(gl.pointer_type(gl.int32))
    if pid < 128:
        acc = (gl.full((128,), 0.0, gl.float32, layout=i.type.layout),) * 8
        for start in range(0, 32, 8):
            for step in gl.static_range(8):
                j = split + (start + step) * 4
                a = fragment(xx, j, 0)
                b = fragment(ww, (col * 128 + j) * 4)
                acc = mma(a[0], a[2], b, acc, False, a[1], a[3])
        for v in gl.static_range(4):
            n = col * 64 + i // 32 * 16 + i % 4 * 2 + v % 2 + v // 2 * 8
            ptr = dst + (split * 16 + row) * 2048 + n
            gl.store(ptr, acc[v % 2 + v // 2 * 4])
            gl.store(ptr + 8 * 2048, acc[v % 2 + v // 2 * 4 + 2])


@gluon.jit
def input_projection_2048(
    c,
    peers,
    rank,
    ids,
    h,
    embedding,
    d,
    t,
    ROWS: gl.constexpr,
    next_hc,
    projected: gl.constexpr,
    incoming,
    TREE: gl.constexpr,
):
    pid = gl.program_id(0)
    if TREE:
        layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=4, per_phase=1, max_phase=1, order=[1, 0]
        )
        up_tile = gl.allocate_shared_memory(gl.int32, [2048, 4], layout)
    else:
        up_tile = None
    if incoming is None:
        if pid < ROWS * 8:
            i = pid * 1024 + lanes(1024)
            u = gl.load(h + i).to(gl.float32)
            gl.store(t.partial + pid, gl.sum(u * u, 0))
        _sync(c)
    else:
        gl.static_assert(ROWS == 1)
    # TP ranks share the token IDs. Broadcast each embedding from its
    # vocabulary shard while all ranks normalize the hidden state.
    tag = gl.load(c + 1)
    for wave in gl.static_range(2 if ROWS == 16 else 1):
        job = pid + wave * gl.num_programs(0)
        tok = gl.load(ids + job // 16, job < ROWS * 16, -1)
        owner = tok // 31040
        if (tok >= 0) & (owner == rank):
            _publish_embedding(peers, rank, embedding, tok, tag, job, ROWS, 2048)
    if incoming is None:
        if pid < ROWS * 8:
            r = pid // 8
            ss = gl.sum(gl.load(t.partial + r * 8 + lanes(8)), 0)
            i = pid % 8 * 1024 + lanes(1024)
            v = gl.load(h + r * 8192 + i).to(gl.float32)
            weight = gl.load(d[1] + i).to(gl.float32)
            if TREE:
                # Four nodes give sixteen streams, one packed A tile.
                stream = r % 4 * 4 + i // 2048
                where = r // 4 * 32768 + _hc_a_offset(stream, i % 2048)
            else:
                where = r * 8192 + i
            gl.store(
                t.hidden + where,
                v * gl.rsqrt(ss / 8192.0 + 1.0e-6) * (1.0 + weight),
            )
    # The tree consumes its preprojected embeddings only after hidden FC.
    if not (TREE and projected):
        _receive_embedding_2048(peers, rank, ids, t, tag, ROWS)
    if projected and incoming is not None:
        # The prior launch published the tag and the hidden projection.
        # Only the 16 embedding CTAs exchange data before the HC barrier.
        hidden = incoming
        if pid < 16:
            _sync(c + 52, 16)
        else:
            # The 16 embedding workers publish and consume the new token.
            # Other CTAs can already prefetch the incoming HC matrices.
            prefetch_weight(next_hc[1], pid - 16, 128, 8192 * 272 * 2)
            prefetch_weight(next_hc[2], pid - 16, 128, 8192 * 256 * 2)
    else:
        _sync(c)
        if not projected:
            if pid < ROWS:
                i = lanes(2048)
                v = gl.load(t.reduced + pid * 2048 + i).to(gl.float32)
                weight = gl.load(d[0] + i).to(gl.float32)
                gl.store(
                    t.normal + pid * 2048 + i,
                    v * gl.rsqrt(gl.sum(v * v, 0) / 2048.0 + 1.0e-6) * (1.0 + weight),
                )
            _sync(c)
            project_tiles_2048(
                t.normal, d[2], None, t.partial, ROWS, 2048, 2048, 4, False
            )
        if incoming is None:
            hidden = t.partial + ROWS * 4 * 2048
            if TREE:
                for tile in range(ROWS // 4):
                    _project_hidden_2048(
                        t.hidden + tile * 32768, d[3], hidden + tile * 131072
                    )
            else:
                project_tiles_2048(
                    t.hidden, d[3], None, hidden, ROWS * 4, 2048, 2048, 4, False
                )
        else:
            hidden = incoming
        if TREE and projected:
            # The following grid barrier publishes both independent branches.
            _receive_embedding_2048(peers, rank, ids, t, tag, ROWS)
        if pid < 128:
            prefetch_weight(next_hc[1], pid, 128, 8192 * 272 * 2)
            if TREE:
                # Stage the 16 HC-up steps while the down projection runs.
                stage_tile_2048(up_tile, next_hc[2], pid, 16)
            else:
                prefetch_weight(next_hc[2], pid, 128, 8192 * 256 * 2)
        _sync(c)
    # One CTA owns a whole residual stream. Normalize the rounded
    # projection in registers before the first HC down projection.
    if pid < ROWS * 4:
        L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, 4], [1, 0])
        splits = gl.arange(0, 4, layout=gl.SliceLayout(1, L))
        offset = gl.arange(0, 2048, layout=gl.SliceLayout(0, L))
        e = pid // 4 * 2048 + offset
        i = pid * 2048 + offset
        if ROWS == 16:
            hval = gl.sum(
                gl.load(
                    hidden
                    + pid // 16 * 131072
                    + splits[:, None] * 32768
                    + pid % 16 * 2048
                    + offset[None, :]
                ),
                0,
            )
        else:
            hval = gl.sum(
                gl.load(hidden + splits[:, None] * ROWS * 8192 + i[None, :]), 0
            )
        if projected:
            emb_value = gl.load(t.reduced + e).to(gl.float32)
        else:
            emb_value = gl.sum(
                gl.load(t.partial + splits[:, None] * ROWS * 2048 + e[None, :]), 0
            )
        residual = (bf(hval) + bf(emb_value)).to(gl.bfloat16)
        gl.store(t.draft + i, residual)
        NORM: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
        v = gl.convert_layout(residual.to(gl.float32), NORM)
        inv = gl.rsqrt(gl.sum(v * v, 0) / 2048.0 + 1.0e-6)
        n = gl.arange(0, 2048, layout=NORM)
        weight = gl.load(next_hc[0] + pid % 4 * 2048 + n).to(gl.float32)
        if TREE and ROWS == 16:
            # The staged 16-node mixer consumes packed A fragments.
            normal_idx = _hc_a_offset(pid // 4, pid % 4 * 2048 + n)
        else:
            normal_idx = pid * 2048 + n
        gl.store(t.normal + normal_idx, v * inv * (1.0 + weight))
    return up_tile


@gluon.jit
def _receive_embedding_2560(peers, rank, ids, t, tag, ROWS: gl.constexpr):
    # Each row contains 20 contiguous blocks of 64 BF16 pairs.
    me = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
    for job in range(gl.program_id(0), ROWS * 20, gl.num_programs(0)):
        tok = gl.load(ids + job // 20)
        owner = tok // 31040
        i = job * 64 + lanes(64)
        if (tok >= 0) & (owner < 8):
            gl.barrier()
            msg = receive(
                me + (16 + owner) * (20480 if ROWS > 4 else 5120) + i, tag
            ).to(gl.int32)
        else:
            msg = gl.full((64,), 0, gl.int32, layout=i.type.layout)
        gl.store(t.reduced.to(gl.pointer_type(gl.int32)) + i, msg)


@gluon.jit
def _project_hidden_2560(x, w, dst, ROWS: gl.constexpr):
    # Flatten independent 16-stream tiles into one queue. Four verify tiles
    # use 640 jobs, leaving only one partial wave on a 132- or 144-CTA grid.
    i = lanes(128)
    row = i % 32 // 4
    xx = x.to(gl.pointer_type(gl.int32))
    ww = w.to(gl.pointer_type(gl.int32))
    # Six inputs are 24 HC streams. Share B across the packed 16-row
    # product and an 8-row tail, keeping the four original K splits.
    if ROWS == 6:
        extra = xx + 4 * 5120 + row * 1280 + i % 4
    for job in range(gl.program_id(0), ROWS // 4 * 160, gl.num_programs(0)):
        tile = job // 160
        col = job % 40
        split = job % 160 // 40
        acc = (gl.full((128,), 0.0, gl.float32, layout=i.type.layout),) * 8
        if ROWS == 6:
            tail = acc
        for start in range(0, 40, 8):
            for step in gl.static_range(8):
                j = split + (start + step) * 4
                a = fragment(xx, tile * 160 + j, 0)
                b = fragment(ww, (col * 160 + j) * 4)
                acc = mma(a[0], a[2], b, acc, False, a[1], a[3])
                if ROWS == 6:
                    p = extra + j * 8
                    tail = mma(gl.load(p), gl.load(p + 4), b, tail, False)
        for v in gl.static_range(4):
            n = col * 64 + i // 32 * 16 + i % 4 * 2 + v % 2 + v // 2 * 8
            ptr = dst + (tile * 64 + split * 16 + row) * 2560 + n
            gl.store(ptr, acc[v % 2 + v // 2 * 4])
            gl.store(ptr + 8 * 2560, acc[v % 2 + v // 2 * 4 + 2])
            if ROWS == 6:
                # Tail splits are eight rows wide. No inactive rows are read.
                dst8 = dst + (64 + split * 8 + row) * 2560 + n
                gl.store(dst8, tail[v % 2 + v // 2 * 4])


@gluon.jit
def _normalize_embedding(src, weight, dst, row):
    col = gl.arange(0, 4096, layout=gl.BlockedLayout([8], [32], [4], [0]))
    offset = row * 2560 + col
    v = gl.load(src + offset, col < 2560, 0.0).to(gl.float32)
    gain = gl.load(weight + col, col < 2560, 0.0).to(gl.float32)
    inv = gl.rsqrt(gl.sum(v * v, 0) / 2560.0 + 1.0e-6)
    gl.store(dst + offset, v * inv * (1.0 + gain), col < 2560)


@gluon.jit
def input_projection_2560(
    c,
    peers,
    rank,
    ids,
    h,
    embedding,
    d,
    t,
    ROWS: gl.constexpr,
    next_hc,
    projected: gl.constexpr,
):
    pid = gl.program_id(0)
    # Eight 1280-element stripes cover a full 10240-wide hidden row.
    if pid < ROWS * 8:
        stripe = lanes(2048)
        u = gl.load(h + pid * 1280 + stripe, stripe < 1280, 0.0).to(gl.float32)
        gl.store(t.partial + pid, gl.sum(u * u, 0))
    _sync(c)
    tag = gl.load(c + 1)
    for job in range(pid, ROWS * 20, gl.num_programs(0)):
        tok = gl.load(ids + job // 20)
        if (tok >= 0) & (tok // 31040 == rank):
            _publish_embedding(peers, rank, embedding, tok, tag, job, ROWS, 2560)
    if pid < ROWS * 8:
        r = pid // 8
        ss = gl.sum(gl.load(t.partial + r * 8 + lanes(8)), 0)
        stripe = lanes(2048)
        i = pid % 8 * 1280 + stripe
        v = gl.load(h + r * 10240 + i, stripe < 1280, 0.0).to(gl.float32)
        weight = gl.load(d[1] + i, stripe < 1280, 0.0).to(gl.float32)
        if ROWS == 1:
            # A single proposal uses four ordinary contiguous HC streams.
            where = i
        else:
            # Four nodes give sixteen streams, one packed A tile.
            stream = r % 4 * 4 + i // 2560
            where = r // 4 * 40960 + _hc_a_offset(stream, i % 2560)
            if ROWS == 6:
                # Keep the last two inputs contiguous for the low-half MMA.
                where = gl.where(r < 4, where, r * 10240 + i)
        gl.store(
            t.hidden + where,
            v * gl.rsqrt(ss / 10240.0 + 1.0e-6) * (1.0 + weight),
            stripe < 1280,
        )
    if not projected:
        _receive_embedding_2560(peers, rank, ids, t, tag, ROWS)
    _sync(c)
    if not projected:
        if pid < ROWS:
            _normalize_embedding(t.reduced, d[0], t.normal, pid)
        _sync(c)
        project_tiles_2560(t.normal, d[2], None, t.partial, ROWS, 2560, 2560, 4, False)
    hidden = t.partial + ROWS * 4 * 2560
    if ROWS == 1:
        grid = gl.num_programs(0)
        # The first 20 CTAs also receive the projected embedding below.
        # Give them one hidden tile each and move second-wave work off them.
        tile = gl.where(pid < 20, pid + grid - 20, pid - 20)
        project_tiles_2560(
            t.hidden, d[3], None, hidden, 4, 2560, 2560, 4, False, tile_id=tile
        )
    else:
        _project_hidden_2560(t.hidden, d[3], hidden, ROWS)
    if projected:
        # Preprojected embeddings are independent of hidden FC. Delay the
        # peer wait until this point, then publish both branches together.
        _receive_embedding_2560(peers, rank, ids, t, tag, ROWS)
    _sync(c)
    if pid < ROWS * 4:
        L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, 4], [1, 0])
        splits = gl.arange(0, 4, layout=gl.SliceLayout(1, L))
        offset = gl.arange(0, 4096, layout=gl.SliceLayout(0, L))
        e = pid // 4 * 2560 + offset
        i = pid * 2560 + offset
        if ROWS == 6:
            split_stride = gl.where(pid < 16, 40960, 20480)
        else:
            split_stride = 10240 if ROWS == 1 else 40960
        hval = gl.sum(
            gl.load(
                hidden
                + pid // 16 * 163840
                + splits[:, None] * split_stride
                + pid % 16 * 2560
                + offset[None, :],
                offset[None, :] < 2560,
                0.0,
            ),
            0,
        )
        if projected:
            emb_value = gl.load(t.reduced + e, offset < 2560, 0.0).to(gl.float32)
        else:
            emb_value = gl.sum(
                gl.load(
                    t.partial + splits[:, None] * ROWS * 2560 + e[None, :],
                    offset[None, :] < 2560,
                    0.0,
                ),
                0,
            )
        residual = (bf(hval) + bf(emb_value)).to(gl.bfloat16)
        gl.store(t.draft + i, residual, offset < 2560)
        NORM: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
        v = gl.convert_layout(residual.to(gl.float32), NORM)
        inv = gl.rsqrt(gl.sum(v * v, 0) / 2560.0 + 1.0e-6)
        n = gl.arange(0, 4096, layout=NORM)
        weight = gl.load(next_hc[0] + pid % 4 * 2560 + n, n < 2560, 0.0).to(gl.float32)
        if ROWS == 16:
            normal_idx = _hc_a_offset(pid // 4, pid % 4 * 2560 + n)
        else:
            normal_idx = pid * 2560 + n
        gl.store(t.normal + normal_idx, v * inv * (1.0 + weight), n < 2560)


@gluon.jit
def predict(c, peers, rank, y, d, t, head, out, token, outgoing):
    pid = gl.program_id(0)
    if outgoing is not None:
        # The first 68 CTAs run HC down. Eight independent CTAs normalize
        # the next hidden input using the same eight 1024-element sums.
        worker = pid - 68
        if (worker >= 0) & (worker < 8):
            idx = worker * 1024 + lanes(1024)
            val = gl.load(y + idx).to(gl.float32)
            gl.store(t.local + worker, gl.sum(val * val, 0))
            _sync(c + 40, 8, 68)
            ss = gl.sum(gl.load(t.local + lanes(8)), 0)
            weight = gl.load(d[1] + idx).to(gl.float32)
            gl.store(
                t.hidden + idx, val * gl.rsqrt(ss / 8192.0 + 1.0e-6) * (1.0 + weight)
            )
    mixer_2048(c, y, d[4], t, 1, 8192, 0, False)
    if token is None:
        # Sonic samples and records q from all 31,040 local logits. No
        # quantized head, shortlist, or argmax may precede that step.
        project_tiles_2048(
            t.mixed, head, out, None, 1, 31040, 2048, 1, False, SHARD_ONLY=True
        )
    else:
        project_tiles_2048(
            t.mixed, head, out, t.indices, 1, 31040, 2048, 1, False, LOCAL_ARGMAX=True
        )
        # Only CTA 0 reads the keys. Other CTAs can project the next
        # hidden input immediately. The launch boundary retires this epoch.
        _publish(c, 1)
        if pid == 0:
            i = lanes(256)
            winner_key = gl.max(
                gl.load(t.indices + i, i < gl.num_programs(0), -2147483648), 0
            )
            tok = exchange_argmax(
                peers, rank, winner_key, gl.load(c + 1), _DRAFT_MAX_OFFSET
            )
            gl.store(token, tok)
    if outgoing is not None:
        # Commit the next peer tag after the last exchange. The kernel
        # boundary publishes it to the following step's embedding CTAs.
        begin(c)
        # SHARD_ONLY and LOCAL_ARGMAX use the same vocabulary tile order.
        # Project the next hidden state on the CTAs with only three tiles
        # while their peers finish a fourth. The sampled token is not needed.
        grid = gl.num_programs(0)
        first = (pid % 4) * (grid // 4) + pid // 4
        job = first + 3 * grid - 485
        if job >= 0:
            for tile in range(job, 128, 4 * grid - 485):
                project_tiles_2048(
                    t.hidden,
                    d[3],
                    None,
                    outgoing,
                    4,
                    2048,
                    2048,
                    4,
                    False,
                    tile_id=tile,
                )


@gluon.jit
def _tree_int8_input(x, codes, scale, R: gl.constexpr):
    # Use the second group of eight MMA rows for the rounding residual.
    # Both terms multiply the same weight fragment, loaded only once.
    gl.static_assert(R == 1 or R == 4)
    row = gl.program_id(0)
    k = gl.arange(0, 2048, layout=gl.BlockedLayout([4], [32], [4], [0]))
    v = gl.load(x + row * 2048 + k).to(gl.float32)
    peak = gl.maximum(gl.max(gl.abs(v), 0), 1e-12)
    gl.store(scale + row, gl.div_rn(peak, 127.0))
    v *= gl.div_rn(127.0, peak)
    hi = _signed_byte(v)
    residual = (v - hi.to(gl.int8, bitcast=True).to(gl.float32)) * 128.0
    # Store the four 32-bit MMA operands for one lane in a 16-byte vector.
    offset = ((k // 32 * R + row) * 4 + k % 16 // 4) * 16 + k % 32 // 16 * 8 + k % 4
    gl.store(codes + offset, hi)
    gl.store(codes + offset + 4, _signed_byte(residual))


@gluon.jit
def _tree_int8_head(x, w, xs, ws, y, R: gl.constexpr):
    # Two 64-column tiles per CTA. Duplicate the last valid load on the
    # unpaired CTA, and mask all its second-tile output and scale accesses.
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    i = lanes(128)
    lane = i % 32
    row = lane // 4 % R
    a = x.to(gl.pointer_type(gl.int32))
    b = w.to(gl.pointer_type(gl.int32))
    L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    worker = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
    word = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
    pos = worker[:, None] % (4 * R) * 4 + word[None, :]
    zero = gl.full((128,), 0, gl.int32, layout=i.type.layout)
    acc = ((zero,) * 8,) * 2
    for start in range(0, 64, 8):
        for k in gl.static_range(8):
            step = start + k
            pair = unpack_fragment(gl.load(a + step * (16 * R) + pos))
            tmp = ()
            for j in gl.static_range(2):
                tile = gl.minimum(pid + j * grid, 484)
                weight = fragment(b, (tile * 64 + step) * 4)
                tmp += (_int_product(pair, weight, acc[j]),)
            acc = tmp
    sx = gl.load(xs + row)
    for j in gl.static_range(2):
        col = (pid + j * grid) * 64 + i // 32 * 16 + lane % 4 * 2
        for v in gl.static_range(4):
            n = col + v % 2 + v // 2 * 8
            valid = (lane // 4 < R) & (n < 31040)
            sw = gl.load(ws + n, valid, 0.0)
            high = acc[j][v % 2 + v // 2 * 4].to(gl.float32)
            low = acc[j][v % 2 + v // 2 * 4 + 2].to(gl.float32)
            gl.store(y + row * 31040 + n, (high + low * 0.0078125) * sx * sw, valid)


@gluon.jit
def _tree_head_tiles(
    x, w, out, first, stride, R: gl.constexpr, TILES: gl.constexpr, HIDDEN: gl.constexpr
):
    # Both vocabulary tiles share each activation load. Preserve the K order
    # of each accumulator and round only on store.
    gl.static_assert(R == 1 or R == 4)
    gl.static_assert(TILES == 1 or TILES == 2)
    i = lanes(128)
    lane = i % 32
    row = lane // 4 % R
    a = x.to(gl.pointer_type(gl.int32)) + row * (HIDDEN // 2) + lane % 4
    b = w.to(gl.pointer_type(gl.int32))
    zero = gl.full((128,), 0.0, gl.float32, layout=i.type.layout)
    acc = ((zero,) * 8,) * TILES
    for start in range(0, HIDDEN // 16, 8):
        for k in gl.static_range(8):
            step = start + k
            a0 = gl.load(a + step * 8)
            a2 = gl.load(a + step * 8 + 4)
            updated = ()
            for j in gl.static_range(TILES):
                weight = fragment(b, ((first + j * stride) * (HIDDEN // 16) + step) * 4)
                updated += (mma(a0, a2, weight, acc[j], False),)
            acc = updated
    for j in gl.static_range(TILES):
        col = (first + j * stride) * 64 + i // 32 * 16 + lane % 4 * 2
        for v in gl.static_range(4):
            n = row * 31040 + col + v % 2 + v // 2 * 8
            gl.store(out + n, acc[j][v % 2 + v // 2 * 4], lane // 4 < R)


@gluon.jit
def _tree_head(x, w, out, R: gl.constexpr, PAIRED: gl.constexpr, HIDDEN: gl.constexpr):
    # A separate launch assigns 485 tiles to 243 CTAs. On the cooperative
    # grids (132 or 144 CTAs) each CTA processes an additional pair first.
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    if PAIRED:
        tail = pid
    else:
        _tree_head_tiles(x, w, out, pid, grid, R, 2, HIDDEN)
        tail = pid + 2 * grid
    if tail + grid < 485:
        _tree_head_tiles(x, w, out, tail, grid, R, 2, HIDDEN)
    else:
        _tree_head_tiles(x, w, out, tail, grid, R, 1, HIDDEN)


@gluon.jit(do_not_specialize=["rank"])
def draft_tp8(
    c,
    peers,
    rank,
    ids,
    h,
    selected,
    y,
    hc,
    w,
    experts,
    d,
    cache,
    t,
    s,
    embedding,
    head,
    out,
    token,
    ROWS: gl.constexpr,
    PROJECTED: gl.constexpr,
    incoming,
    outgoing,
    HIDDEN: gl.constexpr,
    DIRECT: gl.constexpr = False,
):
    # A four-row tree expansion has four live queries. Chain and tree
    # catch-up score the selected verifier row only.
    TREE: gl.constexpr = ROWS == 16 or cache.tree is not None
    LIVE: gl.constexpr = ROWS if cache.tree is not None else 1
    gl.static_assert(HIDDEN == 2048 or HIDDEN == 2560)
    gl.static_assert(cache.tree is None or ROWS == 4)
    if HIDDEN == 2560:
        if DIRECT:
            gl.static_assert(cache.tree is None and (ROWS == 1 or ROWS == 6))
        gl.static_assert(token is None and incoming is None and outgoing is None)
        gl.static_assert(ROWS == 1 or ROWS == 4 or ROWS == 6 or ROWS == 16)
    if incoming is None:
        begin(c)
    if ROWS == 1 or cache.tree is not None:
        first = 0
    else:
        live = gl.load(selected).to(gl.int32)
        first = gl.where((live >= 0) & (live < ROWS), live, 0)
    base = gl.maximum(0, gl.load(cache.seq_lens)) - 1 - first

    if HIDDEN == 2048:
        up_tile = input_projection_2048(
            c,
            peers,
            rank,
            ids,
            h,
            embedding,
            d,
            t,
            ROWS,
            hc[0],
            PROJECTED,
            incoming,
            TREE,
        )
        # Only pair the activations when both sides of this handoff are present.
        PAIRS: gl.constexpr = TREE and ROWS == 4
        mix_normalized_2048(
            c, hc[0], t, ROWS, False, up_tile=up_tile, draft_pairs=PAIRS
        )
        attention_2048(c, w, cache, t, base, first, ROWS, True, draft_pairs=PAIRS)
        # Only a four-lane expansion has 128 TP tiles to stage the final HC
        # weights. Its second exchange writes y and feeds the normalized mixer.
        FUSED: gl.constexpr = LIVE == 4
        gl.static_assert(not TREE or token is None)
        finish_2048(
            c,
            peers,
            rank,
            t.draft,
            y,
            hc[1],
            experts,
            t,
            s,
            first,
            LIVE,
            8192,
            True,
            None,
            continuation=(d[4], None) if FUSED else None,
        )
        # A sampled chain also returns logits, but predicts in this launch so
        # it can overlap the next hidden projection with the vocabulary tiles.
        if not FUSED or head is not None:
            _sync(c)
        if TREE:
            # The tree scorer needs the per-shard logsumexp as well as top-k.
            if not FUSED:
                mixer_2048(c, y, d[4], t, LIVE, 8192, 0, False)
            if head is not None:
                _tree_head(t.mixed, head, out, LIVE, False, HIDDEN)
        else:
            predict(c, peers, rank, y, d, t, head, out, token, outgoing)
    else:
        input_projection_2560(
            c, peers, rank, ids, h, embedding, d, t, ROWS, hc[0], PROJECTED
        )
        mix_normalized_2560(c, hc[0], t, ROWS)
        attention_2560(
            c,
            w,
            cache,
            t,
            base,
            first,
            ROWS,
            True,
            draft_send=(c, peers, rank) if DIRECT else None,
        )
        finish_2560(
            c,
            peers,
            rank,
            t.draft,
            y,
            hc[1],
            experts,
            t,
            s,
            first,
            LIVE,
            10240,
            True,
            None,
            continuation=(d[4], None) if ROWS != 16 else None,
            direct_draft=DIRECT,
        )
        # A chain step writes both the residual for the next proposal and
        # t.mixed for the external LM head directly from the final TP exchange.
        if ROWS == 16:
            _sync(c)
            mixer_2560(c, y, d[4], t, LIVE, 10240, 0, False)
        if head is not None:
            if ROWS != 16:
                _sync(c)
            _tree_head(t.mixed, head, out, LIVE, False, HIDDEN)


# Precompute the token-only branch in batches of 16 with the same K splits
# and BF16 rounding points as on-the-fly projection.
@gluon.jit
def _normalize_table(table, weight, dst, HIDDEN: gl.constexpr):
    if HIDDEN == 2560:
        _normalize_embedding(table, weight, dst, gl.program_id(0))
    else:
        col = lanes(2048)
        offset = gl.program_id(0) * 2048 + col
        v = gl.load(table + offset).to(gl.float32)
        weight = gl.load(weight + col).to(gl.float32)
        gl.store(
            dst + offset,
            v * gl.rsqrt(gl.sum(v * v, 0) / 2048.0 + 1.0e-6) * (1.0 + weight),
        )


@gluon.jit
def _project_table(normal, w, partial, HIDDEN: gl.constexpr):
    i = gl.program_id(1) * 16 * HIDDEN
    if HIDDEN == 2048:
        project_tiles_2048(
            normal + i, w, None, partial + i * 4, 16, HIDDEN, HIDDEN, 4, False
        )
    else:
        project_tiles_2560(
            normal + i, w, None, partial + i * 4, 16, HIDDEN, HIDDEN, 4, False
        )


@gluon.jit
def _merge_table(partial, out, HIDDEN: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, 4], [1, 0])
    splits = gl.arange(0, 4, layout=gl.SliceLayout(1, L))
    offset = gl.arange(0, 2048 if HIDDEN == 2048 else 4096, layout=gl.SliceLayout(0, L))
    row = gl.program_id(0)
    src = partial + (row // 16) * 16 * HIDDEN * 4 + (row % 16) * HIDDEN
    ptr = src + splits[:, None] * 16 * HIDDEN + offset[None, :]
    if HIDDEN == 2048:
        gl.store(out + row * HIDDEN + offset, gl.sum(gl.load(ptr), 0))
    else:
        value = gl.sum(gl.load(ptr, offset[None, :] < HIDDEN, 0.0), 0)
        gl.store(out + row * HIDDEN + offset, value, offset < HIDDEN)


class PackedProposal(NamedTuple):
    bf16: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor


class ActiveProposal(NamedTuple):
    head: PackedProposal
    slots: torch.Tensor
    top_k: torch.Tensor


def pack_proposal(weight, bf16):
    """Keep the BF16 fallback alongside a full-vocabulary INT8 draft head."""
    if (
        weight.shape != (31040, 2560)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected a contiguous 31040 x 2560 BF16 shard")
    codes = torch.empty_like(weight, dtype=torch.int8)
    scales = weight.new_empty(31040, dtype=torch.float32)
    for first in range(0, 31040, 1024):
        rows = slice(first, first + 1024)
        w = weight[rows].float()
        step = w.abs().amax(1).clamp_min_(1.0e-12) / 127.0
        codes[rows] = (w / step[:, None]).round_().clamp_(-127, 127)
        scales[rows] = step
    if not torch.isfinite(scales).all().item():
        raise ValueError("Proposal head requires finite BF16 weights")
    return PackedProposal(bf16, pack_matrix(codes.view(torch.uint8)), scales)


@gluon.jit
def _input_bytes(x, codes, scale, Slots, TopK):
    k = gl.arange(0, 4096, layout=gl.BlockedLayout([4], [32], [4], [0]))
    v = gl.load(x + k, k < 2560, 0.0).to(gl.float32)
    finite = gl.abs(v) < float("inf")
    invalid = gl.max((~finite).to(gl.int32), 0)
    v = gl.where(finite, v, 0.0)
    peak = gl.maximum(gl.max(gl.abs(v), 0), 1.0e-12)
    kk = gl.load(TopK + gl.load(Slots))
    # A zero scale selects the original BF16 launch for all full-support,
    # greedy, or invalid inputs, including changes on graph replay.
    enabled = (kk > 1) & (kk <= 32) & (invalid == 0)
    gl.store(scale, gl.where(enabled, gl.div_rn(peak, 127.0), 0.0))
    v *= gl.div_rn(127.0, peak)
    hi = _signed_byte(v)
    residual = (v - hi.to(gl.int8, bitcast=True).to(gl.float32)) * 128.0
    offset = (k // 32 * 4 + k % 16 // 4) * 16 + k % 32 // 16 * 8 + k % 4
    gl.store(codes + offset, hi, k < 2560)
    gl.store(codes + offset + 4, _signed_byte(residual), k < 2560)


@gluon.jit
def _project_proposal(
    x,
    full,
    codes,
    weights,
    scale,
    scales,
    out,
    UNROLL: gl.constexpr,
):
    sx = gl.load(scale)
    if sx == 0.0:
        _tree_head(x, full, out, 1, True, 2560)
    else:
        pid = gl.program_id(0)
        grid = gl.num_programs(0)
        i = lanes(128)
        a = codes.to(gl.pointer_type(gl.int32))
        b = weights.to(gl.pointer_type(gl.int32))
        L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        worker = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
        word = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
        pos = worker[:, None] % 4 * 4 + word[None, :]
        zero = gl.full((128,), 0, gl.int32, layout=i.type.layout)
        acc = ((zero,) * 8,) * 2
        for start in range(0, 80, UNROLL):
            for k in gl.static_range(UNROLL):
                step = start + k
                pair = unpack_fragment(gl.load(a + step * 16 + pos))
                tmp = ()
                for j in gl.static_range(2):
                    tile = gl.minimum(pid + j * grid, 484)
                    weight = fragment(b, (tile * 80 + step) * 4)
                    tmp += (_int_product(pair, weight, acc[j]),)
                acc = tmp
        for j in gl.static_range(2):
            tile = pid + j * grid
            offset = i // 32 * 16 + i % 4 * 2
            for z in gl.static_range(4):
                col = offset + z % 2 + z // 2 * 8
                n = tile * 64 + col
                hi = acc[j][z % 2 + z // 2 * 4].to(gl.float32)
                lo = acc[j][z % 2 + z // 2 * 4 + 2].to(gl.float32)
                value = (hi + lo * 0.0078125) * sx * gl.load(scales + n, n < 31040, 0.0)
                gl.store(out + n, value, (i % 32 < 4) & (n < 31040))


def project_proposal(mixed, active, scratch, out, *, unroll):
    head, slots, top_k = active
    _input_bytes[(1,)](mixed, scratch.fp8, scratch.scale, slots, top_k, num_warps=4)
    return _project_proposal[(243,)](
        mixed,
        head.bf16,
        scratch.fp8,
        head.codes,
        scratch.scale,
        head.scales,
        out,
        unroll,
        num_warps=4,
    )
