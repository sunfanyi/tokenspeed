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

"""TP8 paged sparse attention and launch schedules."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.epilogue import finish_2048, finish_2560
from tokenspeed_kernel_ppu.ops.monokernel.hc import mixer_2048, mixer_2560
from tokenspeed_kernel_ppu.ops.monokernel.indexer import (
    prepare,
    score,
    select_2048,
    select_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.peer import begin
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    bf,
    lanes,
    prefetch_weight,
    sigmoid,
    slot,
)
from tokenspeed_kernel_ppu.ops.monokernel.projection import (
    _chain_o_2560,
    _pre_o_2560,
    preload_o_2048,
    project_block_qkv_2048,
    project_o_2048,
    project_tiles_2048,
    project_tiles_2560,
    quant_2048,
    quant_2560,
    reduce_tiles_2048,
    reduce_tiles_2560,
    stage_block_qkv_2048,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import _sync


@gluon.jit
def _map_slots(
    cache,
    t,
    row,
    j,
    count,
    length,
    ID_OFFSET: gl.constexpr,
):
    idx = j
    if length >= 2052:
        group = gl.load(t.indices + ID_OFFSET + row * 512 + j // 4, j < 2048, 0)
        idx = gl.where(j < 2048, group * 4 + j % 4, count // 4 * 4 + j - 2048)
    valid = (j < 2051) & (idx < count)
    physical = slot(cache.table, gl.where(valid, idx, 0), cache.strides[0])
    idx = gl.where(valid & (physical > 0), physical, -1)
    return idx


@gluon.jit
def _pv_pair_2048(values, f, row, j, idx, dim):
    v = (
        gl.load(values + idx[:, None] * 256 + dim[None, :], idx[:, None] >= 0, 0)
        .to(gl.float8e4nv, bitcast=True)
        .to(gl.float32)
    )
    prob = f + row * 4160 + j
    return gl.sum(v * gl.load(prob)[:, None], 0), gl.sum(
        v * gl.load(prob + 2080)[:, None], 0
    )


@gluon.jit
def paged_2048(
    c,
    cache,
    t,
    first,
    length,
    NUM: gl.constexpr,
    hc_down=None,
):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    extent = gl.minimum(length, 2051)
    ID_OFFSET: gl.constexpr = 6144
    PV_OFFSET: gl.constexpr = 4160 * 4
    f = t.partial
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    # A final partial tile fits in the 2080-slot stride, including the causal suffix.
    d = gl.arange(0, 256, layout=gl.SliceLayout(0, L))
    tile = gl.arange(0, 32, layout=gl.SliceLayout(1, L))
    # Resolve 32 slots once for both query heads. PV reuses them after
    # the softmax instead of keeping the value tiles live across barriers.
    tiles = gl.cdiv(extent, 32)
    lo, hi, step = pid, NUM * tiles, grid
    for job in range(lo, hi, step):
        row = job % NUM
        count = length - NUM + row + 1
        base = job // NUM * 32
        j = base + lanes(32)
        idx = _map_slots(cache, t, row, j, count, length, ID_OFFSET)
        gl.store(t.slots + row * 2080 + j, idx)
        idx = gl.convert_layout(idx, tile.type.layout)
        j = base + tile
        k = (
            gl.load(cache.k + idx[:, None] * 256 + d[None, :], idx[:, None] >= 0, 0)
            .to(gl.float8e4nv, bitcast=True)
            .to(gl.float32)
        )
        for h in gl.static_range(2):
            head = row * 2 + h
            q = gl.load(t.queries + head * 256 + d).to(gl.float32)
            logits = gl.sum(k * q[None, :], 1) * 0.0625
            gl.store(f + head * 2080 + j, gl.where(idx >= 0, logits, -float("inf")))
    # Preserve the invalid-slot sentinel outside short rows.
    for job in range(pid + NUM * tiles, NUM * 65, grid):
        gl.store(t.slots + job % NUM * 2080 + job // NUM * 32 + lanes(32), -1)
    _sync(c)
    if pid < NUM * 2:
        i = lanes(4096)
        s = gl.load(f + pid * 2080 + i, i < extent, -float("inf"))
        peak = gl.max(s, 0)
        z = gl.exp(s - peak)
        denom = gl.sum(z, 0)
        gl.store(f + pid * 2080 + i, z / denom, i < 2080)
    _sync(c)
    PARTS: gl.constexpr = 32 if NUM >= 4 else 64
    # Each row has an extra partition for its causal suffix. Split the
    # 65 draft partitions by value column to keep 130 CTAs active
    # without changing the order of the sum over tokens.
    PIECES: gl.constexpr = 2 if NUM == 1 else 1
    VLEN: gl.constexpr = 256 // PIECES
    VL: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    vt = gl.arange(0, 32, layout=gl.SliceLayout(1, VL))
    for block in range(pid, NUM * (PARTS + 1) * PIECES, grid):
        job = block % (NUM * (PARTS + 1))
        dim = (block // (NUM * (PARTS + 1))) * VLEN + gl.arange(
            0, VLEN, layout=gl.SliceLayout(0, VL)
        )
        row = job % NUM
        part = job // NUM
        tile_start = gl.where(part == PARTS, 2048, part * 32)
        tile_end = gl.where(part == PARTS, extent, gl.minimum(extent, 2048))
        a = gl.full((VLEN,), 0.0, gl.float32, layout=dim.type.layout)
        b = gl.full((VLEN,), 0.0, gl.float32, layout=dim.type.layout)
        for start in range(tile_start, tile_end, PARTS * 32):
            j = start + vt
            idx = gl.load(t.slots + row * 2080 + j)
            da, db = _pv_pair_2048(cache.v, f, row, j, idx, dim)
            a += da
            b += db
        dst = f + PV_OFFSET + (row * (PARTS + 1) + part) * 512
        gl.store(dst + dim, a)
        gl.store(dst + 256 + dim, b)
    if hc_down is not None:
        # Overlap the next HC down weight reads with PV reduction and projection.
        prefetch_weight(hc_down, pid, 132, 8192 * 272 * 2)
    _sync(c)
    U: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    for job in range(pid, NUM * 8, grid):
        row = job // 8
        ix = job % 4 * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, U))
        h = job % 8 // 4
        part = gl.arange(0, PARTS, layout=gl.SliceLayout(1, U))
        src = f + PV_OFFSET + row * (PARTS + 1) * 512 + h * 256 + ix
        partials = gl.load(src[None, :] + part[:, None] * 512)
        # Fold the suffix into part zero to preserve FP32 accumulation order.
        tail = gl.load(src + PARTS * 512)
        v = gl.sum(gl.where(part[:, None] == 0, partials + tail[None, :], partials), 0)
        gate = gl.load(t.qkv + (first + row) * 1536 + h * 512 + 256 + ix).to(gl.float32)
        gl.store(t.gated + row * 512 + h * 256 + ix, bf(v) * sigmoid(gate))
    _sync(c)


@gluon.jit
def attention_2048(
    c,
    w,
    cache,
    t,
    base,
    first,
    ROWS: gl.constexpr,
    DRAFT: gl.constexpr,
    hc_down=None,
    staged=None,
):
    NUM: gl.constexpr = 1 if DRAFT else ROWS
    ID_OFFSET: gl.constexpr = 6144
    length = base + first + NUM
    index = t.partial + ROWS * 1536 * 4
    if DRAFT:
        # The 96 QKV tiles have 32 BF16 K steps each. Use the remaining
        # CTAs for the 80 independent index tiles of 16 K steps each.
        pid = gl.program_id(0)
        if pid < 96:
            project_tiles_2048(
                t.mixed,
                w[0],
                None,
                t.partial,
                ROWS,
                1536,
                2048,
                4,
                False,
                tile_id=pid,
            )
        else:
            for j in range(pid - 96, 80, gl.num_programs(0) - 96):
                project_tiles_2048(
                    t.mixed,
                    w[4],
                    None,
                    index,
                    ROWS,
                    640,
                    2048,
                    8,
                    False,
                    tile_id=j,
                )
    else:
        quant_2048(c, t.mixed, t.fp8, t.scale, ROWS, 2048, qkv=True)
        if staged is None:
            project_tiles_2048(t.fp8, w[0], None, t.partial, ROWS, 1536, 2048, 4, True)
        else:
            project_block_qkv_2048(t.fp8, t.partial, staged)
        # The BF16 index projection is independent of quantization.
        # CTAs 100..131 can start immediately, and the quantizers 96..99
        # take another four of the 80 tiles after the QKV publication.
        worker = gl.program_id(0) - 96
        task = gl.where(worker >= 0, worker, worker + gl.num_programs(0))
        project_tiles_2048(
            t.mixed, w[4], None, index, ROWS, 640, 2048, 8, False, tile_id=task
        )
    _sync(c)
    reduce_tiles_2048(t.partial, t.qkv, t.scale, w[1], ROWS, 1536, 4)
    reduce_tiles_2048(
        index,
        t.ba,
        None,
        None,
        ROWS,
        640,
        8,
        shift=(24 * ROWS),
    )
    _sync(c)
    prepare(c, w, cache, t, base, first, ROWS, DRAFT, 2)
    if length >= 2052:
        score(c, t, cache, length, NUM)
        select_2048(
            c,
            cache.scores,
            cache.pitch,
            length,
            t.indices,
            t.indices + ID_OFFSET,
            NUM,
        )
    paged_2048(c, cache, t, first, length, NUM, hc_down)
    if DRAFT:
        project_tiles_2048(t.gated, w[2], None, t.partial, NUM, 2048, 512, 4, False)
        _sync(c)
        # Match the BF16 pairs sent by each CTA in the draft TP exchange.
        B: gl.constexpr = 128
        pid = gl.program_id(0)
        if pid < NUM * (2048 // B):
            L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
            split = gl.arange(0, 4, layout=gl.SliceLayout(1, L))
            i = pid * B + gl.arange(0, B, layout=gl.SliceLayout(0, L))
            value = gl.sum(
                gl.load(t.partial + split[:, None] * (NUM * 2048) + i[None, :]), 0
            )
            gl.store(t.local + i, value)
            gl.barrier()
    else:
        # Read the independent O fragments while the quantizers
        # produce the corresponding scales and FP8 activation rows.
        pre_o = preload_o_2048(w[2])
        quant_2048(c, t.gated, t.fp8, t.scale, NUM, 512)
        return project_o_2048(t.fp8, pre_o, NUM)


@gluon.jit(do_not_specialize=["rank"])
def qwen4_qsa_tp8(
    c,
    peers,
    rank,
    x,
    y,
    hc,
    w,
    experts,
    cache,
    t,
    s,
    final_hc,
    next_hc,
    continuation,
    prepared: gl.constexpr,
    stage_qkv: gl.constexpr = False,
    block_hc: gl.constexpr = False,
):
    ROWS: gl.constexpr = 4
    staged = stage_block_qkv_2048(c, w[0]) if stage_qkv else None
    begin(c)
    # The indexer projection reads BF16 weights independently of FP8 QKV.
    prefetch_weight(w[4], gl.program_id(0), 132, 640 * 2048 * 2)
    if not prepared:
        mixer_2048(c, x, hc[0], t, ROWS, 8192, 0, False, next_projection=w[0])
    base = gl.maximum(0, gl.load(cache.seq_lens)) - ROWS
    projected = attention_2048(
        c, w, cache, t, base, 0, ROWS, False, hc[1][1], staged=staged
    )
    finish_2048(
        c,
        peers,
        rank,
        x,
        y,
        hc[1],
        experts,
        t,
        s,
        0,
        ROWS,
        8192,
        False,
        w[3],
        projected,
        next_hc,
        continuation,
        block_hc=block_hc,
    )
    if final_hc is not None:
        _sync(c)
        mixer_2048(c, y, final_hc, t, ROWS, 8192, 0, False, block_hc=block_hc)


@gluon.jit
def _pv_triple_2560(values, f, row, j, idx, dim):
    v = (
        gl.load(values + idx[:, None] * 256 + dim[None, :], idx[:, None] >= 0, 0)
        .to(gl.float8e4nv, bitcast=True)
        .to(gl.float32)
    )
    prob = f + row * 6240 + j
    return (
        gl.sum(v * gl.load(prob)[:, None], 0),
        gl.sum(v * gl.load(prob + 2080)[:, None], 0),
        gl.sum(v * gl.load(prob + 4160)[:, None], 0),
    )


@gluon.jit
def paged_2560(c, cache, t, first, length, NUM: gl.constexpr, proj=None):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    extent = gl.maximum(0, gl.minimum(length, 2051))
    # 1024 partition counters, then five 256-bin histograms per row.
    ID_OFFSET: gl.constexpr = 1024 + 1280 * (4 if NUM == 1 else NUM)
    PV_OFFSET: gl.constexpr = 6240 * (4 if NUM == 1 else NUM)
    f = t.partial
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    # A final partial tile fits in the 2080-slot stride, including the causal suffix.
    d = gl.arange(0, 256, layout=gl.SliceLayout(0, L))
    tile = gl.arange(0, 32, layout=gl.SliceLayout(1, L))
    # All three Q heads share the slot lookup. The 6-row path stages V
    # across softmax. The other paths reuse the resolved slot indices.
    tiles = gl.cdiv(extent, 32)
    # Keep each CTA on a single row. The three query heads are invariant
    # across that row's tiles, including in four-token chain verification.
    owner = pid % NUM
    parts = (grid + NUM - 1 - owner) // NUM
    lo, hi, step = pid // NUM, tiles, parts
    q0 = gl.load(t.queries + owner * 768 + d).to(gl.float32)
    q1 = gl.load(t.queries + owner * 768 + 256 + d).to(gl.float32)
    q2 = gl.load(t.queries + owner * 768 + 512 + d).to(gl.float32)
    count = length - NUM + owner + 1
    if NUM == 6:
        # In both resident grids a row has 22 or 24 CTAs. Three
        # 32-token tiles per CTA cover all 65 partitions. Gather each
        # physical slot just once, then keep the V bytes across softmax.
        # Preserve K lane order and use a four-lane PV reduction.
        LV: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 4], [1, 0])
        vcols = gl.arange(0, 256, layout=gl.SliceLayout(0, LV))
        vrows = gl.arange(0, 32, layout=gl.SliceLayout(1, LV))
        prepared = ()
        for ii in gl.static_range(3):
            part = lo + ii * parts
            pos = part * 32 + lanes(32)
            ids = _map_slots(cache, t, owner, pos, count, count, ID_OFFSET)
            idx = gl.convert_layout(ids, tile.type.layout)
            prepared += (idx,)
        vlay: gl.constexpr = gl.SwizzledSharedLayout(
            vec=4, per_phase=1, max_phase=1, order=[1, 0]
        )
        values = gl.allocate_shared_memory(gl.uint8, [3, 32, 256], vlay)
        for ii in gl.static_range(3):
            part = lo + ii * parts
            idx = prepared[ii]
            live = idx[:, None] >= 0
            raw_k = gl.load(cache.k + idx[:, None] * 256 + d[None, :], live, 0)
            values.index(ii).store(
                gl.load(cache.v + idx[:, None] * 256 + d[None, :], live, 0).to(
                    gl.uint8, bitcast=True
                )
            )
            k = raw_k.to(gl.float8e4nv, bitcast=True).to(gl.float32)
            for h in gl.static_range(3):
                q = q0 if h == 0 else (q1 if h == 1 else q2)
                logits = gl.sum(k * q[None, :], 1) * 0.0625
                gl.store(
                    f + (owner * 3 + h) * 2080 + part * 32 + tile,
                    gl.where(idx >= 0, logits, -float("inf")),
                    part < 65,
                )
    else:
        for job in range(lo, hi, step):
            row = owner
            base = job * 32
            j = base + lanes(32)
            idx = _map_slots(
                cache,
                t,
                row,
                j,
                count,
                length,
                ID_OFFSET,
            )
            gl.store(t.slots + row * 2080 + j, idx)
            idx = gl.convert_layout(idx, tile.type.layout)
            j = base + tile
            k = (
                gl.load(cache.k + idx[:, None] * 256 + d[None, :], idx[:, None] >= 0, 0)
                .to(gl.float8e4nv, bitcast=True)
                .to(gl.float32)
            )
            for h in gl.static_range(3):
                head = row * 3 + h
                q = q0 if h == 0 else (q1 if h == 1 else q2)
                logits = gl.sum(k * q[None, :], 1) * 0.0625
                gl.store(f + head * 2080 + j, gl.where(idx >= 0, logits, -float("inf")))
        # Preserve the invalid-slot sentinel outside short rows.
        for job in range(pid + NUM * tiles, NUM * 65, grid):
            gl.store(t.slots + job % NUM * 2080 + job // NUM * 32 + lanes(32), -1)
    _sync(c)
    if pid < NUM * 3:
        i = lanes(4096)
        s = gl.load(f + pid * 2080 + i, i < extent, -float("inf"))
        peak = gl.max(s, 0)
        # Page zero is the graph warmup sentinel. Empty rows contribute
        # zero, including when all 2080 slots are masked.
        empty = peak == -float("inf")
        z = gl.exp(s - gl.where(empty, 0.0, peak))
        denom = gl.where(empty, 1.0, gl.sum(z, 0))
        gl.store(f + pid * 2080 + i, z / denom, i < 2080)
    _sync(c)
    PARTS: gl.constexpr = 64 if NUM == 6 or NUM == 1 else 32
    # Each row has an extra partition for its causal suffix. Split the
    # 65 draft partitions by value column to keep 130 CTAs active
    # and pair the partials below before adding the tail.
    PIECES: gl.constexpr = 2 if NUM == 1 else 1
    VLEN: gl.constexpr = 256 // PIECES
    VL: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    vt = gl.arange(0, 32, layout=gl.SliceLayout(1, VL))
    if NUM == 6:
        # The same CTA consumes its three value fragments. Partition p
        # and p + 32 remain separate until the ordered FP32 merge.
        for ii in gl.static_range(3):
            part = lo + ii * parts
            if part < 65:
                j = part * 32 + vrows
                v = (
                    values.index(ii)
                    .load(LV)
                    .to(gl.float8e4nv, bitcast=True)
                    .to(gl.float32)
                )
                prob = f + owner * 6240 + j
                dst = f + PV_OFFSET + (owner * 65 + part) * 768 + vcols
                for h in gl.static_range(3):
                    scale = gl.load(prob + h * 2080)
                    gl.store(dst + h * 256, gl.sum(v * scale[:, None], 0))
    else:
        for block in range(pid, NUM * (PARTS + 1) * PIECES, grid):
            job = block % (NUM * (PARTS + 1))
            dim = (block // (NUM * (PARTS + 1))) * VLEN + gl.arange(
                0, VLEN, layout=gl.SliceLayout(0, VL)
            )
            row = job % NUM
            part = job // NUM
            tile_start = gl.where(part == PARTS, 2048, part * 32)
            tile_end = gl.where(part == PARTS, extent, gl.minimum(extent, 2048))
            a = gl.full((VLEN,), 0.0, gl.float32, layout=dim.type.layout)
            b = gl.full((VLEN,), 0.0, gl.float32, layout=dim.type.layout)
            third = gl.full((VLEN,), 0.0, gl.float32, layout=dim.type.layout)
            for start in range(tile_start, tile_end, PARTS * 32):
                j = start + vt
                idx = gl.load(t.slots + row * 2080 + j)
                da, db, dt = _pv_triple_2560(cache.v, f, row, j, idx, dim)
                a += da
                b += db
                third += dt
            dst = f + PV_OFFSET + (row * (PARTS + 1) + part) * 768
            gl.store(dst + dim, a)
            gl.store(dst + 256 + dim, b)
            gl.store(dst + 512 + dim, third)
    if proj is not None:
        # Keep L2 requests for output weights off the post-softmax critical path.
        prefetch_weight(proj, pid, 132, 2560 * 768)
    _sync(c)
    U: gl.constexpr = gl.BlockedLayout(
        [1, 2 if (NUM == 1) else 1], [1, 32], [4, 1], [1, 0]
    )
    for fold_job in range(pid, NUM * 12, grid):
        fold_row = fold_job // 12
        fold_ix = fold_job % 4 * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, U))
        fold_h = fold_job % 12 // 4
        fold_part = gl.arange(0, 32, layout=gl.SliceLayout(1, U))
        fold_src = f + PV_OFFSET + fold_row * (PARTS + 1) * 768 + fold_h * 256 + fold_ix
        fold_partials = gl.load(fold_src[None, :] + fold_part[:, None] * 768)
        if NUM == 1 or NUM == 6:
            # Match the four-lane draft: sum tiles p and p+32 first. Adding
            # the tail to tile zero earlier changes BF16 rounding downstream.
            fold_partials += gl.load(
                fold_src[None, :] + (fold_part[:, None] + 32) * 768
            )
        # Fold the suffix into fold_part zero to preserve FP32 accumulation order.
        fold_tail = gl.load(fold_src + PARTS * 768)
        fold_v = gl.sum(
            gl.where(
                fold_part[:, None] == 0,
                fold_partials + fold_tail[None, :],
                fold_partials,
            ),
            0,
        )
        fold_gate = gl.load(
            t.qkv + (first + fold_row) * 2048 + fold_h * 512 + 256 + fold_ix
        ).to(gl.float32)
        gl.store(
            t.gated + fold_row * 768 + fold_h * 256 + fold_ix,
            bf(fold_v) * sigmoid(fold_gate),
        )
    _sync(c)


@gluon.jit
def attention_2560(
    c,
    w,
    cache,
    t,
    base,
    first,
    ROWS: gl.constexpr,
    DRAFT: gl.constexpr,
    peers=None,
    rank=0,
    draft_send=None,
):
    NUM: gl.constexpr = 1 if DRAFT else ROWS
    # 1024 partition counters, then five 256-bin histograms per row.
    ID_OFFSET: gl.constexpr = 1024 + 1280 * (4 if NUM == 1 else NUM)
    length = base + first + NUM
    index = t.partial + ROWS * 2048 * 4
    # K=2560 gives 80 FP8 or 160 BF16 MMA steps. Keep four interleaved
    # splits for QKV and eight for the independent BF16 index projection.
    if DRAFT:
        project_tiles_2560(t.mixed, w[0], None, t.partial, ROWS, 2048, 2560, 4, False)
    else:
        quant_2560(c, t.mixed, t.fp8, t.scale, ROWS, 2560)
        project_tiles_2560(t.fp8, w[0], None, t.partial, ROWS, 2048, 2560, 4, True)
    project_tiles_2560(t.mixed, w[4], None, index, ROWS, 640, 2560, 8, False)
    _sync(c)
    reduce_tiles_2560(t.partial, t.qkv, t.scale, w[1], ROWS, 2048, 4)
    # At R=6 the 192 QKV reductions leave 60 CTAs with a second job
    # on the 132-CTA grid. Give the 60 index tiles to different workers.
    reduce_tiles_2560(
        index, t.ba, None, None, ROWS, 640, 8, shift=64 if ROWS == 6 else 0
    )
    _sync(c)
    prepare(c, w, cache, t, base, first, ROWS, DRAFT, 3)
    if length >= 2052:
        score(c, t, cache, length, NUM)
        select_2560(
            c,
            cache.scores,
            cache.pitch,
            length,
            t.indices,
            t.indices + ID_OFFSET,
            NUM,
        )
    paged_2560(
        c,
        cache,
        t,
        first,
        length,
        NUM,
        w[2] if NUM == 6 and not DRAFT else None,
    )
    # A 2560-wide output spans 160 16-column tiles. More than one
    # wave is necessary on both the 132- and 144-CTA grids.
    if not DRAFT:
        pid = gl.program_id(0)
        tile = (pid % 4) * (gl.num_programs(0) // 4) + pid // 4
        pre = _pre_o_2560(w[2], tile)
        quant_2560(c, t.gated, t.fp8, t.scale, NUM, 768)
        _chain_o_2560(c, t, w, pre, NUM, peers, rank)
    else:
        project_tiles_2560(t.gated, w[2], None, t.partial, NUM, 2560, 768, 4, False)
        _sync(c)
        reduce_tiles_2560(
            t.partial,
            t.local,
            t.scale,
            w[3],
            NUM,
            2560,
            4,
            draft_send=draft_send,
        )
        if draft_send is None:
            _sync(c)


@gluon.jit(do_not_specialize=["rank"])
def qwen38_qsa_tp8(
    c,
    peers,
    rank,
    x,
    y,
    hc,
    w,
    experts,
    cache,
    t,
    s,
    final_hc,
    next_hc,
    continuation,
    prepared: gl.constexpr,
    R: gl.constexpr = 4,
    block_hc: gl.constexpr = False,
):
    ROWS: gl.constexpr = R
    gl.static_assert(ROWS == 4 or ROWS == 6)
    begin(c)
    # The indexer projection reads BF16 weights independently of FP8 QKV.
    prefetch_weight(w[4], gl.program_id(0), 132, 640 * 2560 * 2)
    if not prepared:
        mixer_2560(c, x, hc[0], t, ROWS, 10240, 0, False)
    base = gl.maximum(0, gl.load(cache.seq_lens)) - ROWS
    attention_2560(c, w, cache, t, base, 0, ROWS, False, peers, rank)
    finish_2560(
        c,
        peers,
        rank,
        x,
        y,
        hc[1],
        experts,
        t,
        s,
        0,
        ROWS,
        10240,
        False,
        next_hc,
        continuation,
        block_hc=block_hc,
    )
    if final_hc is not None:
        _sync(c)
        mixer_2560(c, y, final_hc, t, ROWS, 10240, 0, False)
