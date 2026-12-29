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
    _publish_groups,
    prepare,
    score,
    select_2048,
    select_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.peer import begin, receive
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
    ancestors,
    prefix,
    ID_OFFSET: gl.constexpr,
    selected=None,
):
    threshold = count if cache.tree is not None else length
    idx = j
    # A tree can straddle the dense/sparse transition. Short branches
    # use all their keys even when another branch required selection.
    if threshold >= 2052:
        if selected is not None:
            group = selected
        else:
            group = gl.load(t.indices + ID_OFFSET + row * 512 + j // 4, j < 2048, 0)
        idx = gl.where(j < 2048, group * 4 + j % 4, count // 4 * 4 + j - 2048)
    valid = (j < 2051) & (idx < count)
    physical = slot(cache.table, gl.where(valid, idx, 0), cache.strides[0])
    if cache.tree is not None:
        # The physical page lookup no longer depends on an ancestor
        # lookup. The ancestor offsets live in one warp's registers.
        branch = gl.gather(ancestors, (idx - prefix) & (cache.tree[5] - 1), axis=0)
        physical = gl.where(idx >= prefix, branch, physical)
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
    group_peers=None,
    group_rank=None,
):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    extent = gl.minimum(length, 2051)
    ID_OFFSET: gl.constexpr = 21504 if NUM == 16 else 6144
    PV_OFFSET: gl.constexpr = 4160 * (16 if NUM == 16 else 4)
    f = t.partial
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    # A final partial tile fits in the 2080-slot stride, including the causal suffix.
    d = gl.arange(0, 256, layout=gl.SliceLayout(0, L))
    tile = gl.arange(0, 32, layout=gl.SliceLayout(1, L))
    # Resolve 32 slots once for both query heads. PV reuses them after
    # the softmax instead of keeping the value tiles live across barriers.
    tiles = gl.cdiv(extent, 32)
    if cache.tree is not None:
        # Pin a CTA to one row across all its tiles. Its two Q vectors
        # and ancestor translations are invariant across the whole loop.
        Path, Prefix, LogicalRows, _Boundary, _Own, Width = cache.tree
        owner = pid % NUM
        parts = (grid + NUM - 1 - owner) // NUM
        count = gl.load(LogicalRows + owner).to(gl.int32) + 1
        prefix = gl.load(Prefix).to(gl.int32)
        q0 = gl.load(t.queries + owner * 512 + d).to(gl.float32)
        q1 = gl.load(t.queries + owner * 512 + 256 + d).to(gl.float32)
        depth = lanes(32)
        live = (depth < Width) & (depth < count - prefix) & (prefix >= 0)
        node = gl.load(Path + owner * Width + depth, live, 0)
        ancestors = slot(
            cache.table, gl.where(live, prefix + node, 0), cache.strides[0]
        )
        lo, hi, step = pid // NUM, tiles, parts
    else:
        lo, hi, step = pid, NUM * tiles, grid
        ancestors, prefix = None, None
    STAGE: gl.constexpr = (NUM == 4 or NUM == 16) and cache.tree is not None
    if STAGE:
        # At least 132 CTAs cover 65 tiles per row. One CTA handles at
        # most nine tiles for 16 rows, or two for four draft lanes.
        offset = lanes(64 if NUM == 4 else 512)
        if group_peers is not None:
            # One lane per selected group. Poll the epoch in the consuming
            # CTA instead of collecting all 8192 IDs behind a grid barrier.
            # Its four positions can map to different branch-local slots.
            gl.static_assert(NUM == 16)
            position = (
                (lo + offset % 128 // 8 * parts) * 32 + offset % 8 * 4 + offset // 128
            )
            selected = gl.full((512,), 0, gl.int32, layout=offset.type.layout)
            if length >= 2052:
                local = gl.load(group_peers + group_rank).to(gl.pointer_type(gl.int64))
                epoch = gl.load(c + 1)
                idx = owner * 512 + gl.minimum(position // 4, 511)
                selected = receive(local + 163840 + idx, epoch).to(gl.int32)
                gl.store(
                    t.indices + ID_OFFSET + idx,
                    selected,
                    (offset < 128) & (position < 2048),
                )
        else:
            position = (lo + offset // 32 * parts) * 32 + offset % 32
            selected = None
        mapped = _map_slots(
            cache,
            t,
            owner,
            position,
            count,
            length,
            ancestors,
            prefix,
            ID_OFFSET,
            selected,
        )
        gl.store(t.slots + owner * 2080 + position, mapped, position < 2080)
        gl.barrier()
    if STAGE:
        # Each CTA owns every 'parts'-th tile. Issue two independent K
        # reads before either dot product, including the odd tail.
        for job in range(lo, hi, 2 * parts):
            j = job * 32 + tile
            nxt = j + parts * 32
            slots = t.slots + owner * 2080
            idx0 = gl.load(slots + j)
            idx1 = gl.load(slots + nxt, nxt < 2080, -1)
            raw = ()
            for g in gl.static_range(2):
                kidx = idx0 if g == 0 else idx1
                raw += (
                    gl.load(
                        cache.k + kidx[:, None] * 256 + d[None, :],
                        kidx[:, None] >= 0,
                        0,
                    ),
                )
            for group in gl.static_range(2):
                col = j if group == 0 else nxt
                idx = idx0 if group == 0 else idx1
                k = raw[group].to(gl.float8e4nv, bitcast=True).to(gl.float32)
                for h in gl.static_range(2):
                    q = q0 if h == 0 else q1
                    logits = gl.sum(k * q[None, :], 1) * 0.0625
                    gl.store(
                        f + (owner * 2 + h) * 2080 + col,
                        gl.where(idx >= 0, logits, -float("inf")),
                        col < 2080,
                    )
    else:
        for job in range(lo, hi, step):
            if cache.tree is not None:
                row = owner
                base = job * 32
            else:
                row = job % NUM
                count = length - NUM + row + 1
                base = job // NUM * 32
            j = base + lanes(32)
            idx = _map_slots(
                cache, t, row, j, count, length, ancestors, prefix, ID_OFFSET
            )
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
                if cache.tree is not None:
                    q = q0 if h == 0 else q1
                else:
                    q = gl.load(t.queries + head * 256 + d).to(gl.float32)
                logits = gl.sum(k * q[None, :], 1) * 0.0625
                gl.store(f + head * 2080 + j, gl.where(idx >= 0, logits, -float("inf")))
    if not STAGE:
        # Preserve the invalid-slot sentinel outside short rows.
        for job in range(pid + NUM * tiles, NUM * 65, grid):
            gl.store(t.slots + job % NUM * 2080 + job // NUM * 32 + lanes(32), -1)
    _sync(c)
    if pid < NUM * 2:
        i = lanes(4096)
        s = gl.load(f + pid * 2080 + i, i < extent, -float("inf"))
        peak = gl.max(s, 0)
        if cache.tree is not None:
            # Page zero is the graph warmup sentinel. Empty rows contribute
            # zero, including when all 2080 slots are masked.
            empty = peak == -float("inf")
            z = gl.exp(s - gl.where(empty, 0.0, peak))
            denom = gl.where(empty, 1.0, gl.sum(z, 0))
        else:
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
    if STAGE:
        # Reduce four interleaved V rows within a warp. Each warp owns
        # disjoint channels, so neither head needs a shared-memory reduction.
        VL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 4], [1, 0])
    else:
        VL: gl.constexpr = gl.BlockedLayout(
            [1, 8 if cache.tree is not None else 4], [1, 32], [4, 1], [1, 0]
        )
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
        if STAGE:
            # Issue both value reads before either reduction. Partition 32
            # owns only the causal tail, so mask the second read of both
            # values and probabilities to keep it inside the row.
            j = tile_start + vt
            first_slot = gl.load(t.slots + row * 2080 + j)
            second_slot = gl.load(t.slots + row * 2080 + j + 1024, part < PARTS, -1)
            raw_v = ()
            probs = ()
            for ii in gl.static_range(2):
                vix = first_slot if ii == 0 else second_slot
                raw_v += (
                    gl.load(
                        cache.v + vix[:, None] * 256 + dim[None, :],
                        vix[:, None] >= 0,
                        0,
                    ),
                )
            for ii in gl.static_range(2):
                for hh in gl.static_range(2):
                    probs += (
                        gl.load(
                            f + row * 4160 + j + ii * 1024 + hh * 2080,
                            (part < PARTS) | (ii == 0),
                            0.0,
                        ),
                    )
            for ii in gl.static_range(2):
                val = raw_v[ii].to(gl.float8e4nv, bitcast=True).to(gl.float32)
                a += gl.sum(val * probs[ii * 2][:, None], 0)
                b += gl.sum(val * probs[ii * 2 + 1][:, None], 0)
        else:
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
    U: gl.constexpr = gl.BlockedLayout(
        [1, 2 if cache.tree is not None else 1], [1, 32], [4, 1], [1, 0]
    )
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
    peers=None,
    rank=None,
    draft_pairs: gl.constexpr = False,
    staged=None,
):
    NUM: gl.constexpr = 1 if DRAFT and cache.tree is None else ROWS
    ID_OFFSET: gl.constexpr = 21504 if NUM == 16 else 6144
    if cache.tree is not None:
        base = gl.load(cache.tree[1]).to(gl.int32)
        length = base + cache.tree[5]
        logical = cache.tree[2]
    else:
        length = base + first + NUM
        logical = None
    index = t.partial + ROWS * 1536 * 4
    if DRAFT:
        gl.static_assert(not draft_pairs or (ROWS == 4 and cache.tree is not None))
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
                draft_pairs=draft_pairs,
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
                    draft_pairs=draft_pairs,
                )
    else:
        quant_2048(c, t.mixed, t.fp8, t.scale, ROWS, 2048, qkv=True)
        if ROWS == 16:
            # Index weights are BF16 and do not consume the quantized activations.
            # Schedule two tiles first on the CTAs outside the quantization fence.
            pid = gl.program_id(0)
            if pid < 96:
                project_tiles_2048(
                    t.fp8, w[0], None, t.partial, ROWS, 1536, 2048, 4, True, tile_id=pid
                )
            else:
                workers = gl.num_programs(0) - 96
                # Rotate the index workers by 16 so quantizers 96..111
                # get the shortest queues, including on a 132-CTA grid.
                i = gl.where(pid >= 112, pid - 112, pid - 112 + workers)
                for j in range(i, 80, workers):
                    project_tiles_2048(
                        t.mixed, w[4], None, index, ROWS, 640, 2048, 8, False, tile_id=j
                    )
        else:
            if staged is None:
                project_tiles_2048(
                    t.fp8, w[0], None, t.partial, ROWS, 1536, 2048, 4, True
                )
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
        shift=24 * ROWS if ROWS <= 4 else 0,
    )
    _sync(c)
    prepare(c, w, cache, t, base, first, ROWS, DRAFT, 2)
    if length >= 2052:
        if NUM == 16 and peers is not None:
            # Index weights and compressed keys are replicated. A rank
            # scores four queries and shares the logical IDs, leaving KV
            # page translation and both local attention heads on each rank.
            owner = rank % 4
            score(c, t, cache, length, 4, 2, owner)
            select_2048(
                c,
                cache.scores,
                cache.pitch,
                length,
                t.indices,
                t.indices + 6144,
                4,
                logical + owner * 4,
            )
            _publish_groups(c, peers, rank, t.indices, 163840)
        else:
            score(c, t, cache, length, NUM, 2)
            select_2048(
                c,
                cache.scores,
                cache.pitch,
                length,
                t.indices,
                t.indices + ID_OFFSET,
                NUM,
                logical,
            )
    paged_2048(c, cache, t, first, length, NUM, hc_down, peers, rank)
    if DRAFT:
        project_tiles_2048(t.gated, w[2], None, t.partial, NUM, 2048, 512, 4, False)
        _sync(c)
        # Match the BF16 pairs sent by each CTA in the draft TP exchange.
        B: gl.constexpr = 64 if NUM == 4 else 128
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
    ROWS: gl.constexpr = 16 if cache.tree is not None else 4
    staged = stage_block_qkv_2048(c, w[0]) if stage_qkv else None
    begin(c)
    # The indexer projection reads BF16 weights independently of FP8 QKV.
    prefetch_weight(w[4], gl.program_id(0), 132, 640 * 2048 * 2)
    if not prepared:
        mixer_2048(c, x, hc[0], t, ROWS, 8192, 0, False, next_projection=w[0])
    base = gl.maximum(0, gl.load(cache.seq_lens)) - ROWS
    projected = attention_2048(
        c, w, cache, t, base, 0, ROWS, False, hc[1][1], peers, rank, staged=staged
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
def _peer_slots_2560(
    c, peers, rank, cache, row, lo, parts, count, length, ancestors, prefix, slots
):
    # Consume the tagged selector mailbox directly on the CTA that uses
    # each QK tile. A page-aligned group needs only one page translation.
    i = lanes(128)
    group = (lo + i // 8 * parts) * 8 + i % 8
    if (length >= 2052) & (count >= 2052):
        local = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
        # Only indices 0..511 are published. Never wait on an invalid
        # word, even for lanes belonging to the short final tile.
        addr = local + 204800 + row * 512 + (group & 511)
        selected = receive(addr, gl.load(c + 1)).to(gl.int32)
        first = gl.where(group < 512, selected * 4, count // 4 * 4 + (group - 512) * 4)
    else:
        first = group * 4
    page_size = cache.strides[0]
    live = (group < 513) & (first < count)
    base = slot(cache.table, gl.where(live, first, 0), page_size)
    entries = ()
    for k in gl.static_range(4):
        idx = first + k
        valid = (group * 4 + k < 2051) & (idx < count)
        if page_size % 4 == 0:
            physical = gl.where(base > 0, base + k, 0)
        else:
            physical = slot(cache.table, gl.where(valid, idx, 0), page_size)
        # One selected group can straddle the committed prefix. Resolve
        # each speculative token against the branch, including siblings.
        branch = gl.gather(ancestors, (idx - prefix) & (cache.tree[5] - 1), axis=0)
        resolved = gl.where(idx >= prefix, branch, physical)
        entries += (gl.where(valid & (resolved > 0), resolved, -1),)
    even = gl.join(entries[0], entries[2])
    odd = gl.join(entries[1], entries[3])
    indices = gl.reshape(gl.join(even, odd), (512,))
    x = gl.arange(0, 512, layout=gl.BlockedLayout([4], [32], [4], [0]))
    j = (lo + x // 32 * parts) * 32 + x % 32
    gl.store(
        slots + row * 2080 + j, gl.convert_layout(indices, x.type.layout), j < 2080
    )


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
def paged_2560(
    c, cache, t, first, length, NUM: gl.constexpr, peers=None, rank=None, proj=None
):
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
    if cache.tree is not None:
        Path, Prefix, LogicalRows, _Boundary, _Own, Width = cache.tree
        count = gl.load(LogicalRows + owner).to(gl.int32) + 1
        prefix = gl.load(Prefix).to(gl.int32)
        depth = lanes(32)
        live = (depth < Width) & (depth < count - prefix) & (prefix >= 0)
        node = gl.load(Path + owner * Width + depth, live, 0)
        ancestors = slot(
            cache.table, gl.where(live, prefix + node, 0), cache.strides[0]
        )
    else:
        count = length - NUM + owner + 1
        ancestors, prefix = None, None
    STAGE: gl.constexpr = NUM == 16 and cache.tree is not None
    if NUM == 6:
        # In both resident grids a row has 22 or 24 CTAs. Three
        # 32-token tiles per CTA cover all 65 partitions. Gather each
        # physical slot just once, then keep the V bytes across softmax.
        # Keep K lane order untouched. Use the four-lane PV reduction
        # from the tree for each of the six verifier rows.
        LV: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 4], [1, 0])
        vcols = gl.arange(0, 256, layout=gl.SliceLayout(0, LV))
        vrows = gl.arange(0, 32, layout=gl.SliceLayout(1, LV))
        prepared = ()
        for ii in gl.static_range(3):
            part = lo + ii * parts
            pos = part * 32 + lanes(32)
            ids = _map_slots(cache, t, owner, pos, count, count, None, None, ID_OFFSET)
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
    elif STAGE:
        # Resolve all pages at once and reuse these slots for both QK and PV.
        if peers is not None:
            _peer_slots_2560(
                c,
                peers,
                rank,
                cache,
                owner,
                lo,
                parts,
                count,
                length,
                ancestors,
                prefix,
                t.slots,
            )
        else:
            offset = lanes(512)
            position = (lo + offset // 32 * parts) * 32 + offset % 32
            mapped = _map_slots(
                cache, t, owner, position, count, length, ancestors, prefix, ID_OFFSET
            )
            gl.store(t.slots + owner * 2080 + position, mapped, position < 2080)
        gl.barrier()
    if STAGE:
        # Each CTA owns every 'parts'-th tile. Issue two independent K
        # reads before either dot product, including the odd tail.
        for job in range(lo, hi, 2 * parts):
            j = job * 32 + tile
            nxt = j + parts * 32
            slots = t.slots + owner * 2080
            idx0 = gl.load(slots + j)
            idx1 = gl.load(slots + nxt, nxt < 2080, -1)
            raw = ()
            for g in gl.static_range(2):
                kidx = idx0 if g == 0 else idx1
                raw += (
                    gl.load(
                        cache.k + kidx[:, None] * 256 + d[None, :],
                        kidx[:, None] >= 0,
                        0,
                    ),
                )
            for group in gl.static_range(2):
                col = j if group == 0 else nxt
                idx = idx0 if group == 0 else idx1
                k = raw[group].to(gl.float8e4nv, bitcast=True).to(gl.float32)
                for h in gl.static_range(3):
                    q = q0 if h == 0 else (q1 if h == 1 else q2)
                    logits = gl.sum(k * q[None, :], 1) * 0.0625
                    gl.store(
                        f + (owner * 3 + h) * 2080 + col,
                        gl.where(idx >= 0, logits, -float("inf")),
                        col < 2080,
                    )
    elif NUM != 6:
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
                ancestors,
                prefix,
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
    if not STAGE and NUM != 6:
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
    if NUM == 16:
        # Reduce four interleaved V rows within a warp. Each warp owns
        # disjoint channels, so no head needs a shared-memory reduction.
        VL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 4], [1, 0])
    else:
        VL: gl.constexpr = gl.BlockedLayout(
            [1, 8 if cache.tree is not None else 4], [1, 32], [4, 1], [1, 0]
        )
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
            if STAGE:
                # Both tiles reuse resolved slots. Read their indices together
                # before fetching values. Partition 32 owns just the causal tail.
                j = tile_start + vt
                first_slot = gl.load(t.slots + row * 2080 + j)
                second_slot = gl.load(t.slots + row * 2080 + j + 1024, part < PARTS, -1)
                a, b, third = _pv_triple_2560(cache.v, f, row, j, first_slot, dim)
                if part < PARTS:
                    da, db, dt = _pv_triple_2560(
                        cache.v, f, row, j + 1024, second_slot, dim
                    )
                    a += da
                    b += db
                    third += dt
            else:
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
        [1, 2 if NUM == 1 or cache.tree is not None else 1], [1, 32], [4, 1], [1, 0]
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
    hc_down=None,
    peers=None,
    rank=0,
    draft_send=None,
):
    NUM: gl.constexpr = 1 if DRAFT and cache.tree is None else ROWS
    # 1024 partition counters, then five 256-bin histograms per row.
    ID_OFFSET: gl.constexpr = 1024 + 1280 * (4 if NUM == 1 else NUM)
    if cache.tree is not None:
        base = gl.load(cache.tree[1]).to(gl.int32)
        length = base + cache.tree[5]
        logical = cache.tree[2]
    else:
        length = base + first + NUM
        logical = None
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
    SHARE: gl.constexpr = NUM == 16 and peers is not None and cache.tree is not None
    owner = rank % 4 if SHARE else None
    prepare(c, w, cache, t, base, first, ROWS, DRAFT, 3, owner)
    if length >= 2052:
        if SHARE:
            # Index weights and compressed keys are replicated. A rank
            # scores four queries and shares the logical IDs, leaving KV
            # page translation and the three local attention heads on each rank.
            score(c, t, cache, length, 4, 3, owner)
            select_2560(
                c,
                cache.scores,
                cache.pitch,
                length,
                t.indices,
                t.indices + 6144,
                4,
                logical + owner * 4,
            )
            _publish_groups(c, peers, rank, t.indices, 204800)
        else:
            score(c, t, cache, length, NUM, 3)
            select_2560(
                c,
                cache.scores,
                cache.pitch,
                length,
                t.indices,
                t.indices + ID_OFFSET,
                NUM,
                logical,
            )
    paged_2560(
        c,
        cache,
        t,
        first,
        length,
        NUM,
        peers,
        rank,
        w[2] if NUM == 6 and not DRAFT else None,
    )
    # A 2560-wide output spans 160 16-column tiles. More than one
    # wave is necessary on both the 132- and 144-CTA grids.
    if (NUM == 4 or NUM == 6) and not DRAFT:
        pid = gl.program_id(0)
        tile = (pid % 4) * (gl.num_programs(0) // 4) + pid // 4
        pre = _pre_o_2560(w[2], tile)
        quant_2560(c, t.gated, t.fp8, t.scale, NUM, 768)
        _chain_o_2560(c, t, w, pre, NUM, peers, rank)
    else:
        if DRAFT:
            project_tiles_2560(t.gated, w[2], None, t.partial, NUM, 2560, 768, 4, False)
        else:
            quant_2560(c, t.gated, t.fp8, t.scale, NUM, 768)
            project_tiles_2560(t.fp8, w[2], None, t.partial, NUM, 2560, 768, 4, True)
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
    ROWS: gl.constexpr = 16 if cache.tree is not None else R
    gl.static_assert(ROWS == 4 or ROWS == 6 or ROWS == 16)
    begin(c)
    # The indexer projection reads BF16 weights independently of FP8 QKV.
    prefetch_weight(w[4], gl.program_id(0), 132, 640 * 2560 * 2)
    if not prepared:
        mixer_2560(c, x, hc[0], t, ROWS, 10240, 0, False)
    base = gl.maximum(0, gl.load(cache.seq_lens)) - ROWS
    attention_2560(c, w, cache, t, base, 0, ROWS, False, None, peers, rank)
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
        None,
        None,
        next_hc,
        continuation,
        block_hc=block_hc,
    )
    if final_hc is not None:
        _sync(c)
        mixer_2560(c, y, final_hc, t, ROWS, 10240, 0, False)
