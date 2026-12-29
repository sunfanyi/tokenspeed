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

"""QSA projection postprocessing, index scoring and sparse selection."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _emit_groups,
    bf,
    lanes,
    prefetch_weight,
    rotate,
    slot,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import _row_sync, _sync

_SCORE_ORIGIN = gl.constexpr(0x4200)


_DRAFT_TILE = gl.constexpr(256)


@gluon.jit
def prepare(
    C,
    W,
    cache,
    tmp,
    basepos,
    first,
    ROWS: gl.constexpr,
    DRAFT: gl.constexpr,
    HEADS: gl.constexpr,
    owner=None,
):
    Proj = tmp.qkv
    Index = tmp.ba
    Queries = tmp.queries
    IQ = tmp.recurrent
    Table, Ring, Blocks = cache.table, cache.ring, cache.blocks
    K, V, Pos, Rope = cache.k, cache.v, cache.pos, cache.rope
    Staged, Positions, Logical, Recent = cache.staging
    Raw, Compressed, RPos = cache.fields
    Norm, QNorm = W[8], W[7]
    PageSize, Capacity, PosStride, RawStride, CompressedStride, RPosStride = (
        cache.strides
    )
    # Tree lanes have distinct queries and write slots even at equal depths.
    num: gl.constexpr = 1 if DRAFT and cache.tree is None else ROWS
    length = basepos + first + num
    if cache.tree is not None:
        Path, _Prefix, LogicalRows, Boundary, Own, Width = cache.tree
        length = basepos + Width
    # Interleaved (Q, gate) pairs and a single (K, V) pair per TP rank.
    pairs: gl.constexpr = HEADS + 1
    cols: gl.constexpr = pairs * 512
    pid = gl.program_id(0)
    if pid < ROWS * pairs:
        t = pid // pairs
        h = pid % pairs
        logical = basepos + t
        if cache.tree is not None:
            logical = gl.load(LogicalRows + t)
        if (
            (length > 0)
            & (logical < length)
            & (logical >= 0)
            & (logical < Capacity)
            & ((h == HEADS) | ((t >= first) & (t < first + num)))
        ):
            j = lanes(256)
            X = Proj + t * cols + h * 512
            x = gl.load(X + j).to(gl.float32)
            gain = gl.load(gl.where(h == HEADS, W[6] + j, W[5] + j)).to(gl.float32)
            y = x * gl.rsqrt(gl.sum(x * x, 0) / 256.0 + 1.0e-6) * (1.0 + gain)
            y = rotate(y, Pos + t, PosStride, Rope, 256)
            if h == HEADS:
                if DRAFT:
                    row = gl.load(Recent + t).to(gl.int64)
                elif cache.tree is not None:
                    row = slot(Table, basepos + gl.load(Own + t), PageSize)
                else:
                    row = slot(Table, logical, PageSize)
                if not DRAFT:
                    page = gl.load(Ring + logical // 64).to(gl.int64)
                    gl.store(
                        Recent + t, gl.where(page > 0, page * 64 + logical % 64, 0)
                    )
                    gl.store(Logical + t, logical)
                if not DRAFT or cache.tree is not None:
                    # Draft lanes keep the previous steps' ancestors. The target
                    # verifier stages all nodes for commit_tree_keys, which
                    # publishes only the accepted path after sampling.
                    node = gl.load(Own + t) if cache.tree is not None else t
                    axis = lanes(4)
                    gl.store(
                        Positions + 3 * node + axis,
                        gl.load(Pos + t + axis * PosStride, axis < 3, 0),
                        axis < 3,
                    )
                    gl.store(
                        Staged + node * 128 + j,
                        gl.load(Index + t * 640 + 512 + j, j < 128, 0.0),
                        j < 128,
                    )
                if row > 0:
                    z = gl.load(X + 256 + j).to(gl.float32)
                    gl.store(
                        K + row * 256 + j,
                        y.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
                    )
                    gl.store(
                        V + row * 256 + j,
                        z.to(gl.float8e4nv).to(gl.uint8, bitcast=True),
                    )
            else:
                if DRAFT:
                    y = bf(y).to(gl.float8e4nv).to(gl.float32)
                gl.store(Queries + ((t - first) * HEADS + h) * 256 + j, y)
    # All ranks produce boundary keys, but a shared selector consumes only
    # four of the sixteen index queries on each rank.
    local_rows: gl.constexpr = num if owner is None else 4
    query_start: gl.constexpr = (
        (48 if num == 16 else 12) if HEADS == 2 else ROWS * pairs
    )
    local_query = pid - query_start
    if (local_query >= 0) & (local_query < local_rows * 4) & (length >= 2052):
        query = local_query if owner is None else local_query + owner * 16
        t = first + query // 4
        d = lanes(128)
        x = gl.load(Index + t * 640 + query % 4 * 128 + d).to(gl.float32)
        gain = gl.load(QNorm + d).to(gl.float32)
        y = x * gl.rsqrt(gl.sum(x * x, 0) / 128.0 + 1.0e-6) * bf(1.0 + gain)
        gl.store(IQ + query * 128 + d, rotate(y, Pos + t, PosStride, Rope, 128))
    # Each complete, immutable compressed page holds 64 BF16 keys of width 128.
    # Six verifier rows use 24 QKV, 24 index and 6 boundary CTAs.
    prefetch_first: gl.constexpr = 54 if num == 6 else 52
    if (pid >= prefetch_first) & (length >= 2052):
        pages = gl.minimum(basepos, Capacity) // 256
        for j in range(
            pid - prefetch_first, pages, gl.num_programs(0) - prefetch_first
        ):
            page = gl.load(Blocks + j).to(gl.int64)
            if page > 0:
                prefetch_weight(
                    Compressed + page * CompressedStride, 0, 1, 64 * 128 * 2
                )
    # Catch-up starts a new draft round. Single-row steps may
    # only reuse keys whose logical positions match this round.
    if DRAFT and ROWS > 1 and cache.tree is None and pid == 0:
        gl.store(Logical + lanes(4), -9223372036854775808)
    # A group ending in this window may straddle the previous window.
    # Read the prior keys before overwriting any of the ring slots.
    if HEADS == 2:
        t = pid - (112 if num == 16 else 28)
    else:
        t = local_query - local_rows * 4
        if local_rows == 16:
            t = gl.where(t < 0, t + gl.num_programs(0), t)
    if (t >= 0) & (t < ROWS):
        logical = basepos + t
        if cache.tree is not None:
            logical = gl.load(LogicalRows + t)
        if (
            (logical >= 0)
            & (logical < length)
            & (logical < Capacity)
            & (logical % 4 == 3)
        ):
            ring = gl.load(Ring + logical // 64).to(gl.int64)
            page = gl.load(Blocks + logical // 256).to(gl.int64)
            if (ring > 0) & (page > 0):
                d = lanes(128)
                x = gl.full((128,), 0.0, gl.float32, layout=d.type.layout)
                for j in gl.static_range(4):
                    row = t + j - 3
                    raw = Raw + ring * RawStride + j * 128
                    if ROWS == 1:
                        hit = gl.load(Logical + j) == logical - 3 + j
                        raw = gl.where(hit, Staged + j * 128, raw)
                    if cache.tree is not None:
                        depth = logical - 3 + j - basepos
                        node = gl.load(Path + t * Width + depth, depth >= 0, 0)
                        if DRAFT:
                            # The last key is the current projection. Every other
                            # lane ancestor was staged in a previous launch.
                            fresh = (
                                Index + t * 640 + 512 if j == 3 else Staged + node * 128
                            )
                        else:
                            fresh = Index + node * 640 + 512
                        source = gl.where(depth >= 0, fresh, raw)
                    else:
                        source = gl.where(row >= 0, Index + row * 640 + 512, raw)
                    x += gl.load(source + d).to(gl.float32)
                x *= 0.25
                gain = gl.load(Norm + d).to(gl.float32)
                y = x * gl.rsqrt(gl.sum(x * x, 0) / 128.0 + 1.0e-6) * bf(1.0 + gain)
                prev = RPos + ring * RPosStride
                if ROWS == 1:
                    prev = gl.where(gl.load(Logical) == logical - 3, Positions, prev)
                if cache.tree is not None:
                    depth = logical - 3 - basepos
                    head = gl.load(Path + t * Width + depth, depth >= 0, 0)
                    if DRAFT:
                        origin = gl.where(depth >= 0, Positions + head * 3, prev)
                        stride = 1
                    else:
                        origin = gl.where(depth >= 0, Pos + head, prev)
                        stride = gl.where(depth >= 0, PosStride, 1)
                    # Siblings can end at the same logical position. Never put
                    # speculative boundary keys in the committed page.
                    dst = Boundary + gl.load(Own + t) * 128
                else:
                    origin = gl.where(t >= 3, Pos + t - 3, prev)
                    stride = gl.where(t >= 3, PosStride, 1)
                    dst = (
                        Compressed + page * CompressedStride + logical % 256 // 4 * 128
                    )
                gl.store(dst + d, rotate(y, origin, stride, Rope, 128))
    if num == 6:
        block = pid - 54
    else:
        block = pid - 96 if owner is not None else (pid if num == 16 else pid - 32)
    if (block >= 0) & (block < local_rows * 5) & (length >= 2052):
        gl.store(tmp.indices + 1024 + block * 256 + lanes(256), 0)
    _sync(C)
    if DRAFT and cache.tree is None and pid < ROWS:
        # The following score and attention stages read compressed keys
        # and KV, already published above. Only a later launch reads the
        # raw keys and position metadata written below.
        logical = basepos + pid
        # Keep the last writer of each ring slot *per page*. Catch-up
        # may cross a page edge. A resumed prefix still needs the old page.
        if (
            (logical >= 0)
            & ((logical >= length - 4) | (logical % 64 >= 60))
            & (logical < length)
            & (logical < Capacity)
        ):
            ring = gl.load(Ring + logical // 64).to(gl.int64)
            if ring > 0:
                if ROWS == 1:
                    base = Staged
                    dst = Positions
                    gl.store(Logical + logical % 4, logical)
                else:
                    base = Raw + ring * RawStride
                    dst = RPos + ring * RPosStride
                d = lanes(128)
                gl.store(
                    base + logical % 4 * 128 + d,
                    gl.load(Index + pid * 640 + 512 + d),
                )
                if logical % 4 == 0:
                    j = lanes(4)
                    gl.store(
                        dst + j, gl.load(Pos + pid + j * PosStride, j < 3, 0), j < 3
                    )


@gluon.jit
def score(c, t, cache, length, NUM: gl.constexpr, HEADS: gl.constexpr, owner=None):
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    m = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    B: gl.constexpr = gl.BlockedLayout(
        [4 if HEADS == 2 and cache.tree is not None and NUM == 4 else 8, 1],
        [8, 4],
        [1, 4],
        [0, 1],
    )
    k = gl.arange(0, 128, layout=gl.SliceLayout(1, B))
    n = gl.arange(0, 64, layout=gl.SliceLayout(0, B))
    MMA: gl.constexpr = gl.ppu.PPUMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 16]
    )
    # Reuse all 128 query channels across pages. Each page supplies
    # 64 compressed keys for one 16 x 64 score tile.
    AL: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    # Reuse the current 64-key compressed page for all 24 verify
    # heads. The second MMA row group masks its upper eight rows.
    M: gl.constexpr = 32 if NUM == 6 else 16
    mi = gl.arange(0, M, layout=gl.SliceLayout(1, AL))
    ji = gl.arange(0, 128, layout=gl.SliceLayout(0, AL))
    GROUPS: gl.constexpr = 4 if NUM == 16 else 1
    group = gl.program_id(0) % GROUPS
    query = group if owner is None else owner
    if NUM == 6:
        head = query * 16 + mi
        a = gl.load(
            t.recurrent + head[:, None] * 128 + ji[None, :],
            head[:, None] < 24,
            0.0,
        )
    else:
        a = gl.load(
            t.recurrent + (query * 16 + mi[:, None] % (NUM * 4)) * 128 + ji[None, :]
        )
    aa = gl.convert_layout(
        a, gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    )
    if cache.tree is not None:
        Path, Prefix, LogicalRows, Boundary, _Own, Width = cache.tree
        prefix = gl.load(Prefix).to(gl.int32)
        committed = prefix // 4
        pages = gl.cdiv(committed, 64)
        tiles = pages + 1
    else:
        tiles = gl.cdiv(length // 4, 64)
    for block in range(gl.program_id(0) // GROUPS, tiles, gl.num_programs(0) // GROUPS):
        acc = gl.full((M, 64), 0.0, gl.float32, layout=MMA)
        if cache.tree is not None:
            # A single extra MMA tile covers all branch-local boundary keys.
            # Its columns are node IDs, mapped back to block IDs below.
            page = gl.load(cache.blocks + block, block < pages, 0).to(gl.int64)
            ptr = gl.where(
                block == pages, Boundary, cache.fields[1] + page * cache.strides[4]
            )
            live = gl.where(block == pages, n < Width, page > 0)
            b = gl.load(ptr + n[None, :] * 128 + k[:, None], live[None, :], 0.0)
        else:
            page = gl.load(cache.blocks + block).to(gl.int64)
            b = gl.load(
                cache.fields[1]
                + page * cache.strides[4]
                + n[None, :] * 128
                + k[:, None],
                page > 0,
                0.0,
            )
        bb = gl.convert_layout(
            b, gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
        )
        acc = gl.ppu.ppu0015.mma_v2(aa, bb, acc)
        if cache.tree is not None or NUM == 6:
            # A warp covers 32 consecutive keys. Keep one query's four
            # index heads in the same thread and reduce them only once.
            # Each thread now publishes two scores, with no duplicate
            # columns and no cross-warp reduction of the head dimension.
            Y: gl.constexpr = gl.BlockedLayout([4, 1], [1, 32], [2, 2], [1, 0])
            Z: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])
            positive = gl.maximum(gl.convert_layout(acc, Y), 0.0)
            values = gl.convert_layout(
                gl.sum(gl.reshape(positive, (M // 4, 4, 64)), 1), Z
            )
            rows = group * 4 + gl.arange(0, M // 4, layout=gl.SliceLayout(1, Z))
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, Z))
            if NUM == 6:
                columns = block * 64 + cols
                complete = (length - NUM + 1 + rows) // 4
                live_scores = (rows[:, None] < NUM) & (
                    columns[None, :] < complete[:, None]
                )
            elif block == pages:
                # The final tile's columns address nodes, not physical
                # pages. Resolve each row's own ancestors before ranking.
                columns = committed + cols
                node_rows = rows if owner is None else rows + owner * 4
                ends = (gl.load(LogicalRows + node_rows) + 1) // 4
                live_scores = columns[None, :] < ends[:, None]
                depths = columns * 4 + 3 - prefix
                nodes = gl.load(
                    Path + node_rows[:, None] * Width + depths[None, :],
                    live_scores,
                    0,
                )
                values = gl.gather(values, nodes, axis=1)
            else:
                columns = block * 64 + cols
                live_scores = rows[:, None] * 0 + columns[None, :] < committed
            digits = (values.to(gl.int32, bitcast=True) >> 16) - _SCORE_ORIGIN
            gl.atomic_add(
                t.indices
                + 1024
                + rows[:, None] * 256
                + gl.maximum(0, gl.minimum(255, digits)),
                1,
                mask=live_scores & (digits > 0),
                sem="relaxed",
            )
            gl.store(
                cache.scores + rows[:, None] * cache.pitch + columns[None, :],
                values,
                live_scores,
            )
        else:
            s = gl.maximum(gl.convert_layout(acc, L), 0.0)
            for local in gl.static_range(NUM // GROUPS):
                row = group * 4 + local
                v = gl.sum(gl.where(m[:, None] // 4 == local, s, 0.0), 0)
                column = block * 64 + col
                valid = column < (length - NUM + 1 + row) // 4
                # Count the high words before publishing the scores. Skipping
                # underflow avoids contention on the lowest bin.
                digit = (v.to(gl.int32, bitcast=True) >> 16) - _SCORE_ORIGIN
                hist = t.indices + 1024 + row * 256
                gl.atomic_add(
                    hist + gl.maximum(0, gl.minimum(255, digit)),
                    1,
                    mask=valid & (digit > 0),
                    sem="relaxed",
                )
                gl.store(cache.scores + row * cache.pitch + column, v, valid)
    _sync(c)


@gluon.jit
def _rank_low_2048(pool, count, rank):
    # All candidates have the same high word. Find the cutoff among at
    # most 64 low words and the number of ties needed at that cutoff.
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    i = gl.arange(0, 64, layout=gl.SliceLayout(1, L))
    j = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    a = gl.where(i < count, gl.load(pool + i, i < count, 0) & 65535, -1)
    b = gl.where(j < count, gl.load(pool + j, j < count, 0) & 65535, -1)
    greater = (b[None, :] > a[:, None]).to(gl.int32)
    same = (b[None, :] == a[:, None]).to(gl.int32)
    counts = gl.sum(greater | (same << 8), 1)
    left = rank - (counts & 255)
    winner = (i < count) & (left > 0) & (left <= (counts >> 8))
    result = gl.max(gl.where(winner, a | (left << 16), 0), 0)
    return result & 65535, result >> 16


@gluon.jit
def _select_sparse_2048(
    c,
    pool,
    totals,
    dst,
    row,
    part,
    parts,
    start,
    first,
    keys,
    count,
    key,
    contenders,
    rank,
):
    # One 512-key tile per CTA. Reuse the unused, zeroed second radix
    # histogram as an unordered list of (position, low word) candidates.
    # Positions are below 36 * 512, so the record fits a signed int32.
    valid = first < count
    high = keys & (-1 << 16)
    hit = valid & (high == key)
    index = gl.atomic_add(pool + 255 + first * 0, 1, mask=hit, sem="relaxed")
    record = (first << 16) | (keys & 65535)
    gl.store(pool + gl.where(hit, index, 0), record, hit)
    gl.store(totals + part, gl.sum((valid & (high > key)).to(gl.int32), 0))
    _row_sync(c, row, part, parts)
    # Each CTA computes the exact cutoff locally. Combine counts from
    # higher bins with candidate positions, never the atomic append order.
    z = lanes(64)
    above = gl.sum(gl.load(totals + z, z < part, 0), 0)
    records = gl.load(pool + z, z < contenders, 0)
    low, ties = _rank_low_2048(pool, contenders, rank)
    preceding = (z < contenders) & ((records >> 16) < start)
    greater = ((records & 65535) > low).to(gl.int32)
    same = ((records & 65535) == low).to(gl.int32)
    offsets = gl.sum(gl.where(preceding, greater | (same << 16), 0), 0)
    _emit_groups(
        dst,
        first,
        gl.where(valid, keys, -1),
        key | low,
        ties,
        above + (offsets & 65535),
        offsets >> 16,
    )


@gluon.jit
def select_2048(C, Scores, Pitch, length, Aux, IDs, ROWS: gl.constexpr, logical=None):
    # Each row selects 512 groups. The histogram covers only complete
    # groups of four. The remaining causal suffix is handled in paged().
    pid = gl.program_id(0)
    t = pid % ROWS
    part = pid // ROWS
    parts = (gl.num_programs(0) + ROWS - 1 - t) // ROWS
    if logical is not None:
        count = (gl.load(logical + t).to(gl.int32) + 1) // 4
    else:
        count = (length - ROWS + 1 + t) // 4
    scores = Scores + t * Pitch
    # At 64K context there are 16K complete groups. The verifier has
    # 8 or 9 CTAs per row, the four draft lanes 36. Keep one tile per
    # CTA through all radix passes and emission in both cases. Longer
    # contexts keep the same ordered overflow loop.
    BLOCK: gl.constexpr = (
        (2048 if ROWS == 16 else 512)
        if logical is not None
        else (1024 if ROWS >= 4 else 256)
    )
    d = lanes(256)
    # Disjoint histograms let rows finish after different pass counts.
    # Reserve the first 1024 words for partition totals.
    histograms = Aux + 1024
    key = gl.full((), 0, gl.int32)
    rank = gl.full((), 512, gl.int32)
    # Assign consecutive tiles to each program to break ties by position.
    # Keep the first tile in registers for both the radix passes and output.
    tiles = gl.cdiv(count, BLOCK)
    size = tiles // parts
    rem = tiles % parts
    start = (part * size + gl.minimum(part, rem)) * BLOCK
    stop = start + (size + (part < rem).to(gl.int32)) * BLOCK
    SCORE_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [4 if ROWS >= 4 else 1], [32], [4], [0]
    )
    first = start + gl.arange(0, BLOCK, layout=SCORE_LAYOUT)
    keys = gl.load(scores + first, first < count, 0.0).to(gl.int32, bitcast=True)
    # The producer has already published the high-word histogram.
    # If fewer than 512 scores were counted, no bin matches and digit
    # stays zero, selecting the same fallback as a saturated cutoff.
    prefix_mask = gl.full((), 0, gl.int32)
    contenders = gl.full((), 512, gl.int32)
    emitted = gl.full((), False, gl.int1)
    narrow = gl.full((), False, gl.int1)
    for b in gl.static_range(5):
        if (contenders > 1) & (prefix_mask != -1):
            hist = histograms + (b * ROWS + t) * 256
            if b > 0:
                amount = gl.where(narrow, gl.maximum(16 - 8 * b, 0), 32 - 8 * b)
                keep = (first < count) & ((keys & prefix_mask) == key)
                # After the high-word cutoff, the surviving bin is
                # typically sparse. Scatter only its matches instead of
                # building a 256-bin histogram per CTA, preserving the
                # block histogram for dense cutoffs and large tie groups.
                if logical is not None and contenders <= 256:
                    gl.atomic_add(
                        hist + ((keys >> amount) & 255), 1, mask=keep, sem="relaxed"
                    )
                    for j in range(start + BLOCK, stop, BLOCK):
                        i = j + lanes(BLOCK)
                        v = gl.load(scores + i, i < count, 0.0).to(
                            gl.int32, bitcast=True
                        )
                        valid = (i < count) & ((v & prefix_mask) == key)
                        gl.atomic_add(
                            hist + ((v >> amount) & 255), 1, mask=valid, sem="relaxed"
                        )
                else:
                    local = gl.histogram(
                        (keys >> amount) & 255, 256, mask=keep, layout=d.type.layout
                    )
                    for j in range(start + BLOCK, stop, BLOCK):
                        i = j + lanes(BLOCK)
                        v = gl.load(scores + i, i < count, 0.0).to(
                            gl.int32, bitcast=True
                        )
                        valid = (i < count) & ((v & prefix_mask) == key)
                        local += gl.histogram(
                            (v >> amount) & 255, 256, mask=valid, layout=d.type.layout
                        )
                    gl.atomic_add(hist + d, local, mask=local != 0, sem="relaxed")
                _row_sync(C, t, part, parts)
            bins = gl.arange(0, 256, layout=gl.BlockedLayout([8], [32], [4], [0]))
            n = gl.load(hist + 255 - bins)
            end = gl.cumsum(n, 0)
            match = (end - n < rank) & (end >= rank)
            if logical is not None:
                # There is at most one matching bin. Reduce its digit, the
                # rank inside it (1..512) and its capped count together.
                info = (
                    (255 - bins) | ((rank - end + n) << 8) | (gl.minimum(n, 257) << 18)
                )
                packed = gl.sum(gl.where(match, info, 0), 0)
                digit = packed & 255
                left = (packed >> 8) & 1023
                size_here = packed >> 18
            else:
                digit = gl.sum(gl.where(match, 255 - bins, 0), 0)
                left = gl.sum(gl.where(match, rank - end + n, 0), 0)
                size_here = gl.sum(gl.where(match, n, 0), 0)
            if b == 0:
                narrow = (digit > 0) & (digit < 255)
                key = gl.where(narrow, (digit + _SCORE_ORIGIN) << 16, 0)
                prefix_mask = gl.where(narrow, (-1) << 16, 0)
                contenders = gl.where(narrow, size_here, 512)
                rank = gl.where(narrow, left, 512)
                if logical is not None and ROWS == 4:
                    # Both the four draft lanes and a shard of the verifier
                    # select four rows. Longer rows or dense cutoffs retain
                    # the full radix passes, including saturated high words.
                    if (contenders > 1) & (contenders <= 64) & (count <= parts * BLOCK):
                        _select_sparse_2048(
                            C,
                            histograms + (ROWS + t) * 256,
                            Aux + t * 128,
                            IDs + t * 512,
                            t,
                            part,
                            parts,
                            start,
                            first,
                            keys,
                            count,
                            key,
                            contenders,
                            rank,
                        )
                        emitted = gl.full((), True, gl.int1)
                        contenders = gl.full((), 0, gl.int32)
            else:
                key = key | (digit << amount)
                prefix_mask = (-1) << amount
                contenders = size_here
                rank = left
    if emitted == 0:
        cols = lanes(BLOCK)
        ties = rank
        # A unique prefix identifies the exact cutoff, including its tie order.
        first_keys = gl.where(first < count, keys & prefix_mask, -1)
        # Tile-local counts fit in two 16-bit fields.
        pairs = gl.sum(
            (first_keys > key).to(gl.int32) + ((first_keys == key).to(gl.int32) << 16),
            0,
        )
        first_greater = pairs & 65535
        first_equal = pairs >> 16
        greater = first_greater
        equal = first_equal
        for j in range(start + BLOCK, stop, BLOCK):
            v = (
                gl.load(scores + j + cols, j + cols < count, -1.0).to(
                    gl.int32, bitcast=True
                )
                & prefix_mask
            )
            greater += gl.sum((v > key).to(gl.int32), 0)
            equal += gl.sum((v == key).to(gl.int32), 0)
        totals = Aux + t * (64 if ROWS == 16 else 128)
        # At most 511 entries exceed the cutoff, so the low ten bits
        # cannot carry into the tie count. Once 512 ties have been seen,
        # later partitions cannot contribute another equal entry.
        gl.store(totals + part, greater | (gl.minimum(equal, 512) << 10))
        _row_sync(C, t, part, parts)
        # At most 9 parts per tree verify row or 36 per lane. A single
        # draft row can use the whole grid.
        z = lanes(64 if ROWS >= 4 else 256)
        offsets = gl.sum(gl.load(totals + z, z < part, 0), 0)
        g = offsets & 1023
        e = offsets >> 10
        dst = IDs + t * 512
        _emit_groups(dst, first, first_keys, key, ties, g, e)
        g += first_greater
        e += first_equal
        for j in range(start + BLOCK, stop, BLOCK):
            v = (
                gl.load(scores + j + cols, j + cols < count, -1.0).to(
                    gl.int32, bitcast=True
                )
                & prefix_mask
            )
            tot = _emit_groups(dst, j + cols, v, key, ties, g, e)
            g += tot & 65535
            e += tot >> 16
    _sync(C)


@gluon.jit
def _publish_groups(c, peers, rank, indices, OFFSET: gl.constexpr):
    # The 16-row exchange uses the first 163840 words of the bulk mailbox.
    # The next 8192 words are private to the selector. Publish each logical
    # group together with its epoch. Subsequent TP reductions ensure every
    # peer has consumed this table before the next QSA layer reuses it.
    pid = gl.program_id(0)
    if pid < 64:
        lane = lanes(128)
        col = pid * 32 + lane % 32
        dst = gl.load(peers + rank // 4 * 4 + lane // 32).to(gl.pointer_type(gl.int64))
        epoch = gl.load(c + 1)
        selected = gl.load(indices + 6144 + col)
        word = (epoch.to(gl.int64) << 32) | (selected.to(gl.int64) & 0xFFFFFFFF)
        gl.atomic_store(
            dst + OFFSET + rank % 4 * 2048 + col, word, sem="relaxed", scope="sys"
        )
        gl.barrier()


@gluon.jit
def _select_row_2560(
    C, Scores, Pitch, length, Aux, IDs, ROWS: gl.constexpr, logical, active=None
):
    # Each row selects 512 groups. The histogram covers only complete
    # groups of four. The remaining causal suffix is handled in paged().
    pid = gl.program_id(0)
    t = pid % ROWS
    part = pid // ROWS
    parts = (gl.num_programs(0) + ROWS - 1 - t) // ROWS if active is None else active
    if logical is not None:
        count = (gl.load(logical + t).to(gl.int32) + 1) // 4
    else:
        count = (length - ROWS + 1 + t) // 4
    scores = Scores + t * Pitch
    # At 64K context there are 16K complete groups. The verifier has
    # 8 or 9 CTAs per tree row, or 22 per six-row chain row. Keep one
    # tile per CTA through the radix passes and emission. Longer contexts
    # retain the same ordered overflow loop.
    BLOCK: gl.constexpr = (
        (2048 if ROWS == 16 else 512)
        if logical is not None
        else (1024 if ROWS == 6 else (512 if ROWS >= 4 else _DRAFT_TILE))
    )
    d = lanes(256)
    # Disjoint histograms let rows finish after different pass counts.
    # Reserve the first 1024 words for partition totals.
    histograms = Aux + 1024
    key = gl.full((), 0, gl.int32)
    rank = gl.full((), 512, gl.int32)
    # Assign consecutive tiles to each program to break ties by position.
    # Keep the first tile in registers for both the radix passes and output.
    tiles = gl.cdiv(count, BLOCK)
    size = tiles // parts
    rem = tiles % parts
    start = (part * size + gl.minimum(part, rem)) * BLOCK
    stop = start + (size + (part < rem).to(gl.int32)) * BLOCK
    SCORE_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [4 if ROWS >= 4 else 1], [32], [4], [0]
    )
    first = start + gl.arange(0, BLOCK, layout=SCORE_LAYOUT)
    keys = gl.load(scores + first, first < count, 0.0).to(gl.int32, bitcast=True)
    # The producer has already published the high-word histogram.
    # If fewer than 512 scores were counted, no bin matches and digit
    # stays zero, selecting the same fallback as a saturated cutoff.
    prefix_mask = gl.full((), 0, gl.int32)
    contenders = gl.full((), 512, gl.int32)
    narrow = gl.full((), False, gl.int1)
    compact: gl.constexpr = logical is not None or ROWS == 1 or ROWS == 4 or ROWS == 6
    for b in gl.static_range(5):
        if (contenders > 1) & (prefix_mask != -1):
            hist = histograms + (b * ROWS + t) * 256
            if b > 0:
                amount = gl.where(narrow, gl.maximum(16 - 8 * b, 0), 32 - 8 * b)
                keep = (first < count) & ((keys & prefix_mask) == key)
                # After the high-word cutoff, the surviving bin is
                # typically sparse. Scatter only its matches instead of
                # building a 256-bin histogram per CTA, preserving the
                # block histogram for dense cutoffs and large tie groups.
                if compact and contenders <= 256:
                    gl.atomic_add(
                        hist + ((keys >> amount) & 255), 1, mask=keep, sem="relaxed"
                    )
                    for j in range(start + BLOCK, stop, BLOCK):
                        i = j + lanes(BLOCK)
                        v = gl.load(scores + i, i < count, 0.0).to(
                            gl.int32, bitcast=True
                        )
                        valid = (i < count) & ((v & prefix_mask) == key)
                        gl.atomic_add(
                            hist + ((v >> amount) & 255), 1, mask=valid, sem="relaxed"
                        )
                else:
                    local = gl.histogram(
                        (keys >> amount) & 255, 256, mask=keep, layout=d.type.layout
                    )
                    for j in range(start + BLOCK, stop, BLOCK):
                        i = j + lanes(BLOCK)
                        v = gl.load(scores + i, i < count, 0.0).to(
                            gl.int32, bitcast=True
                        )
                        valid = (i < count) & ((v & prefix_mask) == key)
                        local += gl.histogram(
                            (v >> amount) & 255, 256, mask=valid, layout=d.type.layout
                        )
                    gl.atomic_add(hist + d, local, mask=local != 0, sem="relaxed")
                _row_sync(C, t, part, parts)
            bins = gl.arange(0, 256, layout=gl.BlockedLayout([8], [32], [4], [0]))
            n = gl.load(hist + 255 - bins)
            end = gl.cumsum(n, 0)
            match = (end - n < rank) & (end >= rank)
            if compact:
                # There is at most one matching bin. Reduce its digit, the
                # rank inside it (1..512) and its capped count together.
                info = (
                    (255 - bins) | ((rank - end + n) << 8) | (gl.minimum(n, 257) << 18)
                )
                packed = gl.sum(gl.where(match, info, 0), 0)
                digit = packed & 255
                left = (packed >> 8) & 1023
                size_here = packed >> 18
            else:
                digit = gl.sum(gl.where(match, 255 - bins, 0), 0)
                left = gl.sum(gl.where(match, rank - end + n, 0), 0)
                size_here = gl.sum(gl.where(match, n, 0), 0)
            if b == 0:
                narrow = (digit > 0) & (digit < 255)
                key = gl.where(narrow, (digit + _SCORE_ORIGIN) << 16, 0)
                prefix_mask = gl.where(narrow, (-1) << 16, 0)
                contenders = gl.where(narrow, size_here, 512)
                rank = gl.where(narrow, left, 512)
            else:
                key = key | (digit << amount)
                prefix_mask = (-1) << amount
                contenders = size_here
                rank = left
    d = lanes(BLOCK)
    ties = rank
    # A unique prefix identifies the exact cutoff, including its tie order.
    first_keys = gl.where(first < count, keys & prefix_mask, -1)
    # Tile-local counts fit in two 16-bit fields.
    pairs = gl.sum(
        (first_keys > key).to(gl.int32) + ((first_keys == key).to(gl.int32) << 16), 0
    )
    first_greater = pairs & 65535
    first_equal = pairs >> 16
    greater = first_greater
    equal = first_equal
    for j in range(start + BLOCK, stop, BLOCK):
        v = (
            gl.load(scores + j + d, j + d < count, -1.0).to(gl.int32, bitcast=True)
            & prefix_mask
        )
        greater += gl.sum((v > key).to(gl.int32), 0)
        equal += gl.sum((v == key).to(gl.int32), 0)
    totals = Aux + t * (64 if ROWS == 16 else 128)
    # At most 511 entries exceed the cutoff, so the low ten bits
    # cannot carry into the tie count. Once 512 ties have been seen,
    # later partitions cannot contribute another equal entry.
    gl.store(totals + part, greater | (gl.minimum(equal, 512) << 10))
    _row_sync(C, t, part, parts)
    # At most 9 parts per tree verify row or 36 per lane. A single
    # draft row can use the whole grid.
    z = lanes(64 if ROWS >= 4 else 256)
    offsets = gl.sum(gl.load(totals + z, z < part, 0), 0)
    g = offsets & 1023
    e = offsets >> 10
    dst = IDs + t * 512
    _emit_groups(dst, first, first_keys, key, ties, g, e)
    g += first_greater
    e += first_equal
    for j in range(start + BLOCK, stop, BLOCK):
        v = (
            gl.load(scores + j + d, j + d < count, -1.0).to(gl.int32, bitcast=True)
            & prefix_mask
        )
        tot = _emit_groups(dst, j + d, v, key, ties, g, e)
        g += tot & 65535
        e += tot >> 16


@gluon.jit
def select_2560(C, Scores, Pitch, length, Aux, IDs, ROWS: gl.constexpr, logical=None):
    # A six-row batch ending at 2052 starts at 2047 visible tokens: only
    # 511 complete groups. All CTAs for that row skip its radix barriers
    # together and join the same final grid barrier as the sparse rows.
    if ROWS == 6:
        count = length - ROWS + 1 + gl.program_id(0) % ROWS
        if count >= 2052:
            _select_row_2560(C, Scores, Pitch, length, Aux, IDs, ROWS, logical)
    elif ROWS == 1 and logical is None:
        # Only populated tiles participate in radix barriers. Use the same
        # count for partition offsets and arrivals, then rejoin the full grid.
        tiles = gl.cdiv((length // 4).to(gl.int32), _DRAFT_TILE)
        active = gl.minimum(tiles, gl.num_programs(0))
        if gl.program_id(0) < active:
            _select_row_2560(C, Scores, Pitch, length, Aux, IDs, ROWS, logical, active)
    else:
        _select_row_2560(C, Scores, Pitch, length, Aux, IDs, ROWS, logical)
    _sync(C)
