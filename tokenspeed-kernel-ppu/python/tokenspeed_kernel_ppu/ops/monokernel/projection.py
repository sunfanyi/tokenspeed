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

"""TP8 projection tiles, split-K reductions and output staging."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.moe import (
    _quantize_fp8_2048,
    _quantize_fp8_2560,
    _store_projection4_2048,
    fragment,
)
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _bf16_key,
    _tree_fp_offset,
    bf,
    lanes,
    mma,
    mma_rows,
    sigmoid,
    unpack_fragment,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import _sync, _sync_first


@gluon.jit
def preload_o_2048(w):
    # Four warps read the four interleaved K splits for one 16-column tile.
    pid = gl.program_id(0) % 128
    ww = w.to(gl.pointer_type(gl.int32))
    pre = ()
    for u in gl.static_range(4):
        pre += (fragment(ww, pid // 4 * 64 + pid % 4 + u * 16, 4),)
    return pre


@gluon.jit
def project_o_2048(x, pre, R: gl.constexpr = 4):
    # Reduce the four interleaved K splits before publishing. For a tree,
    # each lane owns four pairs spanning both row and column halves.
    gl.static_assert(R == 4 or R == 16)
    idx = lanes(128)
    warp = idx // 32
    lane = idx % 32
    xx = x.to(gl.pointer_type(gl.int32))
    row = lane // 4 % R
    acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
    for u in gl.static_range(4):
        if R == 16:
            a = fragment(xx, u * 4)
            acc = mma(a[0], a[2], pre[u], acc, True, a[1], a[3])
        else:
            ai = xx + (row * 16 + warp + u * 4) * 8 + lane % 4
            acc = mma_rows(ai, pre[u], acc, True, 16, False)
    if R == 16:
        x0 = gl.join(gl.join(acc[0], acc[4]), gl.join(acc[2], acc[6]))
        x1 = gl.join(gl.join(acc[1], acc[5]), gl.join(acc[3], acc[7]))
    else:
        x0 = gl.where(lane < 16, acc[0], acc[4])
        x1 = gl.where(lane < 16, acc[1], acc[5])
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    a0 = gl.convert_layout(gl.reshape(x0, (4, R * 8)), L)
    a1 = gl.convert_layout(gl.reshape(x1, (4, R * 8)), L)
    return gl.sum(a0, 0), gl.sum(a1, 0)


@gluon.jit
def _draft_pair_2048(x, step):
    # The four lanes per row load their two BF16 pairs together. All four
    # warps read the same 4 x 16 activation tile for different B fragments.
    L: gl.constexpr = gl.BlockedLayout([1, 2], [32, 1], [4, 1], [1, 0])
    lane = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
    word = gl.arange(0, 2, layout=gl.SliceLayout(0, L))
    pair = gl.load(x + step * 32 + lane[:, None] % 16 * 2 + word[None, :])
    a0, a2 = gl.split(pair)
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    return gl.convert_layout(a0, V), gl.convert_layout(a2, V)


@gluon.jit
def stage_block_qkv_2048(c, weight):
    # The previous HC-up has consumed its 32 KiB. Reuse that TSM before
    # publishing the handoff, while the four input quantizers are waiting.
    layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4, per_phase=1, max_phase=1, order=[1, 0]
    )
    tile = gl.allocate_shared_memory(gl.int32, [2048, 4], layout)
    pid = gl.program_id(0)
    if pid < 96:
        L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        i = gl.arange(0, 2048, layout=gl.SliceLayout(1, L))
        j = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
        # QKV is [24 output stripes, 64 K-steps, 4 warps, 32 lanes, 4 words].
        # This CTA owns k = pid // 24 + 4 * step in its 64-channel stripe.
        first = (pid % 24 * 64 + pid // 24) * 512
        off = first + (i // 128) * 2048 + i % 128 * 4
        src = weight.to(gl.pointer_type(gl.int32))
        gl.barrier()
        gl.ppu.ppu0015.async_copy.async_load(
            tile.slice(0, 2048), src + off[:, None] + j[None, :]
        )
        gl.ppu.ppu0015.async_copy.commit_group()
    # Publish the previous HC and retire its epoch before begin(c).
    _sync(c)
    return tile


@gluon.jit
def project_block_qkv_2048(x, partial, tile):
    # Preserve the original four K partitions, FP8 MMA order, and token mask.
    pid = gl.program_id(0)
    if pid < 96:
        col = pid % 24
        split = pid // 24
        idx = lanes(128)
        lane = idx % 32
        off = lane % 4
        row = lane // 4 % 4
        xx = x.to(gl.pointer_type(gl.int32)) + row * 512 + off
        L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        gl.ppu.ppu0015.async_copy.wait_group(0)
        gl.barrier()
        for step in gl.static_range(16):
            b = unpack_fragment(tile.slice(step * 128, 128).load(L))
            acc = mma_rows(xx + (split + 4 * step) * 8, b, acc, True, 64, False)
        first = col * 64 + idx // 32 * 16 + off * 2
        _store_projection4_2048(partial, (split * 4 + row) * 1536, first, lane, acc)


@gluon.jit
def project_tiles_2048(
    x,
    w,
    out,
    temp,
    R: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    FP8: gl.constexpr,
    LOCAL_ARGMAX: gl.constexpr = False,
    SHARD_ONLY: gl.constexpr = False,
    tile_id=None,
    draft_pairs: gl.constexpr = False,
):
    # At TP8 an output tile spans four warps and up to 16 tokens.
    pid = gl.program_id(0) if tile_id is None else tile_id
    grid = gl.num_programs(0)
    step: gl.constexpr = 32 if FP8 else 16
    count: gl.constexpr = K // step
    gl.static_assert(N % 64 == 0 and count % S == 0 and (R <= 4 or R == 16))
    unroll: gl.constexpr = (
        32
        if LOCAL_ARGMAX or SHARD_ONLY
        else (
            16
            if tile_id is not None or (R <= 4 and count // S == 16)
            else (8 if count // S >= 8 else count // S)
        )
    )
    gl.static_assert((count // S) % unroll == 0)
    idx = lanes(128)
    lane = idx % 32
    off = lane % 4
    t = lane // 4 % R
    xx = x.to(gl.pointer_type(gl.int32))
    ww = w.to(gl.pointer_type(gl.int32))
    if LOCAL_ARGMAX:
        gl.static_assert(R == 1 and S == 1 and N < 65536 and not FP8)
        # Break ties in vocabulary order after rounding to the logits dtype.
        candidate = gl.full((128,), -2147483648, gl.int32, layout=idx.type.layout)
    # Only the vocabulary head spans multiple waves. Spread its tail
    # over the four CTA slots per compute unit. Both grids divide by four.
    first_job = (
        (pid % 4) * (grid // 4) + pid // 4 if LOCAL_ARGMAX or SHARD_ONLY else pid
    )
    for rep in gl.static_range((S * (N // 64) + 127) // 128):
        job = first_job + rep * grid
        if job < S * (N // 64):
            col = job % (N // 64)
            sp = job // (N // 64)
            acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
            for start in range(0, count // S, unroll):
                for step_idx in gl.static_range(unroll):
                    j = sp + S * (start + step_idx)
                    b = fragment(ww, (col * count + j) * 4)
                    if draft_pairs:
                        gl.static_assert(R == 4 and not FP8)
                        a0, a2 = _draft_pair_2048(xx, j)
                        acc = mma(a0, a2, b, acc, False)
                    elif R == 16 and FP8:
                        a = fragment(xx, j, 0)
                        acc = mma(a[0], a[2], b, acc, True, a[1], a[3])
                    else:
                        ai = xx + (t * count + j) * 8 + off
                        acc = mma_rows(ai, b, acc, FP8, count, R == 16)

            if R == 4 and S > 1:
                first = col * 64 + idx // 32 * 16 + off * 2
                _store_projection4_2048(temp, (sp * R + t) * N, first, lane, acc)
            else:
                for v in gl.static_range(4):
                    n = col * 64 + idx // 32 * 16 + off * 2 + v % 2 + v // 2 * 8
                    val = acc[v % 2 + v // 2 * 4]
                    if S == 1:
                        if out is not None:
                            gl.store(out + t * N + n, val, lane // 4 < R)
                            if R == 16:
                                gl.store(
                                    out + (t + 8) * N + n, acc[v % 2 + v // 2 * 4 + 2]
                                )
                        if LOCAL_ARGMAX:
                            score = bf(val)
                            key = _bf16_key(score, n, N - 1)
                            candidate = gl.maximum(
                                candidate, gl.where(score == score, key, -2147483648)
                            )
                    else:
                        gl.store(temp + (sp * R + t) * N + n, val, lane // 4 < R)
                        if R == 16:
                            gl.store(
                                temp + (sp * R + t + 8) * N + n,
                                acc[v % 2 + v // 2 * 4 + 2],
                            )
    if LOCAL_ARGMAX:
        winner = gl.max(candidate, 0)
        gl.store(temp + pid, winner)


@gluon.jit
def reduce_tiles_2048(
    temp,
    out,
    xs,
    ws,
    R: gl.constexpr,
    N: gl.constexpr,
    S: gl.constexpr,
    inject=None,
    shift: gl.constexpr = 0,
):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    span: gl.constexpr = 64
    gl.static_assert(R * N % span == 0)
    d = gl.arange(0, span, layout=gl.SliceLayout(0, L))
    if shift:
        # Rotate reduction work to CTAs without a preceding tile.
        pid = gl.where(pid >= shift, pid - shift, pid + grid - shift)
    if S > 1:
        for b in range(pid, R * N // span, grid):
            j = b * span + d
            sp = gl.arange(0, S, layout=gl.SliceLayout(1, L))
            ptr = temp + sp[:, None] * R * N + j[None, :]
            if inject is not None:
                v = gl.sum(gl.load(ptr, j[None, :] % N < 260, 0.0), 0)
            else:
                v = gl.sum(gl.load(ptr), 0)
            if ws is not None:
                v *= gl.load(xs + b // (N // 64)) * gl.load(ws + j % N)
            if inject is not None:
                # The last tile of each row contains four injection weights.
                q = j % 320
                val = bf(v)
                low_idx = (j // 320) * 256 + q
                gl.store(out + low_idx, val * sigmoid(val), q < 256)
                gl.store(
                    inject + (j // 320) * 4 + q - 256,
                    2.0 * sigmoid(val),
                    (q >= 256) & (q < 260),
                )
            else:
                gl.store(out + j, v)


@gluon.jit
def quant_2048(
    c, src, x, scale, R: gl.constexpr, K: gl.constexpr, qkv: gl.constexpr = False
):
    # CTAs starting at 96 quantize one row each. Only the 96 QKV tiles need
    # their result. Other CTAs can start independent BF16 work.
    pid = gl.program_id(0) - (96 if qkv else 0)
    if (pid >= 0) & (pid < R):
        v = gl.load(
            src
            + pid * K
            + gl.arange(0, K, layout=gl.BlockedLayout([8], [32], [4], [0]))
        ).to(gl.float32)
        if R == 16:
            i = gl.arange(0, K, layout=v.type.layout)
            peak = gl.maximum(gl.max(gl.abs(v), 0), 1.0e-12)
            gl.store(scale + pid, gl.div_rn(peak, 448.0))
            q = (v * gl.div_rn(448.0, peak)).to(gl.float8e4nv)
            gl.store(x + _tree_fp_offset(pid, i), q.to(gl.uint8, bitcast=True))
        else:
            _quantize_fp8_2048(v, x + pid * K, scale + pid)
    if qkv:
        gl.static_assert((R == 4 or R == 16) and K == 2048)
        _sync_first(c, 96 + R)
    else:
        _sync(c)


@gluon.jit
def project_tiles_2560(
    x,
    w,
    out,
    temp,
    R: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    FP8: gl.constexpr,
    LOCAL_ARGMAX: gl.constexpr = False,
    tile_id=None,
):
    # At TP8 an output tile spans four warps and up to 16 tokens.
    pid = gl.program_id(0) if tile_id is None else tile_id
    grid = gl.num_programs(0)
    step: gl.constexpr = 32 if FP8 else 16
    count: gl.constexpr = K // step
    gl.static_assert(N % 64 == 0 and count % S == 0 and (R <= 4 or R == 6 or R == 16))
    span: gl.constexpr = count // S
    unroll: gl.constexpr = (
        16
        if span % 16 == 0
        else (8 if span % 8 == 0 else (4 if span % 4 == 0 else span))
    )
    gl.static_assert((count // S) % unroll == 0)
    idx = lanes(128)
    lane = idx % 32
    off = lane % 4
    t = gl.minimum(lane // 4, 5) if R == 6 else lane // 4 % R
    xx = x.to(gl.pointer_type(gl.int32))
    ww = w.to(gl.pointer_type(gl.int32))
    if LOCAL_ARGMAX:
        gl.static_assert(R == 1 and S == 1 and N < 65536 and not FP8)
        # Break ties in vocabulary order after rounding to the logits dtype.
        candidate = gl.full((128,), -2147483648, gl.int32, layout=idx.type.layout)
    # Only the vocabulary head spans multiple waves. Spread its tail
    # over the four CTA slots per compute unit. Both grids divide by four.
    first_job = (pid % 4) * (grid // 4) + pid // 4 if LOCAL_ARGMAX else pid
    for rep in gl.static_range((S * (N // 64) + 127) // 128):
        job = first_job + rep * grid
        if job < S * (N // 64):
            col = job % (N // 64)
            sp = job // (N // 64)
            acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
            for start in range(0, count // S, unroll):
                for step_idx in gl.static_range(unroll):
                    j = sp + S * (start + step_idx)
                    b = fragment(ww, (col * count + j) * 4)
                    if R == 16 and FP8:
                        a = fragment(xx, j, 0)
                        acc = mma(a[0], a[2], b, acc, True, a[1], a[3])
                    else:
                        ai = xx + (t * count + j) * 8 + off
                        acc = mma_rows(ai, b, acc, FP8, count, R == 16)

            for v in gl.static_range(4):
                n = col * 64 + idx // 32 * 16 + off * 2 + v % 2 + v // 2 * 8
                val = acc[v % 2 + v // 2 * 4]
                if S == 1:
                    if out is not None:
                        gl.store(out + t * N + n, val, lane // 4 < R)
                        if R == 16:
                            gl.store(out + (t + 8) * N + n, acc[v % 2 + v // 2 * 4 + 2])
                    if LOCAL_ARGMAX:
                        score = bf(val)
                        key = _bf16_key(score, n, N - 1)
                        candidate = gl.maximum(
                            candidate, gl.where(score == score, key, -2147483648)
                        )
                else:
                    gl.store(temp + (sp * R + t) * N + n, val, lane // 4 < R)
                    if R == 16:
                        gl.store(
                            temp + (sp * R + t + 8) * N + n, acc[v % 2 + v // 2 * 4 + 2]
                        )
    if LOCAL_ARGMAX:
        winner = gl.max(candidate, 0)
        gl.store(temp + pid, winner)


@gluon.jit
def _draft_publish_2560(
    c, peers, rank, tile, v, WIDTH: gl.constexpr, PHASE: gl.constexpr
):
    # A one-row producer owns consecutive columns. Pack only after the
    # original FP32 accumulation. Keep exchange()'s exact rank-major
    # layout and use a single system-scope store for payload and epoch.
    adjacent: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
    bits = gl.convert_layout(v.to(gl.bfloat16).to(gl.uint16, bitcast=True), adjacent)
    lo, hi = gl.split(gl.reshape(bits, (WIDTH // 2, 2)))
    payload = lo.to(gl.uint32) | (hi.to(gl.uint32) << 16)
    L: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [4, 1] if WIDTH == 64 else [2, 2], [1, 0]
    )
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    pair = gl.arange(0, WIDTH // 2, layout=gl.SliceLayout(0, L))
    data = gl.convert_layout(payload, pair.type.layout)
    epoch = gl.load(c + 1)
    word = (epoch.to(gl.int64) << 32) | (data.to(gl.int64) & 0xFFFFFFFF)
    dst = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64))
    offset = (PHASE * 8 + rank) * 5120 + tile * (WIDTH // 2)
    gl.atomic_store(
        dst[:, None] + offset + pair[None, :],
        word[None, :] + u[:, None].to(gl.int64) * 0,
        sem="relaxed",
        scope="sys",
    )


@gluon.jit
def reduce_tiles_2560(
    temp,
    out,
    xs,
    ws,
    R: gl.constexpr,
    N: gl.constexpr,
    S: gl.constexpr,
    inject=None,
    shift: gl.constexpr = 0,
    draft_send=None,
):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    span: gl.constexpr = 64
    gl.static_assert(R * N % span == 0)
    d = gl.arange(0, span, layout=gl.SliceLayout(0, L))
    if shift:
        # Rotate reduction work to CTAs without a preceding tile.
        pid = gl.where(pid >= shift, pid - shift, pid + grid - shift)
    if S > 1:
        for b in range(pid, R * N // span, grid):
            j = b * span + d
            sp = gl.arange(0, S, layout=gl.SliceLayout(1, L))
            ptr = temp + sp[:, None] * R * N + j[None, :]
            if inject is not None:
                v = gl.sum(gl.load(ptr, j[None, :] % N < 324, 0.0), 0)
            else:
                v = gl.sum(gl.load(ptr), 0)
            if ws is not None:
                v *= gl.load(xs + b // (N // 64)) * gl.load(ws + j % N)
            if inject is not None:
                # The last tile of each row contains four injection weights.
                q = j % 384
                val = bf(v)
                low_idx = (j // 384) * 320 + q
                gl.store(out + low_idx, val * sigmoid(val), q < 320)
                gl.store(
                    inject + (j // 384) * 4 + q - 320,
                    2.0 * sigmoid(val),
                    (q >= 320) & (q < 324),
                )
            elif draft_send is not None:
                gl.static_assert(R == 1 and N == 2560 and S == 4)
                ctrl, links, sender = draft_send
                _draft_publish_2560(ctrl, links, sender, b, v, 64, 0)
            else:
                gl.store(out + j, v)


@gluon.jit
def _pre_o_2560(w, tile):
    # A 16-column stripe owns four warps: one per interleaved K split.
    # Each warp consumes six 32-channel steps. The packed weight layout
    # stores four adjacent N stripes before advancing one K step.
    ww = w.to(gl.pointer_type(gl.int32))
    prefix = (tile // 4) * 96 + tile % 4
    weights = ()
    for j in gl.static_range(6):
        weights += (fragment(ww, prefix + 16 * j, 4),)
    return weights


@gluon.jit
def _store_o_2560(T, scale, tile, weights, R: gl.constexpr, peers, sender, epoch):
    # A 16-column stripe contributes exactly eight pairs per row. Paired
    # stripes feed one rank's reduction; each complete group of 16 stripes
    # feeds all eight reduction ranks at the same offset.
    idx = lanes(128)
    lane = idx % 32
    src = T.fp8.to(gl.pointer_type(gl.int32))
    source_row = gl.minimum(lane // 4, 5) if R == 6 else lane // 4 % 4
    ptr = src + (source_row * 24 + idx // 32) * 8 + lane % 4
    acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
    for j in gl.static_range(6):
        acc = mma_rows(ptr + 32 * j, weights[j], acc, True, 24, False)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])

    # Keep the same [4,64] K-split reduction and column scale order.
    # Group the two even columns and the two odd columns of each lane
    # to form adjacent BF16 pairs without a lane shuffle or staging.
    lo = gl.convert_layout(gl.reshape(gl.join(acc[0], acc[4]), (4, 64)), L)
    hi = gl.convert_layout(gl.reshape(gl.join(acc[1], acc[5]), (4, 64)), L)
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    row = d // 8
    pair = d % 8 // 2 + d % 2 * 4
    col = tile * 16 + pair * 2
    valid = row < R
    sx = gl.load(T.scale + row, valid, 0.0)
    low = gl.sum(lo, 0) * (sx * gl.load(scale + col))
    high = gl.sum(hi, 0) * (sx * gl.load(scale + col + 1))
    if peers is None:
        # Standalone attention returns its unrounded local projection.
        gl.store(T.local + row * 2560 + col, low, valid)
        gl.store(T.local + row * 2560 + col + 1, high, valid)
    else:
        receiver = gl.load(peers + tile // 2 % 8).to(gl.pointer_type(gl.int64))
        dst = receiver + 3 * 8 * 5120 + tile // 16 * 128 + sender * 16 + tile % 2 * 8
        a = low.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        b = high.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
        gl.atomic_store(
            dst + row * 1280 + pair,
            epoch | (b << 16) | a,
            mask=valid,
            sem="relaxed",
            scope="sys",
        )


@gluon.jit
def _chain_o_2560(c, T, W, pre, R: gl.constexpr, peers, rank):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    tile = (pid % 4) * (grid // 4) + pid // 4
    sender = rank % 4 * 2 + rank // 4
    epoch = gl.load(c + 1).to(gl.int64) << 32
    _store_o_2560(T, W[3], tile, pre, R, peers, sender, epoch)
    if tile + grid < 160:
        _store_o_2560(
            T,
            W[3],
            tile + grid,
            _pre_o_2560(W[2], tile + grid),
            R,
            peers,
            sender,
            epoch,
        )
    if peers is None:
        _sync(c)


@gluon.jit
def quant_2560(
    c, src, x, scale, R: gl.constexpr, K: gl.constexpr, qkv: gl.constexpr = False
):
    pid = gl.program_id(0)
    if pid < R:
        size: gl.constexpr = 4096 if K == 2560 else 1024
        i = gl.arange(0, size, layout=gl.BlockedLayout([8], [32], [4], [0]))
        v = gl.load(src + pid * K + i, i < K, 0.0).to(gl.float32)
        if R == 16:
            peak = gl.maximum(gl.max(gl.abs(v), 0), 1.0e-12)
            gl.store(scale + pid, gl.div_rn(peak, 448.0))
            q = (v * gl.div_rn(448.0, peak)).to(gl.float8e4nv)
            gl.store(x + _tree_fp_offset(pid, i), q.to(gl.uint8, bitcast=True), i < K)
        else:
            _quantize_fp8_2560(v, x + pid * K, scale + pid, K)
    _sync(c)
