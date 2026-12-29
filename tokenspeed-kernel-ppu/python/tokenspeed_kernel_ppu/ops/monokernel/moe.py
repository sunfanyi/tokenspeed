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

"""TP8 MoE routing, quantization and expert projections."""

import torch
from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.experts import PackedExperts, TP8Workspace2048
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _bf16_key,
    _key_score,
    _mx_product,
    mma,
    mma_rows,
    prefetch_weight,
    unpack_fragment,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import (
    SYNC_LIBS,
    _publish,
    _sync,
    _sync_first,
)


@gluon.jit
def stage_tile_2048(tile, weight, job, STEPS: gl.constexpr):
    # A K step has four warps of 32 lanes with four packed words per lane.
    height: gl.constexpr = STEPS * 128
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    i = gl.arange(0, height, layout=gl.SliceLayout(1, layout))
    j = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
    src = weight.to(gl.pointer_type(gl.int32)) + job * height * 4
    gl.ppu.ppu0015.async_copy.async_load(
        tile.slice(0, height), src + i[:, None] * 4 + j[None, :]
    )
    gl.ppu.ppu0015.async_copy.commit_group()


@gluon.jit
def fragment(w, base, WARP_STRIDE: gl.constexpr = 1, PAIRED: gl.constexpr = False):
    # The packed operand puts four adjacent 32-bit words in each lane.
    L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    i = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
    j = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
    warp = i // 32
    if PAIRED:
        # A packed 64-column tile spans 32 K steps of four fragments.
        # Warps 2 and 3 read the matching half of the next (up) tile.
        warp = warp % 2 + warp // 2 * (32 * 4)
    v = gl.load(
        w
        + base * 128
        + (i[:, None] % 32) * 4
        + j[None, :]
        + warp[:, None] * (128 * WARP_STRIDE)
    )
    return unpack_fragment(v)


@gluon.jit
def _packed_mx(
    x,
    xs,
    w,
    scale,
    column,
    start,
    K: gl.constexpr,
    STEPS: gl.constexpr,
    PAIRED: gl.constexpr = False,
):
    # Each warp handles one 16-column fragment. Keep separate accumulator
    # rounding for each pair of group-32 MX scales.
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=L)
    lane = idx % 32
    warp = idx // 32
    if PAIRED:
        gl.static_assert(K == 2048)
        # Scales are column-major. The up tile starts four warps past gate.
        warp = warp % 2 + warp // 2 * 4
    a = x.to(gl.pointer_type(gl.int32))
    b = w.to(gl.pointer_type(gl.int32))
    sa = xs.to(gl.pointer_type(gl.uint16))
    sb = scale.to(gl.pointer_type(gl.uint32))
    zero = (gl.full((128,), 0.0, gl.float32, layout=L),) * 8
    sums = (gl.full((128,), 0.0, gl.float32, layout=L),) * 4
    for z in gl.static_range(STEPS):
        k = start + z
        base = k * 8 + lane % 4
        a0 = gl.load(a + base)
        a2 = gl.load(a + base + 4)
        if PAIRED:
            data = fragment(b, column // 16 + k * 4, PAIRED=True)
        else:
            data = fragment(b, ((column // 64) * (K // 64) + k) * 4)
        s0 = gl.load(sa + k).to(gl.uint32) + idx * 0
        # One word holds the two group scales for both columns of an MMA lane.
        pos = sb + column // 2 * (K // 64) + warp * (K // 8) + k * 8 + lane // 4
        s1 = gl.load(pos)
        y = _mx_product(a0, a2, data, zero, s0, s1, idx)
        sums = (sums[0] + y[0], sums[1] + y[1], sums[2] + y[4], sums[3] + y[5])
    return sums


@gluon.jit
def _store_projection4_2048(dest, base, col, lane, acc, scale=None, ws=None):
    # Four input rows repeat in the second half-warp. As in project_o,
    # use those lanes for the upper eight columns of the 16-column tile.
    # Each lane owns exactly two adjacent FP32 channels, both aligned.
    n = col + lane // 16 * 8
    lo = gl.where(lane < 16, acc[0], acc[4])
    hi = gl.where(lane < 16, acc[1], acc[5])
    if ws is not None:
        # The shared down projection rounds once before adding the routes.
        lo = (lo * scale * gl.load(ws + n)).to(gl.bfloat16).to(gl.float32)
        hi = (hi * scale * gl.load(ws + n + 1)).to(gl.bfloat16).to(gl.float32)
    a = lo.to(gl.uint32, bitcast=True).to(gl.uint64)
    b = hi.to(gl.uint32, bitcast=True).to(gl.uint64)
    gl.store(dest.to(gl.pointer_type(gl.uint64)) + (base + n) // 2, a | (b << 32))


@gluon.jit
def _dense_tile_2048(
    x,
    w,
    dest,
    rows,
    column,
    split,
    stride: gl.constexpr,
    K: gl.constexpr,
    STEPS: gl.constexpr,
    FP8: gl.constexpr,
    midscale=None,
    ws=None,
    tile=None,
    FULL: gl.constexpr = False,
    PACKED: gl.constexpr = False,
):
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=L)
    lane = idx % 32
    if FULL:
        r = lane // 4
    elif tile is not None:
        r = lane // 4 % 4
    else:
        r = lane // 4 % rows
    a = x.to(gl.pointer_type(gl.int32))
    b = w.to(gl.pointer_type(gl.int32))
    count: gl.constexpr = K // (32 if FP8 else 16)
    zero = (gl.full((128,), 0.0, gl.float32, layout=L),) * 8
    acc = zero
    if tile is not None:
        layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        gl.ppu.ppu0015.async_copy.wait_group(0)
        gl.barrier()
    for z in gl.static_range(STEPS):
        j = split * STEPS + z
        if tile is None:
            frag = fragment(b, (column // 64 * count + j) * 4)
        else:
            frag = unpack_fragment(tile.slice(z * 128, 128).load(layout))
        p = a + (r * count + j) * 8 + lane % 4
        if PACKED:
            gl.static_assert(FULL and not FP8)
            # HC-up has arranged all four words for one lane contiguously.
            # All four warps share an A tile and read distinct weight tiles.
            src = fragment(a, j, 0)
            acc = mma(src[0], src[2], frag, acc, False, src[1], src[3])
        elif FP8 and K != 64:
            # Shared up rounds each independent MMA before summing. The down
            # projection and router accumulate directly in their MMA registers.
            v = mma_rows(p, frag, zero, True, count, FULL)
            summed = ()
            for element in gl.static_range(8):
                if FULL or element % 4 < 2:
                    summed += (acc[element] + v[element],)
                else:
                    summed += (zero[element],)
            acc = summed
        else:
            acc = mma_rows(p, frag, acc, FP8, count, FULL)
    if not FULL and tile is not None:
        # The four-row verifier duplicates MMA inputs in the second half-warp.
        base = (split * 4 + r) * stride
        first = column + idx // 32 * 16 + lane % 4 * 2
        scale = None if ws is None else gl.load(midscale + r)
        _store_projection4_2048(dest, base, first, lane, acc, scale, ws)
    else:
        for j in gl.static_range(4):
            n = column + idx // 32 * 16 + lane % 4 * 2 + j % 2 + j // 2 * 8
            for h in gl.static_range(2 if FULL else 1):
                rr = r + h * 8
                out = acc[j % 2 + j // 2 * 4 + 2 * h]
                if ws is not None:
                    out = (
                        (out * gl.load(midscale + rr, rr < rows, 0.0) * gl.load(ws + n))
                        .to(gl.bfloat16)
                        .to(gl.float32)
                    )
                slot = split * (16 if FULL else 4) + rr
                gl.store(dest + slot * stride + n, out, lane // 4 < rows)


@gluon.jit
def _quantize_fp8_2048(x, codes, scale):
    peak = gl.maximum(gl.max(gl.abs(x), 0), 1.0e-12)
    i = gl.arange(0, x.shape[0], layout=x.type.layout)
    gl.store(scale, gl.div_rn(peak, 448.0))
    q = (x * gl.div_rn(448.0, peak)).to(gl.float8e4nv)
    gl.store(codes + i, q.to(gl.uint8, bitcast=True))


@gluon.jit
def _shared_gate_2048(x, weight, dst, codes, scale):
    L: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
    i = gl.arange(0, 2048, layout=L)
    values = gl.load(x + i).to(gl.float32)
    if codes is not None:
        _quantize_fp8_2048(values, codes, scale)
    if dst is not None:
        v = gl.sum(values * gl.load(weight + i).to(gl.float32), 0)
        gl.store(dst, 1.0 / (1.0 + gl.exp(-v)))


@gluon.jit
def _finish_projection_2048(parts, WIDTH: gl.constexpr, R: gl.constexpr = 4):
    # Each verify block reduces the same row. Read four adjacent router
    # columns per lane while preserving the split-K summation order.
    L: gl.constexpr = gl.BlockedLayout(
        [1, 4 if WIDTH == 256 else 1], [1, 32], [1, 4], [1, 0]
    )
    split = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    i = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, L))
    values = gl.load(parts + split[:, None] * (R * 384) + i[None, :])
    return gl.sum(values, 0)


@gluon.jit
def _shared_activation_2048(parts, mid, xscale, wscale, midscale, R: gl.constexpr = 4):
    gate = _finish_projection_2048(parts, 64, R)
    up = _finish_projection_2048(parts + 64, 64, R)
    i = gl.arange(0, 64, layout=gate.type.layout)
    scale = gl.load(xscale)
    g = (gate * scale * gl.load(wscale + i)).to(gl.bfloat16).to(gl.float32)
    u = (up * scale * gl.load(wscale + 64 + i)).to(gl.bfloat16).to(gl.float32)
    act = (g / (1.0 + gl.exp(-g)) * u).to(gl.bfloat16)
    _quantize_fp8_2048(act.to(gl.float32), mid, midscale)


@gluon.jit
def _select_top8_2048(scores):
    # Replicate the 256 router scores across warps so the eight selections
    # can each use a warp-local maximum.
    L: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    )
    scores = gl.convert_layout(scores, L)
    index = gl.arange(0, 256, layout=L)
    keys = _bf16_key(scores, index, 255)
    j = gl.arange(0, 8, layout=L)
    chosen = gl.full((8,), -1, gl.int32, layout=L)
    for k in gl.static_range(8):
        chosen_key = gl.max(keys, 0)
        chosen = gl.where(j == k, chosen_key, chosen)
        keys = gl.where(keys == chosen_key, -2147483648, keys)
    scores8 = _key_score(chosen)
    weights = gl.exp(scores8 - gl.max(scores8, 0))
    chosen = 255 - (chosen & 255)
    return chosen, weights / gl.sum(weights, 0)


@gluon.jit
def _route_top8_2048(scores, ids, probs):
    chosen, weights = _select_top8_2048(scores)
    j = gl.arange(0, 8, layout=chosen.type.layout)
    gl.store(ids + j, chosen)
    gl.store(probs + j, weights)


@gluon.jit
def _e2m1_2048(x):
    a = gl.abs(x)
    code = (
        (a > 0.25).to(gl.int32)
        + (a >= 0.75).to(gl.int32)
        + (a > 1.25).to(gl.int32)
        + (a >= 1.75).to(gl.int32)
        + (a > 2.5).to(gl.int32)
        + (a >= 3.5).to(gl.int32)
        + (a > 5.0).to(gl.int32)
    )
    return code | ((x.to(gl.int32, bitcast=True) >> 28) & 8)


@gluon.jit
def _native_e2m1_pair_2048(lo, hi):
    # Match the PPU DeepGEMM input quantizer's native E2M1 conversion.
    # NaN compares false at every threshold in _e2m1, preserving only
    # the sign. Map it to signed zero explicitly before saturation.
    low_zero = (lo.to(gl.uint32, bitcast=True) & 0x80000000).to(
        gl.float32, bitcast=True
    )
    high_zero = (hi.to(gl.uint32, bitcast=True) & 0x80000000).to(
        gl.float32, bitcast=True
    )
    lo = gl.where(lo == lo, lo, low_zero)
    hi = gl.where(hi == hi, hi, high_zero)
    return gl.inline_asm_elementwise(
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $1, $2; mov.b32 $0, {v, v, v, v}; }",
        constraints="=r,f,f",
        args=(hi, lo),
        dtype=gl.uint8,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _quantize_pair_2048(lo, hi, codes, scales):
    # Pack adjacent channels in each group of 32, lower channel first.
    L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    group = gl.arange(0, lo.shape[0], layout=gl.SliceLayout(1, L))
    pair = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    peak = gl.max(gl.maximum(gl.abs(lo), gl.abs(hi)), 1)
    norm = gl.maximum(peak, 1.0e-10) * (1.0 / 6.0)
    exponent = (norm.to(gl.int32, bitcast=True) + 0x007FFFFF) >> 23
    scale = (exponent << 23).to(gl.float32, bitcast=True)[:, None]
    packed = _native_e2m1_pair_2048(lo / scale, hi / scale)
    gl.store(codes + group[:, None] * 16 + pair[None, :], packed)
    gl.store(scales + group, exponent)


@gluon.jit
def _activate_2048(parts, idx, SPLITS: gl.constexpr):
    gate = gl.full_like(idx, 0.0, dtype=gl.float32)
    up = gl.full_like(idx, 0.0, dtype=gl.float32)
    for s in gl.static_range(SPLITS):
        gate += gl.load(parts + s * 128 + idx)
        up += gl.load(parts + s * 128 + 64 + idx)
    # DeepGEMM reads BF16 projections and keeps SiLU times up in FP32
    # until MXFP4 quantization.
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    silu = gate / (1.0 + gl.exp(-gate))
    return silu * up


@gluon.jit
def _verify_gate_up_2048(
    packed,
    scales,
    gate_up,
    gate_up_scales,
    proj,
    ids,
    probs,
    codes,
    out_scales,
    down,
    down_scales,
):
    pid = gl.program_id(0)
    route = pid % 32
    group = pid // 32
    row = route // 8
    # Resolve the expert locally to avoid a grid-wide publication.
    scores = (
        _finish_projection_2048(proj + row * 384, 256).to(gl.bfloat16).to(gl.float32)
    )
    chosen, weights = _select_top8_2048(scores)
    j = gl.arange(0, 8, layout=chosen.type.layout)
    if (pid < 32) & (route % 8 == 0):
        gl.store(ids + row * 8 + j, chosen)
        gl.store(probs + row * 8 + j, weights)
    expert = gl.max(gl.where(j == route % 8, chosen, -1), 0)
    partials = ()
    for split in gl.static_range(2):
        partials += (
            _packed_mx(
                packed + row * 1024,
                scales + row * 64,
                gate_up + expert * 128 * 1024,
                gate_up_scales + expert * 128 * 64,
                group * 32,
                split * 16,
                2048,
                16,
                PAIRED=True,
            ),
        )

    # The two gate/up groups cover complementary halves of the selected
    # expert's down matrix and its per-32-channel scales. Hint both while
    # the routed activations are still in registers.
    prefetch_weight(down + expert * 65536, group, 2, 65536)
    line = gl.arange(0, 16, layout=gl.BlockedLayout([1], [32], [4], [0]))
    gl.inline_asm_elementwise(
        "ppu.prefetch.global.L2 [$1 + 0];",
        constraints="=r,l",
        args=((down_scales + expert * 4096 + group * 2048 + line * 128).to(gl.int64),),
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    # Preserve split-K rounding and exchange adjacent BF16 channels as one word.
    words = ()
    for j in gl.static_range(2):
        lo = (partials[0][2 * j] + partials[1][2 * j]).to(gl.bfloat16)
        hi = (partials[0][2 * j + 1] + partials[1][2 * j + 1]).to(gl.bfloat16)
        words += (
            lo.to(gl.uint16, bitcast=True).to(gl.uint32)
            | (hi.to(gl.uint16, bitcast=True).to(gl.uint32) << 16),
        )
    values = gl.reshape(gl.join(words[0], words[1]), (256,))
    # Lanes 0..3 hold the two sets of four pairs in each warp.
    pair = gl.arange(0, 16, layout=gl.BlockedLayout([1], [32], [4], [0]))
    src = pair // 8 * 64 + pair % 4 * 2 + pair // 4 % 2
    gate = gl.gather(values, src, axis=0)
    up = gl.gather(values, src + 128, axis=0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    gate = gl.convert_layout(gl.reshape(gate, (1, 16)), L)
    up = gl.convert_layout(gl.reshape(up, (1, 16)), L)
    g0 = (gate << 16).to(gl.float32, bitcast=True)
    g1 = (gate & 0xFFFF0000).to(gl.float32, bitcast=True)
    u0 = (up << 16).to(gl.float32, bitcast=True)
    u1 = (up & 0xFFFF0000).to(gl.float32, bitcast=True)
    index = route * 2 + group
    _quantize_pair_2048(
        g0 / (1.0 + gl.exp(-g0)) * u0,
        g1 / (1.0 + gl.exp(-g1)) * u1,
        codes + index * 16,
        out_scales + index,
    )


@gluon.jit
def _prefetch_hc_2048(next_hc, worker):
    prefetch_weight(next_hc[0], worker, 68, 8192 * 144 * 2)
    if next_hc[1] is not None:
        prefetch_weight(next_hc[1], worker, 68, 8192 * 128 * 2)


@gluon.jit(do_not_specialize=["rows"])
def _qwen4_moe_tp8(
    x,
    router,
    shared_gate,
    shared_up,
    shared_up_scale,
    shared_down,
    shared_down_scale,
    gate_up,
    gate_up_scales,
    down,
    down_scales,
    out,
    ids,
    probs,
    packed,
    scales,
    parts,
    proj,
    x8,
    xscale,
    mid,
    midscale,
    gate,
    counter,
    rows,
    SPLITS: gl.constexpr,
    next_hc=None,
    projection_tile=None,
    active: gl.constexpr = None,
):
    VERIFY: gl.constexpr = projection_tile is not None
    pid = gl.program_id(0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    group = gl.arange(0, 2, layout=gl.SliceLayout(1, L))
    pair = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    idx = group[:, None] * 32 + pair[None, :] * 2
    gp = pid - 64
    if (gp >= 0) & (gp < rows):
        # Only the FP8 input is needed for shared up. During verification
        # the shared gate can wait until the projection has been published.
        _shared_gate_2048(
            x + gp * 2048,
            shared_gate,
            None if VERIFY else gate + gp,
            x8 + gp * 2048,
            xscale + gp,
        )
    # Route in BF16 while the shared expert quantizes the same input to FP8.
    # Eight MXFP4 groups fill all four warps. The last 32 CTAs cover four rows.
    block = pid - 100
    if (block >= 0) & (block < rows * 8):
        channels = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        ptr = x + block * 256 + channels[:, None] * 32 + pair[None, :] * 2
        _quantize_pair_2048(
            gl.load(ptr).to(gl.float32),
            gl.load(ptr + 1).to(gl.float32),
            packed + block * 128,
            scales + block * 8,
        )
    if pid < 16 * 4:
        col = pid % 4 * 64
        split = pid // 4
        _dense_tile_2048(
            x, router, proj, rows, col, split, 384, 2048, 8, False, tile=projection_tile
        )
    if VERIFY:
        # Shared up consumes x8 as soon as the four shared gates publish it.
        # Each of its 32 CTAs stages a separate 8 KiB FP8 weight tile.
        task = pid - 68
        if (task >= 0) & (task < 32):
            gl.barrier()
            stage_tile_2048(projection_tile, shared_up, task % 2 * 16 + task // 2, 4)
        if (pid >= 64) & (pid < 100):
            _publish(counter + 8, 32, 36, FIRST=68)
    else:
        # MXFP4 packing is independent of the router and shared gate.
        _sync_first(counter, 68)
        if pid < rows:
            scores = (
                _finish_projection_2048(proj + pid * 384, 256)
                .to(gl.bfloat16)
                .to(gl.float32)
            )
            _route_top8_2048(scores, ids + pid * 8, probs + pid * 8)
        task = pid - rows
    if (task >= 0) & (task < 16 * 2):
        col = task % 2 * 64
        split = task // 2
        _dense_tile_2048(
            x8,
            shared_up,
            proj + 256,
            rows,
            col,
            split,
            384,
            2048,
            4,
            True,
            tile=projection_tile,
        )
    if VERIFY:
        # The input packers will compute shared down. Their 4 KiB tiles
        # can be fetched while the four activation blocks reduce shared up.
        if (pid >= 100) & (pid < 132):
            gl.barrier()
            stage_tile_2048(projection_tile, shared_down, pid - 100, 2)
        # These publications are independent. Shared up feeds the four
        # activation CTAs. The router and input packers feed routed gate/up.
        if (pid >= 64) & (pid < 100):
            _publish(counter + 24, 4, 36, FIRST=64)
        if (pid >= 68) & (pid < 72):
            row = pid - 68
            _shared_gate_2048(x + row * 2048, shared_gate, gate + row, None, None)
        if (pid < 64) | ((pid >= 100) & (pid < 132)):
            _publish(counter + 32, 64, 96)
    else:
        _sync(counter)

    ap = pid - (64 if VERIFY else 128)
    if (ap >= 0) & (ap < rows):
        _shared_activation_2048(
            proj + ap * 384 + 256,
            mid + ap * 64,
            xscale + ap,
            shared_up_scale,
            midscale + ap,
        )
    DOWN_BYTES: gl.constexpr = 2048 * 32
    if VERIFY:
        # Shared up is finished. These blocks can prefetch HC while the
        # activation blocks publish to the 32 shared-down blocks.
        if next_hc is not None:
            if (pid >= 68) & (pid < 100):
                _prefetch_hc_2048(next_hc, pid - 64)
        if ((pid >= 64) & (pid < 68)) | ((pid >= 100) & (pid < 132)):
            _publish(counter + 48, 32, 36, FIRST=100)
    else:
        # TP8 partitions 512 channels evenly. Each tile is one gate or up shard.
        if pid < rows * 8 * SPLITS * 2:
            job = pid
            route = job // (2 * SPLITS)
            row = route // 8
            expert = gl.load(ids + route)
            column = (job % 2) * 64
            start = job // 2 % SPLITS * (32 // SPLITS)
            v = _packed_mx(
                packed + row * 1024,
                scales + row * 64,
                gate_up + expert * 128 * 1024,
                gate_up_scales + expert * 128 * 64,
                column,
                start,
                2048,
                32 // SPLITS,
            )
            i = gl.arange(0, 128, layout=v[0].type.layout)
            for j in gl.static_range(4):
                n = i // 32 * 16 + i % 4 * 2 + j % 2 + j // 2 * 8
                gl.store(parts + job * 64 + n, v[j], i % 32 < 4)
        # Four CTAs per route prefetch the packed down matrix while the
        # grid finishes gate/up. Each row holds 64 FP4 channels.
        if pid < rows * 32:
            expert = gl.load(ids + pid // 4)
            prefetch_weight(down + expert * DOWN_BYTES, pid % 4, 4, DOWN_BYTES)
        # Only shared down and the route activations read this stage.
        _publish(counter + 16, 32 + rows * 8)

    # Compute each shared output tile once across all rows.
    tile = pid - 100 if VERIFY else pid
    if (tile >= 0) & (tile < 32):
        col = tile * 64
        _dense_tile_2048(
            mid,
            shared_down,
            out,
            rows,
            col,
            0,
            2048,
            64,
            2,
            True,
            midscale,
            shared_down_scale,
            tile=projection_tile,
        )
    if VERIFY:
        gl.static_assert(SPLITS == 2)
        # Shared up may still be reading x8. The fused route has no split-K
        # partials, so store its 1024 packed bytes and 64 scales there.
        routed_codes = parts.to(gl.pointer_type(gl.uint8))
        routed_scales = routed_codes + 32 * 32
        if pid < 64:
            _verify_gate_up_2048(
                packed,
                scales,
                gate_up,
                gate_up_scales,
                proj,
                ids,
                probs,
                routed_codes,
                routed_scales,
                down,
                down_scales,
            )
    else:
        routed_codes = packed
        routed_scales = scales
        # Input codes and scales are dead after gate/up. Reuse them for SiLU(gate)*up.
        route = pid - 32
        if (route >= 0) & (route < rows * 8):
            ptr = parts + route * SPLITS * 128
            _quantize_pair_2048(
                _activate_2048(ptr, idx, SPLITS),
                _activate_2048(ptr, idx + 1, SPLITS),
                packed + route * 32,
                scales + route * 2,
            )
    if next_hc is not None:
        # Blocks 68..99 already issued their hints during verification.
        if ((pid >= 64) & (pid < 68)) | ((pid >= 100) & (pid < 132)):
            _prefetch_hc_2048(next_hc, pid - 64)
    _sync(counter, active)

    if pid < rows * 32:
        _routed_down_2048(
            pid,
            ids,
            probs,
            routed_codes,
            routed_scales,
            down,
            down_scales,
            gate,
            out,
            VERIFY,
        )


@gluon.jit
def _routed_down_2048(
    job,
    ids,
    probs,
    routed_codes,
    routed_scales,
    down,
    down_scales,
    gate,
    out,
    VERIFY: gl.constexpr,
):
    # Round each route and the slot-order sum to BF16 before adding the
    # gated shared expert, matching moe_finalize_gate_add.
    DOWN_BYTES: gl.constexpr = 2048 * 32
    row = job // 32
    column = job % 32 * 64
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    i = gl.arange(0, 128, layout=V)
    acc = (gl.full((128,), 0.0, gl.float32, layout=V),) * 4
    # Unroll the independent down loads and accumulate in routing order.
    for j_expert in gl.static_range(8):
        route = row * 8 + j_expert
        expert = gl.load(ids + route)
        value = _packed_mx(
            routed_codes + route * 32,
            routed_scales + route * 2,
            down + expert * DOWN_BYTES,
            down_scales + expert * 2048 * 2,
            column,
            0,
            64,
            1,
        )
        weight = gl.load(probs + route)
        updated = ()
        for j in gl.static_range(4):
            updated += (acc[j] + value[j].to(gl.bfloat16).to(gl.float32) * weight,)
        acc = updated
    if VERIFY:
        # Each warp produces eight pairs. The four pairs from the second
        # half of each MMA tile live in acc[2:4]. Pack the two rounded
        # FP32 results together for the following peer exchange.
        pair_offset = i // 32 * 8 + i % 8
        output_pairs = out.to(gl.pointer_type(gl.uint64))
        shared_pair = gl.load(output_pairs + job * 32 + pair_offset, i % 32 < 8, 0)
        gate_value = gl.load(gate + row)
        routed_lo = gl.where(i % 8 < 4, acc[0], acc[2]).to(gl.bfloat16).to(gl.float32)
        routed_hi = gl.where(i % 8 < 4, acc[1], acc[3]).to(gl.bfloat16).to(gl.float32)
        pair_x = (
            routed_lo
            + gate_value * shared_pair.to(gl.uint32).to(gl.float32, bitcast=True)
        ).to(gl.bfloat16)
        pair_y = (
            routed_hi
            + gate_value
            * (shared_pair >> 32).to(gl.uint32).to(gl.float32, bitcast=True)
        ).to(gl.bfloat16)
        packed_pair = pair_x.to(gl.float32).to(gl.uint32, bitcast=True).to(
            gl.uint64
        ) | (pair_y.to(gl.float32).to(gl.uint32, bitcast=True).to(gl.uint64) << 32)
        gl.store(output_pairs + job * 32 + pair_offset, packed_pair, i % 32 < 8)
    else:
        for j in gl.static_range(4):
            n = i // 32 * 16 + i % 4 * 2 + j % 2 + j // 2 * 8
            shared = gl.load(out + job * 64 + n)
            routed = acc[j].to(gl.bfloat16).to(gl.float32)
            result = (routed + gl.load(gate + row) * shared).to(gl.bfloat16)
            gl.store(out + job * 64 + n, result, i % 32 < 4)


@gluon.jit
def _tree_gate_up_2048(s, w, route, expert, codes, scales):
    # Adjacent warps issue a full 64-column gate tile and its corresponding
    # up tile. Each lane can form its own SiLU product before reducing scales.
    row = route // 8
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    index = gl.arange(0, 128, layout=L)
    results = ()
    for column in gl.static_range(2):
        parts = ()
        for split in gl.static_range(2):
            parts += (
                _packed_mx(
                    s.packed + row * 1024,
                    s.scales + row * 64,
                    w.gate_up + expert * 131072,
                    w.gate_up_scales + expert * 8192,
                    column * 64,
                    split * 16,
                    2048,
                    16,
                ),
            )
        for half in gl.static_range(2):
            first = parts[0][half] + parts[1][half]
            second = parts[0][half + 2] + parts[1][half + 2]
            results += (
                gl.where(index % 8 < 4, first, second).to(gl.bfloat16).to(gl.float32),
            )
        prefetch_weight(w.down + expert * 65536, column, 2, 65536)
    lo = results[0] / (1.0 + gl.exp(-results[0])) * results[2]
    hi = results[1] / (1.0 + gl.exp(-results[1])) * results[3]
    # Two warps produce one group. The first eight lanes of each warp
    # hold its 16 values. Maxima are invariant to the fourfold replication.
    G: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [2, 2], [1, 0])
    group = gl.arange(0, 2, layout=gl.SliceLayout(1, G))
    slot = gl.arange(0, 64, layout=gl.SliceLayout(0, G))
    g0 = gl.convert_layout(gl.reshape(lo, (2, 64)), G)
    g1 = gl.convert_layout(gl.reshape(hi, (2, 64)), G)
    peak = gl.max(gl.maximum(gl.abs(g0), gl.abs(g1)), 1)
    norm = gl.maximum(peak, 1.0e-10) * (1.0 / 6.0)
    exponent = (norm.to(gl.int32, bitcast=True) + 0x007FFFFF) >> 23
    scale = (exponent << 23).to(gl.float32, bitcast=True)[:, None]
    value = _e2m1_2048(g0 / scale) | (_e2m1_2048(g1 / scale) << 4)
    address = (
        route * 32 + group[:, None] * 16 + (slot[None, :] // 32 * 8 + slot[None, :] % 8)
    )
    gl.store(codes + address, value, slot[None, :] % 32 < 8)
    gl.store(scales + route * 2 + group, exponent)


@gluon.jit
def _tree_routed_down_2048(pid, s, w, codes, scales, out):
    # One CTA owns 256 columns of the TP publication. Explicitly retain
    # all eight MXFP4 rows in registers for its four 64-column tiles.
    row = pid // 8
    offset = pid % 8 * 256
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=L)
    lane = idx % 32
    warp = idx // 32
    a = codes.to(gl.pointer_type(gl.int32))
    b = w.down.to(gl.pointer_type(gl.int32))
    sa = scales.to(gl.pointer_type(gl.uint16))
    sb = w.down_scales.to(gl.pointer_type(gl.uint32))
    experts = ()
    weights = ()
    inputs = ()
    for route in gl.static_range(8):
        rid = row * 8 + route
        experts += (gl.load(s.ids + rid),)
        weights += (gl.load(s.probs + rid),)
        ap = a + rid * 8 + lane % 4
        inputs += (
            (gl.load(ap), gl.load(ap + 4), gl.load(sa + rid).to(gl.uint32) + idx * 0),
        )
    gate = gl.load(s.gate + row)
    zero = (gl.full((128,), 0.0, gl.float32, layout=L),) * 8
    # Each input row is replicated across the eight low MMA rows. Use
    # each warp for a contiguous 64-column tile. Its four stripes of
    # eight lanes select successive 16-column fragments of that tile.
    columns = idx * 2
    base = out + pid * 256 + columns
    selected = (zero[0],) * 2
    for tile in range(4):
        column = offset + tile * 16
        acc = (zero[0],) * 2
        for route in gl.static_range(8):
            expert = experts[route]
            a0, a2, s0 = inputs[route]
            data = fragment(b, expert * 128 + column // 16, WARP_STRIDE=4)
            s1 = gl.load(sb + expert * 1024 + column // 2 + warp * 32 + lane // 4)
            y = _mx_product(a0, a2, data, zero, s0, s1, idx)
            # Round each route before the slot-order sum, as in _routed_down.
            updated = ()
            for v in gl.static_range(2):
                part = (
                    (zero[v] + gl.where(lane % 8 < 4, y[v], y[v + 4]))
                    .to(gl.bfloat16)
                    .to(gl.float32)
                )
                updated += (acc[v] + part * weights[route],)
            acc = updated
        selected = (
            gl.where(lane // 8 == tile, acc[0], selected[0]),
            gl.where(lane // 8 == tile, acc[1], selected[1]),
        )
    pairs = ()
    for v in gl.static_range(2):
        shared = gl.load(base + v)
        value = selected[v].to(gl.bfloat16).to(gl.float32)
        result = (value + gate * shared).to(gl.bfloat16)
        pairs += (result,)
    return pairs


@gluon.jit
def _local_route_2048(s, pid):
    # A CTA derives its own expert from the published router partials.
    # One owner per row saves the choices for the ordered down reduction.
    row = pid // 8
    scores = _finish_projection_2048(s.proj + row * 384, 256, 16)
    L: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    )
    index = gl.arange(0, 256, layout=L)
    keys = _bf16_key(
        gl.convert_layout(scores.to(gl.bfloat16).to(gl.float32), L), index, 255
    )
    j = gl.arange(0, 8, layout=L)
    slot = pid % 8
    chosen = gl.full((8,), -1, gl.int32, layout=L)
    pick = slot * 0
    # Only the eighth route needs all eight maxima. That CTA also saves
    # the full softmax in the same slot order as the four-row path.
    for k in range(0, slot + 1):
        pick = gl.max(keys, 0)
        chosen = gl.where(j == k, pick, chosen)
        keys = gl.where(keys == pick, -2147483648, keys)
    if slot == 7:
        scores8 = _key_score(chosen)
        weights = gl.exp(scores8 - gl.max(scores8, 0))
        gl.store(s.ids + row * 8 + j, 255 - (chosen & 255))
        gl.store(s.probs + row * 8 + j, weights / gl.sum(weights, 0))
    return 255 - (pick & 255)


@gluon.jit
def tree_moe_tp8_2048(
    x,
    w,
    s,
    out,
    c,
    next_hc,
    tile,
    active: gl.constexpr = None,
    REGISTER_PAIR: gl.constexpr = False,
    packed_router=None,
):
    # Every warp computes all 16 rows of its BF16 or FP8 weight fragment.
    # Only routed experts depend on a row-specific choice of weights.
    pid = gl.program_id(0)
    if pid < 64:
        _dense_tile_2048(
            x if packed_router is None else packed_router,
            w.router,
            s.proj,
            16,
            pid % 4 * 64,
            pid // 4,
            384,
            2048,
            8,
            False,
            tile=tile,
            FULL=True,
            PACKED=packed_router is not None,
        )
    if (pid >= 64) & (pid < 80):
        r = pid - 64
        _shared_gate_2048(
            x + r * 2048, w.shared_gate, s.gate + r, s.x8 + r * 2048, s.xscale + r
        )
    if (pid >= 80) & (pid < 112):
        task = pid - 80
        gl.barrier()
        stage_tile_2048(tile, w.shared_up, task % 2 * 16 + task // 2, 4)
    if (pid >= 112) & (pid < 128):
        # One CTA packs all 64 MXFP4 scale groups of one input row.
        r = pid - 112
        L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
        group = gl.arange(0, 64, layout=gl.SliceLayout(1, L))
        pair = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
        ptr = x + r * 2048 + group[:, None] * 32 + pair[None, :] * 2
        _quantize_pair_2048(
            gl.load(ptr).to(gl.float32),
            gl.load(ptr + 1).to(gl.float32),
            s.packed + r * 1024,
            s.scales + r * 64,
        )
    # Every route needs its input codes and all 16 router splits.
    _sync(c, active)
    if (pid >= 16) & (pid < 48):
        gl.barrier()
        stage_tile_2048(tile, w.shared_down, pid - 16, 2)
    if (pid >= 80) & (pid < 112):
        task = pid - 80
        _dense_tile_2048(
            s.x8,
            w.shared_up,
            s.proj + 256,
            16,
            task % 2 * 64,
            task // 2,
            384,
            2048,
            4,
            True,
            tile=tile,
            FULL=True,
        )
    if (pid >= 64) & (pid < 112):
        _publish(c + 8, 16, 48, FIRST=64)

    # Independent CTAs can start routed gate/up as soon as routing is
    # published, overlapping shared activation and down.
    if (pid >= 64) & (pid < 80):
        r = pid - 64
        _shared_activation_2048(
            s.proj + r * 384 + 256,
            s.mid + r * 64,
            s.xscale + r,
            w.shared_up_scale,
            s.midscale + r,
            16,
        )
        _publish(c + 48, 32, 48, FIRST=16)
    codes = s.parts.to(gl.pointer_type(gl.uint8))
    scales = codes + 128 * 32
    if pid < 128:
        expert = _local_route_2048(s, pid)
        if (pid >= 16) & (pid < 48):
            _publish(c + 48, 32, 48, FIRST=16)
            _dense_tile_2048(
                s.mid,
                w.shared_down,
                out,
                16,
                (pid - 16) * 64,
                0,
                2048,
                64,
                2,
                True,
                s.midscale,
                w.shared_down_scale,
                tile=tile,
                FULL=True,
            )
        _tree_gate_up_2048(s, w, pid, expert, codes, scales)
    if next_hc is not None:
        if pid < 68:
            _prefetch_hc_2048(next_hc, pid)
    _sync(c, active)
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    pairs = (gl.full((128,), 0.0, gl.bfloat16, layout=V),) * 2
    if pid < 128:
        pairs = _tree_routed_down_2048(pid, s, w, codes, scales, out)
        if not REGISTER_PAIR:
            n = pid * 256 + gl.arange(0, 128, layout=V) * 2
            gl.store(out + n, pairs[0])
            gl.store(out + n + 1, pairs[1])
    if REGISTER_PAIR:
        return pairs


def qwen4_moe_tp8(
    x: torch.Tensor,
    weights: PackedExperts,
    workspace: TP8Workspace2048,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compute this rank's routed and shared MoE contributions in one launch.

    Pass the result of TP8Experts2048.pack() as weights.
    Input is one to four BF16 rows [rows, 2048]. Return the caller's FP32
    output buffer of the same shape, containing BF16-rounded values.
    Sum this buffer across the eight TP ranks before residual injection.
    """
    if not isinstance(weights, PackedExperts):
        raise TypeError("Pack the TP8 experts with weights.pack() before launching")
    if x.ndim != 2 or x.shape[1] != 2048 or not 1 <= x.shape[0] <= 4:
        raise ValueError("Expected one to four Qwen4-35B-A3B decode rows of width 2048")
    rows = x.shape[0]
    if x.dtype != torch.bfloat16 or out.shape != x.shape or out.dtype != torch.float32:
        raise ValueError("Expected BF16 input and FP32 output of matching shapes")
    if not x.is_contiguous() or not out.is_contiguous():
        raise ValueError("Activations and output must be contiguous")
    if not x.is_cuda or any(
        t.device != x.device for t in (*weights, workspace.counter, out)
    ):
        raise ValueError("All tensors must be on one PPU")
    _qwen4_moe_tp8[(workspace.blocks,)](
        x,
        *weights,
        out,
        workspace.ids,
        workspace.probs,
        workspace.packed,
        workspace.scales,
        workspace.parts,
        workspace.proj,
        workspace.x8,
        workspace.xscale,
        workspace.mid,
        workspace.midscale,
        workspace.gate,
        workspace.counter,
        rows,
        8 if rows == 1 else 2,
        num_warps=4,
        launch_cooperative_grid=True,
        extern_libs=SYNC_LIBS,
    )
    return out


@gluon.jit
def _packed_up_pair_2560(x, xs, w, scale, group, split):
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=V)
    warp = idx // 32
    lane = idx % 32
    a = x.to(gl.pointer_type(gl.int32))
    sa = xs.to(gl.pointer_type(gl.uint32))
    b = w.to(gl.pointer_type(gl.int32))
    sb = scale.to(gl.pointer_type(gl.uint32))
    L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    i = gl.arange(0, 128, layout=gl.SliceLayout(1, L))
    j = gl.arange(0, 4, layout=gl.SliceLayout(0, L))
    start = a + (i[:, None] % 4) * 4 + j[None, :]
    base = sb + group * 1280 + warp * 320 + lane // 4
    zero = (gl.full((128,), 0.0, gl.float32, layout=V),) * 8
    acc = (zero[0],) * 4
    for p in gl.static_range(10):
        at = split * 10 + p
        av = unpack_fragment(gl.load(start + at * 16))
        sx = gl.load(sa + at)
        factor = ((sx & 65535) + idx * 0, (sx >> 16) + idx * 0)
        for k in gl.static_range(2):
            step = at * 2 + k
            data = fragment(b, (group * 40 + step) * 4)
            sv = gl.load(base + step * 8)
            y = _mx_product(av[k * 2], av[k * 2 + 1], data, zero, factor[k], sv, idx)
            acc = (acc[0] + y[0], acc[1] + y[1], acc[2] + y[4], acc[3] + y[5])
    return acc


@gluon.jit
def _dense_tile_2560(
    x,
    w,
    dest,
    rows: gl.constexpr,
    column,
    split,
    stride: gl.constexpr,
    K: gl.constexpr,
    STEPS: gl.constexpr,
    FP8: gl.constexpr,
    midscale=None,
    ws=None,
    tile=None,
    FULL: gl.constexpr = False,
):
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=L)
    lane = idx % 32
    r = lane // 4 if FULL else lane // 4 % rows
    a = x.to(gl.pointer_type(gl.int32))
    b = w.to(gl.pointer_type(gl.int32))
    count: gl.constexpr = K // (32 if FP8 else 16)
    zero = (gl.full((128,), 0.0, gl.float32, layout=L),) * 8
    acc = zero
    if tile is not None:
        layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
        gl.ppu.ppu0015.async_copy.wait_group(0)
        gl.barrier()
    for z in gl.static_range(STEPS):
        j = split * STEPS + z
        if tile is None:
            frag = fragment(b, (column // 64 * count + j) * 4)
        else:
            frag = unpack_fragment(tile.slice(z * 128, 128).load(layout))
        p = a + (r * count + j) * 8 + lane % 4
        if FP8 and ws is None:
            # Shared up rounds each independent MMA before summing. The down
            # projection and router accumulate directly in their MMA registers.
            v = mma_rows(p, frag, zero, True, count, FULL)
            summed = ()
            for element in gl.static_range(8):
                if FULL or element % 4 < 2:
                    summed += (acc[element] + v[element],)
                else:
                    summed += (zero[element],)
            acc = summed
        else:
            acc = mma_rows(p, frag, acc, FP8, count, FULL)
    for j in gl.static_range(4):
        n = column + idx // 32 * 16 + lane % 4 * 2 + j % 2 + j // 2 * 8
        for h in gl.static_range(2 if FULL else 1):
            rr = r + h * 8
            out = acc[j % 2 + j // 2 * 4 + 2 * h]
            if ws is not None:
                out = (
                    (out * gl.load(midscale + rr, rr < rows, 0.0) * gl.load(ws + n))
                    .to(gl.bfloat16)
                    .to(gl.float32)
                )
            slot = split * rows + rr
            gl.store(dest + slot * stride + n, out, lane // 4 < rows)


@gluon.jit
def _quantize_fp8_2560(x, codes, scale, WIDTH: gl.constexpr = None):
    peak = gl.maximum(gl.max(gl.abs(x), 0), 1.0e-12)
    i = gl.arange(0, x.shape[0], layout=x.type.layout)
    gl.store(scale, gl.div_rn(peak, 448.0))
    q = (x * gl.div_rn(448.0, peak)).to(gl.float8e4nv)
    if WIDTH is None:
        gl.store(codes + i, q.to(gl.uint8, bitcast=True))
    else:
        gl.store(codes + i, q.to(gl.uint8, bitcast=True), i < WIDTH)


@gluon.jit
def _shared_gate_2560(x, weight, dst, codes, scale):
    i = gl.arange(0, 4096, layout=gl.BlockedLayout([8], [32], [4], [0]))
    values = gl.load(x + i, i < 2560, 0.0).to(gl.float32)
    _quantize_fp8_2560(values, codes, scale, 2560)
    v = gl.sum(values * gl.load(weight + i, i < 2560, 0.0).to(gl.float32), 0)
    gl.store(dst, 1.0 / (1.0 + gl.exp(-v)))


@gluon.jit
def _finish_projection_2560(parts, WIDTH: gl.constexpr, R: gl.constexpr):
    # The 512 router and 192 padded shared columns both use ten K splits.
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 4], [1, 0])
    split = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    i = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, L))
    offset = split[:, None] * (R * 704) + i[None, :]
    valid = (split[:, None] < 10) & (i[None, :] < (512 if WIDTH == 512 else 80))
    return gl.sum(gl.load(parts + offset, valid, 0.0), 0)


@gluon.jit
def _shared_activation_2560(parts, mid, xscale, wscale, midscale, R: gl.constexpr):
    gate = _finish_projection_2560(parts, 128, R)
    up = _finish_projection_2560(parts + 80, 128, R)
    i = gl.arange(0, 128, layout=gate.type.layout)
    scale = gl.load(xscale)
    sg = gl.load(wscale + i, i < 80, 0.0)
    su = gl.load(wscale + 80 + i, i < 80, 0.0)
    g = (gate * scale * sg).to(gl.bfloat16).to(gl.float32)
    u = (up * scale * su).to(gl.bfloat16).to(gl.float32)
    act = (g / (1.0 + gl.exp(-g)) * u).to(gl.bfloat16)
    _quantize_fp8_2560(act.to(gl.float32), mid, midscale, 96)


@gluon.jit
def _route_top10_2560(scores, ids, probs):
    # One warp selects from all 512 scores. The key includes the expert ID
    # for deterministic ties, including +0 and -0.
    L: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    )
    scores = gl.convert_layout(scores, L)
    index = gl.arange(0, 512, layout=L)
    keys = _bf16_key(scores, index, 511)
    j = gl.arange(0, 16, layout=L)
    chosen = gl.full((16,), 0, gl.int32, layout=L)
    for k in gl.static_range(10):
        chosen_key = gl.max(keys, 0)
        chosen = gl.where(j == k, chosen_key, chosen)
        keys = gl.where(keys == chosen_key, -2147483648, keys)
    selected = gl.where(j < 10, _key_score(chosen), -float("inf"))
    weights = gl.exp(selected - gl.max(selected, 0))
    gl.store(ids + j, 511 - (chosen & 511), j < 10)
    gl.store(probs + j, weights / gl.sum(weights, 0), j < 10)


@gluon.jit
def _quantize_pair_2560(lo, hi, codes, scales, CHAIN: gl.constexpr = False):
    # Pack adjacent channels in each group of 32, lower channel first.
    L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    group = gl.arange(0, lo.shape[0], layout=gl.SliceLayout(1, L))
    pair = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    peak = gl.max(gl.maximum(gl.abs(lo), gl.abs(hi)), 1)
    norm = gl.maximum(peak, 1.0e-10) * (1.0 / 6.0)
    exponent = (norm.to(gl.int32, bitcast=True) + 0x007FFFFF) >> 23
    scale = (exponent << 23).to(gl.float32, bitcast=True)[:, None]
    packed = gl.inline_asm_elementwise(
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $1, $2; mov.b32 $0, {v, v, v, v}; }",
        constraints="=r,f,f",
        args=(hi / scale, lo / scale),
        dtype=gl.uint8,
        is_pure=True,
        pack=1,
    )
    if CHAIN:
        # 4 consecutive MX groups, transposed at 4-byte granularity. A
        # single 16-byte load supplies the activation for two MX MMAs.
        g = group[:, None]
        p = pair[None, :]
        addr = g // 4 * 64 + p // 4 * 16 + g % 4 * 4 + p % 4
        gl.store(codes + addr, packed)
    else:
        gl.store(codes + group[:, None] * 16 + pair[None, :], packed)
    gl.store(scales + group, exponent)


@gluon.jit
def _verify_gate_up_2560(
    s, w, codes, out_scales, expert, route, group, CHAIN: gl.constexpr = False
):
    # Pair each gate group with its own up group in one packed 64-column tile.
    row = route // 10
    partials = ()
    for split in gl.static_range(2):
        if CHAIN:
            partials += (
                _packed_up_pair_2560(
                    s.packed + row * 1280,
                    s.scales + row * 80,
                    w.gate_up + expert * 192 * 1280,
                    w.gate_up_scales + expert * 192 * 80,
                    group,
                    split,
                ),
            )
        else:
            partials += (
                _packed_mx(
                    s.packed + row * 1280,
                    s.scales + row * 80,
                    w.gate_up + expert * 192 * 1280,
                    w.gate_up_scales + expert * 192 * 80,
                    group * 64,
                    split * 20,
                    2560,
                    20,
                ),
            )
    # Each warp gets columns [gate0..7, up0..7] for its eight channels.
    # Adjacent gate/up pairs are already in the same lane. Only the scale
    # reduction needs to cross warp boundaries.
    g0 = (partials[0][0] + partials[1][0]).to(gl.bfloat16).to(gl.float32)
    g1 = (partials[0][1] + partials[1][1]).to(gl.bfloat16).to(gl.float32)
    u0 = (partials[0][2] + partials[1][2]).to(gl.bfloat16).to(gl.float32)
    u1 = (partials[0][3] + partials[1][3]).to(gl.bfloat16).to(gl.float32)
    lo = g0 / (1.0 + gl.exp(-g0)) * u0
    hi = g1 / (1.0 + gl.exp(-g1)) * u1
    peak = gl.max(gl.maximum(gl.abs(lo), gl.abs(hi)), 0)
    norm = gl.maximum(peak, 1.0e-10) * (1.0 / 6.0)
    exponent = (norm.to(gl.int32, bitcast=True) + 0x007FFFFF) >> 23
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    packed = gl.inline_asm_elementwise(
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $1, $2; mov.b32 $0, {v, v, v, v}; }",
        constraints="=r,f,f",
        args=(hi / scale, lo / scale),
        dtype=gl.uint8,
        is_pure=True,
        pack=1,
    )
    # All eight low MMA rows are replicas. Publish one row per warp.
    i = gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [4], [0]))
    index = route * 4 + group
    gl.store(codes + index * 16 + i // 32 * 4 + i % 4, packed, i % 32 < 4)
    gl.store(out_scales + index, exponent)


@gluon.jit
def _routed_down_2560(job, s, w, codes, scales, out, CHAIN: gl.constexpr = False):
    row = job // 40
    column = job % 40 * 64
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    i = gl.arange(0, 128, layout=V)
    acc = (gl.full((128,), 0.0, gl.float32, layout=V),) * 4
    # Chain verification can keep five independent expert IDs and
    # probabilities live while fetching weights. Accumulate in route order.
    U: gl.constexpr = 5 if CHAIN else 2
    for start in range(0, 10, U):
        if CHAIN:
            ids = ()
            weights = ()
            for n in gl.static_range(U):
                ids += (gl.load(s.ids + row * 10 + start + n),)
                weights += (gl.load(s.probs + row * 10 + start + n),)
        for j_expert in gl.static_range(U):
            route = row * 10 + start + j_expert
            expert = ids[j_expert] if CHAIN else gl.load(s.ids + route)
            value = _packed_mx(
                codes + route * 64,
                scales + route * 4,
                w.down + expert * 2560 * 64,
                w.down_scales + expert * 2560 * 4,
                column,
                0,
                128,
                2,
            )
            weight = weights[j_expert] if CHAIN else gl.load(s.probs + route)
            updated = ()
            for j in gl.static_range(4):
                updated += (acc[j] + value[j].to(gl.bfloat16).to(gl.float32) * weight,)
            acc = updated
    gate = gl.load(s.gate + row)
    for j in gl.static_range(4):
        n = i // 32 * 16 + i % 4 * 2 + j % 2 + j // 2 * 8
        ptr = out + job * 64 + n
        shared = gl.load(ptr, i % 32 < 4, 0.0)
        routed = acc[j].to(gl.bfloat16).to(gl.float32)
        gl.store(ptr, (routed + gate * shared).to(gl.bfloat16), i % 32 < 4)


@gluon.jit
def _prefetch_down_2560(weight, expert, group, has_third):
    # A packed 64-column stripe contains two interleaved 2 KiB K-steps.
    # Ranks with two 32-channel groups use only the first step.
    base = weight + expert * 163840
    if has_third:
        prefetch_weight(base, group, 3, 163840)
    else:
        i = gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [4], [0]))
        for j in gl.static_range(2):
            tile = group + 3 * j
            if tile < 5:
                off = tile * 32768 + i // 16 * 4096 + i % 16 * 128
                gl.inline_asm_elementwise(
                    "ppu.prefetch.global.L2 [$1 + 0];",
                    constraints="=r,l",
                    args=((base + off).to(gl.int64),),
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )


@gluon.jit
def _chain_down128_2560(
    job, s, w, codes, scales, out, peers, rank, tag, block_hc: gl.constexpr = False
):
    # Assign 128 adjacent columns to a CTA. Both output fragments reuse
    # the same packed 128-channel input and expert ID. 6*20 = 120 CTAs.
    row = job // 20
    tile = job % 20 * 2
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    idx = gl.arange(0, 128, layout=V)
    warp = idx // 32
    lane = idx % 32
    x = codes.to(gl.pointer_type(gl.int32))
    xs = scales.to(gl.pointer_type(gl.uint32))
    b = w.down.to(gl.pointer_type(gl.int32))
    sb = w.down_scales.to(gl.pointer_type(gl.uint32))
    zero = (gl.full((128,), 0.0, gl.float32, layout=V),) * 8
    acc = zero
    U: gl.constexpr = 2
    for start in range(0, 10, U):
        ids = ()
        probs = ()
        for n in gl.static_range(U):
            r = row * 10 + start + n
            ids += (gl.load(s.ids + r),)
            probs += (gl.load(s.probs + r),)
        for t in gl.static_range(U):
            route = row * 10 + start + t
            a = x + route * 16 + lane % 4
            a0 = (gl.load(a), gl.load(a + 8))
            a2 = (gl.load(a + 4), gl.load(a + 12))
            sx = gl.load(xs + route)
            sa = ((sx & 65535) + idx * 0, (sx >> 16) + idx * 0)
            expert_tile = ids[t] * 40 + tile
            updated = ()
            for pair in gl.static_range(2):
                # Keep the two m16n16k64 products separate through their
                # FP32 sum. Round once to BF16 before weighting each route.
                value = (zero[0],) * 4
                for step in gl.static_range(2):
                    pos = expert_tile + pair
                    if block_hc and step == 1:
                        # from_checkpoint pads the second K64 with zero codes
                        # and unit E8M0 scales for every even rank+expert.
                        # Reuse one such tile, preserving both MMA operations.
                        use_tail = ((rank + ids[t]) & 1) != 0
                        pos = gl.where(use_tail, pos, (rank % 2) * 40)
                    frag = fragment(b, pos * 8 + step * 4)
                    scale = gl.load(sb + pos * 64 + warp * 16 + step * 8 + lane // 4)
                    y = _mx_product(
                        a0[step], a2[step], frag, zero, sa[step], scale, idx
                    )
                    value = (
                        value[0] + y[0],
                        value[1] + y[1],
                        value[2] + y[4],
                        value[3] + y[5],
                    )
                for j in gl.static_range(4):
                    v = value[j].to(gl.bfloat16).to(gl.float32)
                    updated += (acc[pair * 4 + j] + v * probs[t],)
            acc = updated
    gate = gl.load(s.gate + row)
    # Forward adjacent BF16 pairs directly to their TP reduction owner.
    # One 128-column tile fills half of a 128-pair stripe.
    sender = rank % 4 * 2 + rank // 4
    first = 3 * 8 * 5120 + 2 * 20480 + job // 2 * 128 + sender * 16
    epoch = tag.to(gl.int64) << 32
    for pair in gl.static_range(2):
        if peers is not None:
            owner = gl.load(peers + job % 2 * 4 + pair * 2 + warp // 2).to(
                gl.pointer_type(gl.int64)
            )
        for half in gl.static_range(2):
            n = warp * 16 + lane % 4 * 2 + half * 8
            ptr = out + job * 128 + pair * 64 + n
            shared0 = gl.load(ptr, lane < 4, 0.0)
            shared1 = gl.load(ptr + 1, lane < 4, 0.0)
            lo = (
                acc[pair * 4 + half * 2].to(gl.bfloat16).to(gl.float32) + gate * shared0
            )
            hi = (
                acc[pair * 4 + half * 2 + 1].to(gl.bfloat16).to(gl.float32)
                + gate * shared1
            )
            if peers is None:
                # The standalone MoE consumes the same rounded BF16 pair locally.
                gl.store(ptr, lo.to(gl.bfloat16), lane < 4)
                gl.store(ptr + 1, hi.to(gl.bfloat16), lane < 4)
            else:
                a = lo.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
                b = hi.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int64)
                gl.atomic_store(
                    owner + first + n // 2 % 16,
                    epoch | (b << 16) | a,
                    mask=lane < 4,
                    sem="relaxed",
                    scope="sys",
                )


@gluon.jit
def tree_moe_tp8_2560(
    x,
    w,
    s,
    out,
    c,
    rank,
    active: gl.constexpr = None,
    R: gl.constexpr = 16,
    peers=None,
    block_hc: gl.constexpr = False,
):
    # At 132/144 resident CTAs, overlap router, shared gate and MXFP4 pack.
    gl.static_assert(R == 4 or R == 6 or R == 16)
    pid = gl.program_id(0)
    grid = gl.num_programs(0) if active is None else active
    if pid < 80:
        _dense_tile_2560(
            x,
            w.router,
            s.proj,
            R,
            pid % 8 * 64,
            pid // 8,
            704,
            2560,
            16,
            False,
            FULL=R == 16,
        )
    if (pid >= 80) & (pid < 80 + R):
        r = pid - 80
        _shared_gate_2560(
            x + r * 2560, w.shared_gate, s.gate + r, s.x8 + r * 2560, s.xscale + r
        )
    if R != 6:
        _sync_first(c, 80 + R)
    else:
        # Only the route selection reads the router. The quantized
        # shared projection runs on disjoint CTAs while routing.
        if pid < 80:
            _publish(c + 32, R, 80)
        if (pid >= 80) & (pid < 116):
            _publish(c + 40, 30, 36, FIRST=86)
    if pid < R:
        scores = _finish_projection_2560(s.proj + pid * 704, 512, R)
        _route_top10_2560(
            scores.to(gl.bfloat16).to(gl.float32), s.ids + pid * 10, s.probs + pid * 10
        )
    task = pid - (86 if R == 6 else 16)
    if (task >= 0) & (task < 30):
        _dense_tile_2560(
            s.x8,
            w.shared_up,
            s.proj + 512,
            R,
            task % 3 * 64,
            task // 3,
            704,
            2560,
            8,
            True,
            FULL=R == 16,
        )
    if (pid >= 46) & (pid < 46 + R * 5):
        # Each CTA quantizes sixteen independent groups of 32 channels.
        L: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
        g = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
        pair = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
        chunk = pid - 46
        ptr = x + chunk * 512 + g[:, None] * 32 + pair[None, :] * 2
        _quantize_pair_2560(
            gl.load(ptr).to(gl.float32),
            gl.load(ptr + 1).to(gl.float32),
            s.packed + chunk * 256,
            s.scales + chunk * 16,
            R == 4 or R == 6,
        )
    _sync(c, active)
    if pid < R:
        _shared_activation_2560(
            s.proj + pid * 704 + 512,
            s.mid + pid * 96,
            s.xscale + pid,
            w.shared_up_scale,
            s.midscale + pid,
            R,
        )
    if (pid < R) | ((pid >= 16) & (pid < 56)):
        _publish(c + 48, 40, R + 40, FIRST=16)
    if (pid >= 16) & (pid < 56):
        _dense_tile_2560(
            s.mid,
            w.shared_down,
            out,
            R,
            (pid - 16) * 64,
            0,
            2560,
            96,
            3,
            True,
            s.midscale,
            w.shared_down_scale,
            FULL=R == 16,
        )

    codes = s.parts.to(gl.pointer_type(gl.uint8))
    scales = codes + R * 10 * 64
    first = pid
    if R == 6:
        # Give the 36–48 second-wave jobs to CTAs that do not already
        # compute the shared projection or publish its activation.
        first = gl.where(pid < 56, pid + grid - 56, pid - 56)
    if block_hc and first + grid < 180:
        # Overlap the conditional third gate/up group with the first route.
        extra = gl.load(s.ids + first // 2 + first % 2 * 30)
        if ((extra + rank) & 1) != 0:
            prefetch_weight(w.gate_up + extra * 245760 + 163840, 0, 1, 81920)
    for job in range(first, R * 10 * 3, grid):
        if R == 6:
            # All routes own two complete groups. Put the optional third
            # groups last so that every long-lived CTA starts with useful work.
            if block_hc:
                # Rotate the optional jobs by grid % 60. A CTA scheduled
                # twice consumes exactly the third group it prefetched.
                extra_idx = (job + 60 - grid) % 60
                route = gl.where(
                    job < 120, job // 2, extra_idx // 2 + extra_idx % 2 * 30
                )
            else:
                route = gl.where(job < 120, job // 2, job - 120)
            group = gl.where(job < 120, job % 2, 2)
        else:
            route = job // 3
            group = job % 3
        expert = gl.load(s.ids + route)
        # The odd slots own three groups. Pad to two m16n16k64 steps with
        # exact zeros and unit E8M0 scale, including after a graph replay.
        has_third = ((expert + rank) & 1) != 0
        # Distribute L2 reads across the three gate/up tasks per route,
        # including padded groups. Six rows touch at most 9.375 MiB.
        if not block_hc and (R == 4 or R == 6):
            prefetch_weight(w.down + expert * 163840, group, 3, 163840)
        if (group < 2) | has_third:
            _verify_gate_up_2560(
                s, w, codes, scales, expert, route, group, R == 4 or R == 6
            )
        if block_hc:
            gl.static_assert(R == 6)
            _prefetch_down_2560(w.down, expert, group, has_third)
        if group == 2:
            lane = gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [4], [0]))
            gl.store(codes + route * 64 + 32 + lane, 0, (lane >= 16) | (~has_third))
            gl.store(scales + route * 4 + 3, 127)
            if has_third == 0:
                gl.store(scales + route * 4 + 2, 127)
    _sync(c, active)
    if R == 4 or R == 6:
        for job in range(pid, R * 20, grid):
            _chain_down128_2560(
                job,
                s,
                w,
                codes,
                scales,
                out,
                peers,
                rank,
                gl.load(c + 1),
                block_hc=block_hc,
            )
    else:
        for job in range(pid, R * 40, grid):
            _routed_down_2560(job, s, w, codes, scales, out)
