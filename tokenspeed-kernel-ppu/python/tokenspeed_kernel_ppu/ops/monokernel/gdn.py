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

"""GDN convolution, recurrence and TP8 launch schedules."""

from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.epilogue import finish_2048, finish_2560
from tokenspeed_kernel_ppu.ops.monokernel.hc import mixer_2048, mixer_2560
from tokenspeed_kernel_ppu.ops.monokernel.layout import QWEN4
from tokenspeed_kernel_ppu.ops.monokernel.moe import fragment
from tokenspeed_kernel_ppu.ops.monokernel.peer import begin, receive
from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
    _gdn_head_channels,
    _gdn_head_sum_squares,
    _tree_fp_offset,
    _tree_positions,
    bf,
    lanes,
    mma,
    prefetch_weight,
    sigmoid,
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
    reduce_tiles_2560,
    stage_block_qkv_2048,
)
from tokenspeed_kernel_ppu.ops.monokernel.sync import _publish, _sync, grid_sync

_PLE_BASE = gl.constexpr(QWEN4.ple)


@gluon.jit
def _collect_2048(x, peers, rank, offset, tag, pid, buffer, C):
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    column = gl.arange(0, 32, layout=gl.SliceLayout(0, L))
    src = x.to(gl.pointer_type(gl.uint32))
    targets = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64)) + offset
    local = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
    # One contributor owns each embedding element. Eight blocks each
    # publish 512 pairs. All ten blocks need the combined row for GEMM.
    if pid < 8:
        for j in gl.static_range(16):
            i = pid * 512 + j * 32 + column
            raw = (tag.to(gl.int64) << 32) | gl.load(src + i).to(gl.int64)
            gl.atomic_store(
                targets[:, None] + rank * 4096 + i[None, :],
                raw[None, :] + u[:, None].to(gl.int64) * 0,
                sem="relaxed",
                scope="sys",
            )
        gl.barrier()
        for j in gl.static_range(16):
            i = pid * 512 + j * 32 + column
            raw = receive(local + u[:, None] * 4096 + i[None, :], tag).to(gl.int32)
            gl.store(
                buffer + 2 * i, gl.sum((raw << 16).to(gl.float32, bitcast=True), 0)
            )
            gl.store(
                buffer + 2 * i + 1,
                gl.sum((raw & -65536).to(gl.float32, bitcast=True), 0),
            )
    _sync(C + 61, 10, 132)


@gluon.jit
def _ple_tp8_2048(peers, rank, c, ple, pid, U: gl.constexpr):
    epochs, inputs, w, output, buffer = ple
    tag = gl.load(epochs + pid) + 1
    offset = _PLE_BASE + (tag & 1) * (32768 + 20480)
    _collect_2048(inputs, peers, rank, offset, tag, pid, buffer, c)
    xx = buffer.to(gl.pointer_type(gl.int32))
    offset += 32768
    ww = w.to(gl.pointer_type(gl.int32))
    idx = lanes(128)
    lane = idx % 32
    row = lane // 4 % 4
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
    column = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    targets = gl.load(peers + (rank + u) % 8).to(gl.pointer_type(gl.int64)) + offset
    local = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
    # Each TP rank owns 1,280 contiguous output channels. Two 64-column
    # tiles per block keep the original BF16 dot-product order across K.
    for rep in gl.static_range(2):
        job = pid + rep * 10
        acc = (gl.full((128,), 0.0, gl.float32, layout=idx.type.layout),) * 8
        for start in range(0, 128, U):
            for j in gl.static_range(U):
                k = start + j
                a = xx + row * 1024 + k * 8 + lane % 4
                b = fragment(ww, (job * 128 + k) * 4)
                acc = mma(gl.load(a), gl.load(a + 4), b, acc, False)
        lo = (
            gl.where(lane < 16, acc[0], acc[4])
            .to(gl.bfloat16)
            .to(gl.uint16, bitcast=True)
            .to(gl.int64)
        )
        hi = (
            gl.where(lane < 16, acc[1], acc[5])
            .to(gl.bfloat16)
            .to(gl.uint16, bitcast=True)
            .to(gl.int64)
        )
        word = (tag.to(gl.int64) << 32) | (hi << 16) | lo
        data = gl.convert_layout(word, gl.SliceLayout(0, L))
        gl.atomic_store(
            targets[:, None] + rank * 2560 + job * 128 + column[None, :],
            data[None, :] + u[:, None].to(gl.int64) * 0,
            sem="relaxed",
            scope="sys",
        )
    # Publish both tiles before polling peers. Reassemble the four rows
    # in column order for the ordinary PLE gate and convolution.
    gl.barrier()
    dst = output.to(gl.pointer_type(gl.int32))
    for j in gl.static_range(2):
        job = pid + j * 10
        raw = receive(local + u[:, None] * 2560 + job * 128 + column[None, :], tag)
        loc = (
            column // 4 % 4 * 5120
            + job * 32
            + column // 32 * 8
            + column % 4
            + column % 32 // 16 * 4
        )
        gl.store(dst + u[:, None] * 640 + loc[None, :], raw.to(gl.int32))
    gl.barrier()
    gl.store(epochs + pid, tag)


@gluon.jit
def _reduce_qkv(T, W, i, t, R: gl.constexpr, HEADS: gl.constexpr):
    # Reduce the four K splits in the same order for every window.
    step: gl.constexpr = R * (512 + HEADS * 256)
    ptr = T.partial + t * (512 + HEADS * 256) + i
    lo = gl.load(ptr) + gl.load(ptr + step)
    hi = gl.load(ptr + 2 * step) + gl.load(ptr + 3 * step)
    return ((lo + hi) * (gl.load(T.scale + t) * gl.load(W[1] + i))).to(gl.bfloat16)


@gluon.jit
def _convolve(W, G, T, page, i, t, head, path, R: gl.constexpr, HEADS: gl.constexpr):
    Conv, _, _, Windows, Dest, Replay, Strides = G[:7]
    ConvStride, ChanStride, WinStride, DstStride, RepStride, _ = Strides
    at = Conv + page * ConvStride + i * ChanStride
    # Recompute the overlapping taps to avoid a projection spill and
    # a grid barrier. Negative positions index the committed conv window.
    # One 16-byte vector per channel, in tap order.
    weights = fragment(W[5], head * 4)
    positions = _tree_positions(path, t) if R == 16 else (t - 3, t - 2, t - 1, t)
    taps = ()
    for j in gl.static_range(4):
        pos = positions[j]
        if R == 16:
            sample = _reduce_qkv(T, W, i, gl.maximum(pos, 0), R, HEADS)
            if j != 3:
                old = gl.load(at + (pos + 3) * WinStride, (page >= 0) & (pos < 0), 0)
                sample = gl.where(pos >= 0, sample, old)
        elif pos >= 0:
            sample = _reduce_qkv(T, W, i, pos, R, HEADS)
        else:
            sample = gl.load(at + (pos + 3) * WinStride, page >= 0, 0)
        taps += (sample,)
    if HEADS == 4 and R == 4:
        gl.store(T.qkv + t * 1536 + i, taps[3])
    a = (
        bf(taps[0].to(gl.float32) * weights[0])
        + bf(taps[1].to(gl.float32) * weights[1])
        + bf(taps[2].to(gl.float32) * weights[2])
        + bf(taps[3].to(gl.float32) * weights[3])
    )
    out = (a * sigmoid(a)).to(gl.bfloat16)
    row = gl.load(Dest + t).to(gl.int64)
    dst = Windows + row * DstStride + i * ChanStride
    for j in gl.static_range(3):
        gl.store(dst + j * WinStride, taps[j + 1], row >= 0)
    gl.store(Replay + t * RepStride.to(gl.int64) + i - 256, out, i >= 256)
    val = out.to(gl.float32)
    # Q and K are shared across state heads. Replay uses raw K and V.
    if head < 4:
        inv = gl.rsqrt(gl.sum(val * val, 0) + 1.0e-6)
        val *= gl.where(head < 2, 0.08838834764831845, 1.0)
        val *= inv
    gl.store(T.local + t * (512 + HEADS * 128) + i, val)


@gluon.jit
def _tree_recurrence(
    parent,
    rows,
    k,
    h,
    initial,
    T,
    decay,
    update,
    HEADS: gl.constexpr,
    GROUP: gl.constexpr,
):
    # A warp owns one or two complete V rows. Parent snapshots stay
    # local to their owning warp, with a 32 or 64 KiB footprint per CTA.
    V_WIDTH: gl.constexpr = HEADS * 128
    layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4, per_phase=1, max_phase=1, order=[1, 0]
    )
    snapshots = gl.allocate_shared_memory(gl.float32, [16, rows.shape[0], 128], layout)
    qi = h // (HEADS // 2) * 128 + k
    # Root parent -1 aliases slot 15, which has no children and is
    # overwritten only after the last read of a parent. No per-node branch.
    snapshots.index(15).store(initial)
    for start in range(0, 16, GROUP):
        # Issue only the independent loads together. A parent can be
        # the immediately preceding node, so read it after its update.
        batch = ()
        for j in gl.static_range(GROUP):
            t = start + j
            ptr = T.local + t * (512 + V_WIDTH)
            batch += (
                (
                    gl.load(parent + t) & 15,
                    gl.load(ptr + qi + 256),
                    gl.load(ptr + qi),
                    gl.load(ptr + 512 + rows),
                    gl.load(decay + t * HEADS + h),
                    gl.load(update + t * HEADS + h),
                ),
            )
        outputs = ()
        for j in gl.static_range(GROUP):
            t = start + j
            p, key, q, val, alpha, beta = batch[j]
            state = snapshots.index(p).load(initial.type.layout) * alpha
            change = (val - gl.sum(state * key[None, :], 1)) * beta
            state += change[:, None] * key[None, :]
            snapshots.index(t).store(state)
            outputs += (gl.sum(state * q[None, :], 1),)
        # Keep global stores out of the dependent parent updates.
        for j in gl.static_range(GROUP):
            gl.store(T.recurrent + (start + j) * V_WIDTH + rows, outputs[j])


@gluon.jit
def delta_2048(
    C,
    W,
    G,
    T,
    hc_down,
    active: gl.constexpr = None,
    staged=None,
    block_norm: gl.constexpr = False,
    wide_tree: gl.constexpr = False,
):
    R: gl.constexpr = 16 if len(G) == 9 else 4
    _, State, Page, _, _, Replay, strides = G[:7]
    StateStride = strides[5]
    X = T.mixed
    Values = T.recurrent
    A = T.fp8
    Scale = T.scale
    decay = T.local + R * 1024
    update = decay + R * 4
    quant_2048(C, X, A, Scale, R, 2048, qkv=True)
    # Consume the staged QKV tile before loading the state. The projection
    # CTAs need no gate inputs and can overlap the separate gate CTAs.
    if staged is not None:
        project_block_qkv_2048(A, T.partial, staged)
    rows: gl.constexpr = 8 if wide_tree else 4
    state_ctas: gl.constexpr = 512 // rows
    pid = gl.program_id(0)
    page = gl.load(Page).to(gl.int64)
    page_base = State + page * StateStride
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    state_i = (pid % state_ctas) * rows + gl.arange(
        0, rows, layout=gl.SliceLayout(1, L)
    )
    k = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    state = gl.load(
        page_base + state_i[:, None] * 128 + k[None, :],
        (page >= 0) & (pid < state_ctas),
        0.0,
    ).to(gl.float32)
    if R == 16:
        # One scalar stays live across the projection. Only the first
        # 128 CTAs consume it, eight per token.
        path = gl.load(G[8] + pid // 8, pid < 128, 0).to(gl.int32)
    # Use the CTAs outside the 96 projection tiles to compute both
    # gates and write their raw BF16 replay inputs.
    gate_start: gl.constexpr = 96 if R == 16 else 100
    gate_count: gl.constexpr = 32 if R == 16 else 16
    if (pid >= gate_start) & (pid < gate_start + gate_count):
        for gate_pass in gl.static_range(R * 4 // gate_count):
            u = pid - gate_start + gate_pass * gate_count
            h = u % 4
            token = u // 4
            channels = lanes(2048)
            features = gl.load(X + token * 2048 + channels).to(gl.float32)
            wa = gl.load(W[4] + (h + 4) * 2048 + channels).to(gl.float32)
            wb = gl.load(W[4] + h * 2048 + channels).to(gl.float32)
            a_value = gl.sum(features * wa, 0).to(gl.bfloat16)
            b_value = gl.sum(features * wb, 0).to(gl.bfloat16)
            if R == 4:
                gl.store(T.ba + token * 8 + h, b_value)
                gl.store(T.ba + token * 8 + 4 + h, a_value)
            replay_base = Replay + token.to(gl.int64) * strides[4] + 768 + h
            gl.store(replay_base, a_value)
            gl.store(replay_base + 4, b_value)
            gain = gl.exp(gl.load(W[7] + h))
            bias = gl.load(W[8] + h)
            dt = a_value.to(gl.float32) + bias
            alpha = gl.exp(-gain * gl.where(dt > 20.0, dt, gl.log(1.0 + gl.exp(dt))))
            beta = sigmoid(b_value.to(gl.float32))
            gl.store(decay + u, alpha)
            gl.store(update + u, beta)
    if staged is None:
        project_tiles_2048(A, W[0], None, T.partial, R, 1536, 2048, 4, True)
    if R == 16:
        _sync(C, active)
        if pid < 128:
            head = pid % 8
            _convolve(
                W, G, T, page, head * 128 + lanes(128), pid // 8, head, path, R, 4
            )
        # With eight rows the upper half of the grid can reduce the
        # output gates concurrently with the tree recurrence.
        if wide_tree:
            gate_row = gl.where(pid >= state_ctas, pid - state_ctas, R)
        else:
            gate_row = pid
    else:
        col = pid % 24
        chunk = pid // 24
        head = col // 2
        if block_norm:
            if pid < 96:
                if col < 16:
                    leader = (chunk == 0) & (col % 2 == 0)
                    step = gl.where(leader, 2147483647 - 6, 1)
                    grid_sync((C + 2 + head).to(gl.int64), step)
                else:
                    # The 32 gate tiles are needed only by the four spare
                    # normalizer CTAs. Release each tile as it becomes ready.
                    gl.barrier()
                    gl.atomic_add(C + 10, 1, sem="release", scope="gpu")
        else:
            if pid < 96:
                # A convolution needs two column tiles from each of four K splits.
                # The four gates still read all eight tiles. The full-grid barrier
                # before recurrence retires these nine counters before MoE reuses them.
                group = gl.where(col < 16, col // 2, 8)
                leader = (chunk == 0) & (col == group * 2)
                participants = gl.where(group == 8, 32, 8)
                step = gl.where(leader, 2147483647 - (participants - 2), 1)
                grid_sync((C + 2 + group).to(gl.int64), step)
        # The remaining 16 CTAs can hint the output projection immediately.
        if pid >= 116:
            prefetch_weight(W[2], pid - 116, 16, 2048 * 512)
        # Two tiles per 128-channel head, two splits for the four windows.
        if (col < 16) & (chunk < 2):
            slot = chunk * 2 + col % 2
            i = head * 128 + lanes(128)
            for position_i in gl.static_range(4):
                if slot == position_i:
                    _convolve(W, G, T, page, i, position_i, head, None, R, 4)
        if block_norm:
            gate_row = gl.where((pid >= 128) & (pid < 132), pid - 128, 4)
            if gate_row < 4:
                gate_step = gl.where(pid == 128, 2147483647 - 34, 1)
                grid_sync((C + 10).to(gl.int64), gate_step)
        else:
            gate_row = gl.where((pid < 96) & (col == 16), chunk, 4)
    # Spread the HC down weights across the grid before the recurrence.
    prefetch_weight(hc_down, pid, 132, 8192 * 272 * 2)
    # One CTA per position keeps its gate values through recurrence.
    H: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    gh = gl.arange(0, 4, layout=gl.SliceLayout(1, H))
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, H))
    d = _gdn_head_channels(d)
    idx = gh[:, None] * 128 + d[None, :]
    valid = gh[:, None] < 4
    gate = gl.full((4, 128), 0.0, gl.float32, layout=H)
    norm = gl.full((128,), 0.0, gl.float32, layout=d.type.layout)
    if wide_tree:
        _sync(C, active)
    if gate_row < R:
        gate = sigmoid(_reduce_qkv(T, W, 1024 + idx, gate_row, R, 4).to(gl.float32))
        norm = gl.load(W[6] + d).to(gl.float32)
    if block_norm:
        gl.static_assert(R == 4)
        # All inputs to the recurrence are produced by CTAs 0..127.
        if pid < 128:
            _sync(C + 14, 128)
    elif not wide_tree:
        _sync(C, active)
    if R == 16 and not wide_tree:
        pre_o = preload_o_2048(W[2])
    if wide_tree:
        # The remaining CTAs can warm the O weights while the first
        # two groups update the state and reduce the output gates.
        first_idle: gl.constexpr = state_ctas + R
        if pid >= first_idle:
            prefetch_weight(W[2], pid - first_idle, 132 - first_idle, 2048 * 512)
    if pid < state_ctas:
        h = pid // (128 // rows)
        if R == 16:
            _tree_recurrence(G[7], state_i, k, h, state, T, decay, update, 4, 4)
        else:
            qi = h // 2 * 128 + k
            qs = ()
            keys = ()
            vals = ()
            for t in gl.static_range(4):
                ptr = T.local + t * 1024
                qs += (gl.load(ptr + qi),)
                keys += (gl.load(ptr + qi + 256),)
                vals += (gl.load(ptr + 512 + state_i),)
            for t in gl.static_range(4):
                alpha = gl.load(decay + t * 4 + h)
                beta = gl.load(update + t * 4 + h)
                q = qs[t]
                key = keys[t]
                val = vals[t]
                state *= alpha
                change = (val - gl.sum(state * key[None, :], 1)) * beta
                state += change[:, None] * key[None, :]
                gl.store(Values + t * 512 + state_i, gl.sum(state * q[None, :], 1))
    if wide_tree:
        pre_o = preload_o_2048(W[2])
    if block_norm:
        # Only the four idle CTAs normalize the recurrent result. They
        # consume all rows before overwriting the projection scales.
        _publish(C + 12, 4, 132, FIRST=128)
        if pid < 128:
            pre_o = preload_o_2048(W[2])
        else:
            pre_o = ((lanes(128) * 0,) * 4,) * 4
    else:
        _sync(C, active)
        if R == 4:
            pre_o = preload_o_2048(W[2])
    t = gate_row
    if t < R:
        z = gl.load(Values + t * 512 + idx, valid, 0.0).to(gl.float32)
        ss = _gdn_head_sum_squares(z)
        inv = gl.rsqrt(ss / 128.0 + 1.0e-6)
        v = bf(z * inv[:, None] * gate * norm[None, :])
        m = gl.maximum(1.0e-12, gl.max(gl.abs(v), None))
        gl.store(Scale + t, gl.div_rn(m, 448.0))
        if R == 16:
            q_offset = _tree_fp_offset(t, idx)
        else:
            q_offset = t * 512 + idx
        gl.store(
            A + q_offset,
            (v * gl.div_rn(448.0, m)).to(gl.float8e4nv).to(gl.uint8, bitcast=True),
            valid,
        )
    _sync(C, active)
    return project_o_2048(A, pre_o, R)


@gluon.jit(do_not_specialize=["rank"])
def qwen4_gdn_tp8(
    c,
    peers,
    rank,
    x,
    y,
    hc,
    w,
    experts,
    state,
    t,
    s,
    next_hc,
    WIDTH: gl.constexpr,
    continuation,
    prepared: gl.constexpr,
    ple,
    stage_qkv: gl.constexpr = False,
    block_hc: gl.constexpr = False,
    wide_tree: gl.constexpr = False,
):
    # Ten blocks own the following layer's PLE projection. They meet only
    # at their own reduction barrier and never enter a GDN barrier.
    active: gl.constexpr = 132 if ple is not None else None
    if ple is not None:
        if gl.program_id(0) >= 132:
            _ple_tp8_2048(peers, rank, c, ple, gl.program_id(0) - 132, 8)
            return
    R: gl.constexpr = 16 if len(state) == 9 else 4
    staged = stage_block_qkv_2048(c, w[0]) if stage_qkv else None
    begin(c)
    if not prepared:
        mixer_2048(
            c,
            x,
            hc[0],
            t,
            R,
            WIDTH,
            0,
            False,
            next_projection=w[0],
            active=active,
            block_hc=block_hc,
        )
    projected = delta_2048(
        c,
        w,
        state,
        t,
        hc[1][1],
        active,
        staged,
        block_norm=block_hc,
        wide_tree=wide_tree,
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
        R,
        WIDTH,
        False,
        w[3],
        projected,
        next_hc,
        continuation,
        active,
        block_hc=block_hc,
    )


@gluon.jit
def _chain_recurrence_2560(rows, k, h, state, T, decay, update, R: gl.constexpr):
    # All tokens extend the preceding state. Keep it in registers and
    # stage the independent Q/K/V and gate reads before the updates.
    qi = h // 3 * 128 + k
    batch = ()
    for t in gl.static_range(R):
        ptr = T.local + t * 1280
        batch += (
            (
                gl.load(ptr + qi + 256),
                gl.load(ptr + qi),
                gl.load(ptr + 512 + rows),
                gl.load(decay + t * 6 + h),
                gl.load(update + t * 6 + h),
            ),
        )
    for t in gl.static_range(R):
        key, q, val, alpha, beta = batch[t]
        state *= alpha
        change = (val - gl.sum(state * key[None, :], 1)) * beta
        state += change[:, None] * key[None, :]
        gl.store(T.recurrent + t * 768 + rows, gl.sum(state * q[None, :], 1))


@gluon.jit
def delta_2560(
    C,
    W,
    G,
    T,
    hc_down,
    peers=None,
    rank=0,
    active: gl.constexpr = None,
    ROWS: gl.constexpr = 4,
    wide_tree: gl.constexpr = False,
):
    R: gl.constexpr = 16 if len(G) == 9 else ROWS
    _, State, Page, _, _, Replay, strides = G[:7]
    StateStride = strides[5]
    X = T.mixed
    Values = T.recurrent
    A = T.fp8
    Scale = T.scale
    decay = T.local + R * 1280
    update = decay + R * 6
    pid = gl.program_id(0)
    page = gl.load(Page).to(gl.int64)
    page_base = State + page * StateStride
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    k = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    if R != 16 or wide_tree:
        # Load the eight independent state rows per CTA while the
        # activation is quantized on the first R CTAs.
        state_i = pid * 8 + gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        state = gl.load(
            page_base + state_i[:, None] * 128 + k[None, :],
            (pid < 96) & (page >= 0),
            0.0,
        ).to(gl.float32)
    quant_2560(C, X, A, Scale, R, 2560)
    project_tiles_2560(A, W[0], None, T.partial, R, 2048, 2560, 4, True)
    if R == 16:
        _sync(C)
        for job in range(pid, 160, gl.num_programs(0)):
            head = job % 10
            path = gl.load(G[8] + job // 10).to(gl.int32)
            _convolve(
                W, G, T, page, head * 128 + lanes(128), job // 10, head, path, R, 6
            )
        # Use the CTAs outside the 96 recurrent tiles to hold the gates.
        if wide_tree:
            gate_row = gl.where(pid >= 96, pid - 96, R)
        else:
            gate_row = pid
        u = pid
    else:
        # Four K splits of 32 column tiles. Only the producers of Q/K
        # (8 columns), V (12), or the output gate (12) need to meet.
        col = pid % 32
        split = pid // 32
        if pid < 128:
            group = gl.where(col < 8, 0, gl.where(col < 20, 1, 2))
            leader = (pid == 0) | (pid == 8) | (pid == 20)
            step = gl.where(leader, 2147483647 - gl.where(col < 8, 30, 46), 1)
            counter = C + 2 + group
            if R == 6:
                # Only the three splits with convolution or gate readers
                # wait. All producers meet again before counter reuse.
                if (col < 22) & (split < 3):
                    grid_sync(counter.to(gl.int64), step)
                else:
                    gl.barrier()
                    gl.atomic_add(counter, 1, sem="release", scope="gpu")
            else:
                grid_sync(counter.to(gl.int64), step)
        if (col < 20) & (split < R // 2):
            head = col // 2
            slot = split * 2 + col % 2
            for pos in gl.static_range(R):
                if slot == pos:
                    _convolve(
                        W, G, T, page, head * 128 + lanes(128), pos, head, None, R, 6
                    )
        if R == 6:
            # Use spare CTAs above the 128 projection tiles for the first
            # A/B dots. Gate producers retain the remaining dots.
            gate_row = gl.where((col >= 20) & (col < 22), split * 2 + col - 20, R)
            u = gl.where((col >= 22) & (col < 31), split * 9 + col - 22, -1)
            spare = gl.num_programs(0) - 128
            u = gl.where(pid >= 128, pid - 128, gl.where(u >= spare, u, -1))
        else:
            gate_row = gl.where((pid < 128) & (col == 20), split, 4)
            u = gl.where(col < 20, (split - 2) * 20 + col, -1)
    if (u >= 0) & (u < R * 6):
        h = u % 6
        token = u // 6
        channels = lanes(4096)
        features = gl.load(X + token * 2560 + channels, channels < 2560, 0.0).to(
            gl.float32
        )
        wa = gl.load(W[4] + (h + 6) * 2560 + channels, channels < 2560, 0.0).to(
            gl.float32
        )
        wb = gl.load(W[4] + h * 2560 + channels, channels < 2560, 0.0).to(gl.float32)
        a_value = gl.sum(features * wa, 0).to(gl.bfloat16)
        b_value = gl.sum(features * wb, 0).to(gl.bfloat16)
        replay_base = Replay + token.to(gl.int64) * strides[4] + 1024 + h
        gl.store(replay_base, a_value)
        gl.store(replay_base + 6, b_value)
        gain = gl.exp(gl.load(W[7] + h))
        bias = gl.load(W[8] + h)
        dt = a_value.to(gl.float32) + bias
        alpha = gl.exp(-gain * gl.where(dt > 20.0, dt, gl.log(1.0 + gl.exp(dt))))
        beta = sigmoid(b_value.to(gl.float32))
        gl.store(decay + u, alpha)
        gl.store(update + u, beta)
    # One CTA per position keeps its gate values through recurrence.
    H: gl.constexpr = (
        gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        if R == 6
        else gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    )
    gh = gl.arange(0, 8, layout=gl.SliceLayout(1, H))
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, H))
    if R == 6:
        d = _gdn_head_channels(d)
    idx = gh[:, None] * 128 + d[None, :]
    valid = gh[:, None] < 6
    gate = gl.full((8, 128), 0.0, gl.float32, layout=H)
    norm = gl.full((128,), 0.0, gl.float32, layout=d.type.layout)
    if gate_row < R:
        gate = sigmoid(
            _reduce_qkv(T, W, 1280 + gl.minimum(idx, 767), gate_row, R, 6).to(
                gl.float32
            )
        )
        norm = gl.load(W[6] + d).to(gl.float32)
    prefetch_weight(W[2], pid, 132, 2560 * 768)
    _sync(C, active)
    if wide_tree:
        if pid < 96:
            # Two nodes at a time keep the unrolled working set small
            # with two V rows per warp and six heads per shard.
            _tree_recurrence(G[7], state_i, k, pid // 16, state, T, decay, update, 6, 2)
    elif R == 16:
        # Keep the 32 KiB snapshot budget of four value rows per CTA.
        for job in range(pid, 192, gl.num_programs(0)):
            state_i = job * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, L))
            state = gl.load(
                page_base + state_i[:, None] * 128 + k[None, :],
                page >= 0,
                0.0,
            ).to(gl.float32)
            _tree_recurrence(G[7], state_i, k, job // 32, state, T, decay, update, 6, 4)
    elif pid < 96:
        # Two rows per warp fit all six heads in a single wave.
        _chain_recurrence_2560(state_i, k, pid // 16, state, T, decay, update, R)
    # Six-row stripes can read the independent O weights while the
    # remaining recurrent CTAs finish. Only z depends on their stores.
    if R != 6:
        _sync(C, active)
    if R != 16:
        tile = (pid % 4) * (gl.num_programs(0) // 4) + pid // 4
        pre = _pre_o_2560(W[2], tile)
    if R == 6:
        _sync(C, active)
    t = gate_row
    if t < R:
        z = gl.load(Values + t * 768 + idx, valid, 0.0).to(gl.float32)
        ss = _gdn_head_sum_squares(z) if R == 6 else gl.sum(z * z, 1)
        inv = gl.rsqrt(ss / 128.0 + 1.0e-6)
        v = bf(z * inv[:, None] * gate * norm[None, :])
        m = gl.maximum(1.0e-12, gl.max(gl.abs(v), None))
        gl.store(Scale + t, gl.div_rn(m, 448.0))
        if R == 16:
            q_offset = _tree_fp_offset(t, idx)
        else:
            q_offset = t * 768 + idx
        gl.store(
            A + q_offset,
            (v * gl.div_rn(448.0, m)).to(gl.float8e4nv).to(gl.uint8, bitcast=True),
            valid,
        )
    _sync(C, active)
    if R != 16:
        _chain_o_2560(C, T, W, pre, R, peers, rank)
    else:
        project_tiles_2560(A, W[2], None, T.partial, R, 2560, 768, 4, True)
        _sync(C)
        reduce_tiles_2560(T.partial, T.local, Scale, W[3], R, 2560, 4)
        _sync(C)


@gluon.jit(do_not_specialize=["rank"])
def qwen38_gdn_tp8(
    c,
    peers,
    rank,
    x,
    y,
    hc,
    w,
    experts,
    state,
    t,
    s,
    next_hc,
    WIDTH: gl.constexpr,
    continuation,
    prepared: gl.constexpr,
    ple,
    ROWS: gl.constexpr = 4,
    block_hc: gl.constexpr = False,
    wide_tree: gl.constexpr = False,
):
    active: gl.constexpr = None
    R: gl.constexpr = 16 if len(state) == 9 else ROWS
    if not prepared:
        mixer_2560(
            c, x, hc[0], t, R, WIDTH, 0, False, next_projection=w[0], active=active
        )
    # The input mixer is local. Start the peer epoch after it to reduce
    # spills at block entry. The quantization fence publishes the epoch
    # before any output projection can read it.
    begin(c)
    delta_2560(c, w, state, t, hc[1][1], peers, rank, active, R, wide_tree)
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
        R,
        WIDTH,
        False,
        w[3],
        None,
        next_hc,
        continuation,
        active,
        block_hc=block_hc,
    )
