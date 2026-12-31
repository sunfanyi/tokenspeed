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

"""PPU ReplaySSM verification for explicit draft trees."""

from __future__ import annotations

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _split_dot_scale(scale):
    """The power-of-two factor of a row normalizer and its signed mantissa."""
    power = (scale.to(tl.uint32, bitcast=True) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    return power, scale / tl.where(power != 0.0, power, 1.0)


@triton.jit
def _tree_state_tile(p_h0, o_k, idx, mask_v, K: tl.constexpr):
    # The page base already includes the 64-bit page offset and V rows.
    return tl.load(
        p_h0 + o_k[None, :],
        mask=(idx >= 0) & mask_v[:, None] & (o_k < K)[None, :],
        other=0,
    )


@triton.jit(
    do_not_specialize=[
        "T",
        "h0_row_stride",
        "decay_lower_bound",
    ],
    do_not_specialize_on_alignment=["a", "b"],
)
def _gdn_tree_verify_chunked_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    decay_lower_bound,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_row_stride,
    h0_indices,
    tree_ancestors,
    replay,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    FP32_PANEL: tl.constexpr,
    STATE_STAGES: tl.constexpr,
    T_BLOCK: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    HAS_DECAY_LOWER_BOUND: tl.constexpr,
    LOG2_T_BLOCK: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    BF16_DOT: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
):
    """ReplaySSM draft-tree GDN verify of up to ``T_BLOCK`` nodes at once, in the chunked form.

    The K-last state pool is read-only. The input ``tree_ancestors`` is the ``[B, T]``
    int64 ancestor-or-self bitmask. With ``G_t`` the gate summed over node t's
    root path, ``D[t, s] = exp(G_t - G_s)`` for each ancestor s (summed over
    the path segment, not subtracted), and ``U`` the beta-scaled delta updates
    solving ``(I + beta * D_strict * k k^T) U = beta * (v - exp(G) * k h0)``,
    node t's output is ``exp(G_t) q_t h0 + sum_s D[t, s] (q_t . k_s) U_s``:
    the recurrence along that path, without its serial steps. The pool is left
    untouched. With ``HAS_REPLAY`` it also copies each node's k, v, a and b, as
    loaded, into its ``replay`` row ``[k | v | a | b]`` (the ReplaySSM payload).
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = (i_nh // HV).to(tl.int64), i_nh % HV
    i_h = i_hv // (HV // H)
    nodes = tl.arange(0, T_BLOCK)
    valid = nodes < T
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    b_A = tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    p_q = q + i_n * Q_STRIDES[0] + nodes[:, None] * Q_STRIDES[1] + i_h * Q_STRIDES[2]
    p_k = k + i_n * K_STRIDES[0] + nodes[:, None] * K_STRIDES[1] + i_h * K_STRIDES[2]
    idx = tl.load(h0_indices + i_n).to(tl.int64)
    p_h0 = h0_source + idx * h0_row_stride + i_hv * V * K + o_v[:, None] * K

    p_v = (
        v
        + i_n * V_STRIDES[0]
        + nodes[:, None] * V_STRIDES[1]
        + i_hv * V_STRIDES[2]
        + o_v[None, :] * V_STRIDES[3]
    )
    v_mask = valid[:, None] & mask_v[None, :]
    # At full V width the FP32 accumulators and the solve fill the register
    # file. Defer the entire V tile (including its raw replay copy) there.
    late_v: tl.constexpr = FP32_PANEL and BV == 128
    if not late_v:
        b_v = tl.load(p_v, mask=v_mask, other=0)
    b_a = tl.load(
        a + i_n * A_STRIDES[0] + nodes * A_STRIDES[1] + i_hv * A_STRIDES[2],
        mask=valid,
        other=0,
    )
    b_b = tl.load(
        b + i_n * B_STRIDES[0] + nodes * B_STRIDES[1] + i_hv * B_STRIDES[2],
        mask=valid,
        other=0,
    )
    REPLAY_WIDTH: tl.constexpr = H * K + HV * V + 2 * HV
    p_replay = replay + (i_n * T + nodes).to(tl.int64) * REPLAY_WIDTH
    p_replay_v = p_replay[:, None] + H * K + i_hv * V + o_v[None, :]
    # Gates come from each value head's first V tile, k from each key head's first value head.
    writes_k = HAS_REPLAY & (i_v == 0) & (i_hv % (HV // H) == 0)
    if HAS_REPLAY:
        if not late_v:
            tl.store(p_replay_v, b_v, mask=v_mask)
        tl.store(p_replay + H * K + HV * V + i_hv, b_a, mask=valid & (i_v == 0))
        tl.store(p_replay + H * K + HV * V + HV + i_hv, b_b, mask=valid & (i_v == 0))
    if not (BF16_DOT or late_v):
        b_v = b_v.to(tl.float32)
    b_a = b_a.to(tl.float32)
    b_b = b_b.to(tl.float32)

    r_q = tl.full([T_BLOCK], 1.0, tl.float32) * scale
    r_k = tl.full([T_BLOCK], 1.0, tl.float32)
    if USE_QK_L2NORM_IN_KERNEL:
        sq_q = tl.zeros([T_BLOCK], dtype=tl.float32)
        sq_k = tl.zeros([T_BLOCK], dtype=tl.float32)
        # Preserve the original Q/K reduction order even for wider state tiles.
        NORM_BK: tl.constexpr = 32 if BF16_DOT and BK > 32 else BK
        # Limit live normalization strips on PPU.
        for kc in (tl.range if BF16_DOT else tl.static_range)(0, K, NORM_BK):
            norm_k = kc + tl.arange(0, NORM_BK)
            norm_mask = valid[:, None] & (norm_k < K)[None, :]
            x_q = tl.load(p_q + norm_k[None, :] * Q_STRIDES[3], mask=norm_mask, other=0)
            x_k = tl.load(p_k + norm_k[None, :] * K_STRIDES[3], mask=norm_mask, other=0)
            sq_q += tl.sum(x_q.to(tl.float32) * x_q.to(tl.float32), 1)
            sq_k += tl.sum(x_k.to(tl.float32) * x_k.to(tl.float32), 1)
        r_q = scale / tl.sqrt(sq_q + 1e-6)
        r_k = 1.0 / tl.sqrt(sq_k + 1e-6)

    if BF16_DOT:
        # Apply only the exponent before the BF16 matrix products. It keeps the
        # products in normalized range and preserves normal BF16 significands.
        q_scale, r_q = _split_dot_scale(r_q)
        k_scale, r_k = _split_dot_scale(r_k)
    else:
        q_scale, k_scale = r_q, r_k

    # K-chunked so the h0 tile and the normalized rows never all sit in registers.
    kk = tl.zeros([T_BLOCK, T_BLOCK], dtype=tl.float32)
    qk = tl.zeros([T_BLOCK, T_BLOCK], dtype=tl.float32)
    kh = tl.zeros([T_BLOCK, BV], dtype=tl.float32)
    qh = tl.zeros([T_BLOCK, BV], dtype=tl.float32)
    # Pipelined: a small grid is latency-bound on the cold state rows.
    for kc in tl.range(0, K, BK, num_stages=STATE_STAGES):
        o_k = kc + tl.arange(0, BK)
        if BF16_DOT:
            c_h = _tree_state_tile(p_h0, o_k, idx, mask_v, K)
        mask_qk = valid[:, None] & (o_k < K)[None, :]
        c_q = tl.load(p_q + o_k[None, :] * Q_STRIDES[3], mask=mask_qk, other=0)
        c_k = tl.load(p_k + o_k[None, :] * K_STRIDES[3], mask=mask_qk, other=0)
        if HAS_REPLAY:
            tl.store(
                p_replay[:, None] + i_h * K + o_k[None, :], c_k, mask=mask_qk & writes_k
            )
        if not BF16_DOT:
            c_h = _tree_state_tile(p_h0, o_k, idx, mask_v, K)
        c_q = c_q.to(tl.float32) * q_scale[:, None]
        c_k = c_k.to(tl.float32) * k_scale[:, None]
        if BF16_DOT:
            c_q, c_k = c_q.to(tl.bfloat16), c_k.to(tl.bfloat16)
        else:
            c_h = c_h.to(tl.float32)
        kk += tl.dot(c_k, tl.trans(c_k), input_precision="ieee")
        qk += tl.dot(c_q, tl.trans(c_k), input_precision="ieee")
        kh += tl.dot(c_k, tl.trans(c_h), input_precision="ieee")
        qh += tl.dot(c_q, tl.trans(c_h), input_precision="ieee")
    if BF16_DOT:
        kk *= r_k[:, None] * r_k[None, :]
        qk *= r_q[:, None] * r_k[None, :]
        kh *= r_k[:, None]
        qh *= r_q[:, None]

    x = b_a + b_dt_bias
    beta_x = softplus_beta * x
    softplus_x = tl.where(
        beta_x <= softplus_threshold,
        (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
        x,
    )
    # A finite floor keeps an infinite gate's zero decay out of 0 * inf below.
    gate_floor = decay_lower_bound if HAS_DECAY_LOWER_BOUND else -1e30
    b_g = tl.maximum(-b_A * softplus_x, gate_floor)
    b_beta = 1.0 / (1.0 + tl.exp(-b_b))

    bits = tl.load(tree_ancestors + i_n * T + nodes, mask=valid, other=0)
    anc = ((bits[:, None] >> nodes[None, :].to(tl.int64)) & 1) != 0
    path_gates = tl.where(anc, b_g[None, :], 0.0)
    gate = tl.sum(path_gates, 1)
    # Sum each segment's gates exactly: the gates on t's path off s's path.
    segment = tl.dot(
        path_gates, tl.trans(tl.where(anc, 0.0, 1.0)), input_precision="ieee"
    )
    decay = tl.where(anc, tl.exp(segment), 0.0)
    m = tl.where(
        anc & (nodes[:, None] != nodes[None, :]), b_beta[:, None] * decay * kk, 0.0
    )
    # (I + m)^-1 by doubling diagonal blocks: [[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]].
    block = nodes[:, None] ^ nodes[None, :]
    inv = (block == 0).to(tl.float32) - tl.where(block == 1, m, 0.0)
    for level in tl.static_range(1, LOG2_T_BLOCK):
        c = tl.where((block >> level) == 1, m, 0.0)
        inv -= tl.dot(
            inv,
            tl.dot(c, inv, input_precision="ieee"),
            input_precision="ieee",
        )

    if late_v:
        b_v = tl.load(p_v, mask=v_mask, other=0)
        if HAS_REPLAY:
            tl.store(p_replay_v, b_v, mask=v_mask)
    decay_h0 = tl.exp(gate)[:, None]
    # A vanished decay drops the h0 terms even where an extreme state overflowed them.
    kh = tl.where(decay_h0 > 0, decay_h0 * kh, 0.0)
    qh = tl.where(decay_h0 > 0, decay_h0 * qh, 0.0)
    if BF16_DOT or late_v:
        b_v = b_v.to(tl.float32)
    u = tl.dot(inv, b_beta[:, None] * (b_v - kh), input_precision="ieee")
    b_o = qh + tl.dot(decay * qk, u, input_precision="ieee")
    tl.store(
        o + ((i_n * T + nodes[:, None]) * HV + i_hv) * V + o_v[None, :],
        b_o.to(o.dtype.element_ty),
        mask=valid[:, None] & mask_v[None, :],
    )


def launch_tree_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    decay_lower_bound: float | None,
    scale: float,
    use_qk_l2norm: bool,
    tree_ancestors: torch.Tensor,
    replay_payload: torch.Tensor | None,
    sm_count: int,
    max_active_ctas,
    warm: bool,
    compile_only: bool,
) -> torch.Tensor:
    B, T, H, K = q.shape
    HV, V = v.shape[2:]
    if not 1 <= T <= 16:
        raise ValueError(f"PPU tree verify holds 1 to 16 nodes, got {T}")
    o = q.new_empty(B, T, HV, V)
    # Once the (request, head) programs outnumber the SMs, fewer and wider V tiles are faster.
    wide = B * HV > sm_count
    key_tile = max(16, triton.next_power_of_2(K))
    value_tile = max(16, triton.next_power_of_2(V))
    BV = min(value_tile, 128 if wide else 64)
    # Half-width V tiles (>= 16 for tl.dot) fill the SMs at a few requests, up to two programs per SM.
    if BV >= 32 and triton.cdiv(V, BV // 2) * B * HV <= 2 * sm_count:
        BV //= 2
    # Narrow V only while the extra programs still fit in one wave.
    # Keep the four-warp Q/K reductions in exactly the same order.
    fp32_tree = initial_state.dtype == torch.float32 and q.dtype == torch.bfloat16
    # Classify the shard once, independently of the current graph batch.
    narrow_programs = triton.cdiv(V, 16) * HV
    narrow_wave = fp32_tree and narrow_programs <= sm_count
    if fp32_tree and BV == 32 and B * narrow_programs <= sm_count:
        BV = 16

    bf16_tree = q.dtype == initial_state.dtype == torch.bfloat16
    fp32_panel = fp32_tree and K == V == 128

    def block_k(tile_v: int) -> int:
        # Keep up to 4096 BF16 state elements per CTA on sparse PPU grids.
        if bf16_tree:
            return min(key_tile, 128, 4096 // tile_v)
        return min(key_tile, 32)

    def state_stages(tile_v: int) -> int:
        if bf16_tree and K > block_k(tile_v):
            # Prefetch one panel while consuming its predecessor.
            return 2
        # A full FP32 panel is already 16 KiB. Match the delayed V load
        # above and limit the number of panels held across the products.
        if fp32_panel and tile_v == 128:
            return 1
        # Smaller tiles retain the original pipeline for shards fitting
        # one wave at BV16, independent of the graph batch.
        if not fp32_panel or narrow_wave:
            return 3
        if tile_v == 64:
            return 2
        if tile_v == 32 and (
            q.stride(1) != H * K or triton.cdiv(V, tile_v) * HV > sm_count
        ):
            return 4
        return 3

    arguments = dict(
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        decay_lower_bound=(
            0.0 if decay_lower_bound is None else float(decay_lower_bound)
        ),
        q=q,
        k=k,
        v=v,
        b=b,
        o=o,
        h0_source=initial_state,
        h0_row_stride=initial_state.stride(0),
        h0_indices=initial_state_indices,
        tree_ancestors=tree_ancestors,
        replay=o if replay_payload is None else replay_payload,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=block_k(BV),
        BV=BV,
        FP32_PANEL=fp32_panel,
        STATE_STAGES=state_stages(BV),
        T_BLOCK=16,
        HAS_REPLAY=replay_payload is not None,
        HAS_DECAY_LOWER_BOUND=decay_lower_bound is not None,
        LOG2_T_BLOCK=4,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        BF16_DOT=bf16_tree,
        Q_STRIDES=q.stride(),
        K_STRIDES=k.stride(),
        V_STRIDES=v.stride(),
        A_STRIDES=a.stride(),
        B_STRIDES=b.stride(),
        num_warps=4,
    )
    if warm:
        # Include the wide and half-width tiles reachable at later batches.
        tiles = {min(value_tile, width) for width in (64, 128)}
        tiles |= {tile // 2 for tile in tiles if tile >= 32}
        if narrow_wave:
            tiles.add(16)
        for tile in sorted(tiles):
            if fp32_panel and tile == 128:
                continue  # Both schedules are prepared below.
            compiled = _gdn_tree_verify_chunked_kernel.warmup(
                **{
                    **arguments,
                    "BV": tile,
                    "BK": block_k(tile),
                    "STATE_STAGES": state_stages(tile),
                },
                grid=(triton.cdiv(V, tile), B * HV),
            )
            if bf16_tree and compiled is not None:
                compiled._init_handles()
    if fp32_panel and (warm or BV == 128):
        # A second panel can hide memory latency but costs registers.
        # Use it for multi-wave grids only if it adds no extra wave.
        # The driver's occupancy query is cached per compiled kernel.
        def wave_count(stages: int) -> int:
            kernel = _gdn_tree_verify_chunked_kernel.warmup(
                **{**arguments, "BV": 128, "STATE_STAGES": stages}, grid=(1, B * HV)
            )
            return triton.cdiv(B * HV, sm_count * max_active_ctas(kernel))

        single, double = wave_count(1), wave_count(2)
        if BV == 128 and single > 1 and double <= single:
            arguments["STATE_STAGES"] = 2
    if not compile_only:
        _gdn_tree_verify_chunked_kernel[(triton.cdiv(V, BV), B * HV)](**arguments)
    return o
