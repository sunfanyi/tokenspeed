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

"""GDN state and gate layouts for SAIL PLA prefill and packed decode."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.thirdparty.sail_pla import flashqla, packed_gdn_decoder


def supports_prefill(traits):
    return (
        traits.get("host_raw_gates", False)
        and traits.get("head_config") in flashqla().SUPPORTED_HEAD_CONFIGS
    )


def _head_rows(tensor):
    if tensor.stride(-1) == 1 and tensor.stride(0) >= tensor.shape[-1]:
        return tensor
    return tensor.contiguous()


def launch_chunk_prefill(
    q,
    k,
    v,
    raw_gates,
    initial_state,
    cu_seqlens,
    cu_seqlens_cpu,
    *,
    scale,
    qk_l2norm,
    workspace,
    num_householder,
    decay_lower_bound,
    output_h,
    output_final_state,
    state_checkpoints,
):
    """Run the indexed PLA scan and return its output and private final state."""
    if (
        num_householder != 1
        or decay_lower_bound is not None
        or output_h
        or state_checkpoints is not None
        or cu_seqlens_cpu is None
        or not qk_l2norm
    ):
        raise ValueError(
            "SAIL PLA requires a dense normalized GDN scan with host bounds"
        )
    # PLA updates its indexed K-last state in place. Dense scans return a
    # separate FP32 final state and preserve the caller's initial state.
    state = initial_state.to(
        torch.float32, copy=True, memory_format=torch.contiguous_format
    )
    slots = torch.arange(state.shape[0], device=state.device, dtype=torch.int32)
    # PLA retains recent chunk plans and their device bounds across forwards.
    # Give it owned bounds so its plan cache can release with the workspace.
    with workspace:
        _, _, out, _, _ = flashqla().chunk_gated_delta_rule_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            None,
            None,
            raw_gate_a=_head_rows(raw_gates.a),
            raw_beta_b=_head_rows(raw_gates.b),
            A_log=raw_gates.A_log.float().contiguous(),
            dt_bias=raw_gates.dt_bias.float().contiguous(),
            scale=scale,
            initial_state=state,
            initial_state_indices=slots,
            cu_seqlens=cu_seqlens.to(torch.int32, copy=True),
            raw_cu_seqlens=tuple(cu_seqlens_cpu.tolist()),
            normalize_qk=qk_l2norm,
            output_final_state=False,
        )
    return out, state if output_final_state else None


@triton.jit(do_not_specialize=["B"])
def _prepare_packed_decode(
    bias,
    bias_bf16,
    reads,
    writes,
    slots,
    B,
    HV: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    heads = tl.arange(0, HEAD_BLOCK)
    original = tl.load(bias + heads, mask=heads < HV, other=0).to(tl.float32)
    packed = original.to(tl.bfloat16)
    # PLA consumes BF16 bias. This check also covers live FP32 weight updates
    # in already-captured graphs, without reading a device value on the host.
    exact = tl.sum((packed.to(tl.float32) != original).to(tl.int32), 0) == 0
    if tl.program_id(0) == 0:
        tl.store(bias_bf16 + heads, packed, mask=heads < HV)
    row = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    src = tl.load(reads + row, mask=row < B, other=-1)
    dst = tl.load(writes + row, mask=row < B, other=-1)
    tl.store(slots + row, tl.where(exact & (src == dst), dst, -1), mask=row < B)


def decode_view(inputs, state, *, target, sm_count, warming):
    # Packing costs more than one Triton launch in eager mode.
    q, _, v = inputs[:3]
    if target in ("sail_pla", "sail_pla_gdn_decode_step") or (
        target is None
        and q.is_cuda
        and q.shape[0] * v.shape[-2] > 3 * sm_count
        and (warming or torch.cuda.is_current_stream_capturing())
    ):
        if packed_gdn_decoder() is not None:
            return packed_pla_qkv(*inputs, *state)
    return None


def packed_pla_qkv(q, k, v, a, b, A_log, dt_bias, state, reads, writes):
    """Return the packed QKV row only if all operands satisfy PLA's native ABI."""
    if q.ndim != 4 or v.ndim != 4 or q.device.type != "cuda":
        return None
    batch, t, h, d = q.shape
    hv = v.shape[2]
    if not (
        batch > 0
        and t == 1
        and d == v.shape[3] == 128
        and 0 < h <= hv
        and hv % h == 0
        and q.shape == k.shape
        and v.shape[:2] == (batch, 1)
        and a.shape == b.shape == (batch, 1, hv)
        and a.stride(-1) == b.stride(-1) == 1
        and min(a.stride(0), b.stride(0)) >= hv
        and q.dtype
        == k.dtype
        == v.dtype
        == a.dtype
        == b.dtype
        == state.dtype
        == torch.bfloat16
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and A_log.dtype == torch.float32
        and A_log.shape == dt_bias.shape == (hv,)
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and state.shape[1:] == (hv, d, d)
        and state.stride()[1:] == (d * d, d, 1)
        and state.shape[0] > 0
        and state.stride(0) >= hv * d * d
    ):
        return None
    indices = (reads,) if writes is None else (reads, writes)
    if any(
        index.shape != (batch,)
        or index.dtype != torch.int32
        or not index.is_contiguous()
        for index in indices
    ) or any(
        x.device != q.device for x in (k, v, a, b, A_log, dt_bias, state, *indices)
    ):
        return None
    width = (2 * h + hv) * d
    # Singleton row strides need not describe the full packed projection.
    pitch = width if batch == 1 else q.stride(0)
    if pitch < width:
        return None
    storage = q.untyped_storage()
    end = q.storage_offset() + (batch - 1) * pitch + width
    if end * q.element_size() > storage.nbytes():
        return None
    base = storage.data_ptr()
    for view, start in ((q, 0), (k, h * d), (v, 2 * h * d)):
        if (
            view.untyped_storage().data_ptr() != base
            or view.storage_offset() != q.storage_offset() + start
            or view.stride()[-2:] != (d, 1)
            or (batch > 1 and view.stride(0) != pitch)
        ):
            return None
    # PLA reads 16-byte vectors, uses int64 for the state-page pitch and
    # int32 for token offsets. Its grid is [V tiles, heads per group, B*H].
    int_max = (1 << 31) - 1
    if (
        q.data_ptr() % 16
        or pitch % 8
        or state.data_ptr() % 16
        or state.stride(0) % 8
        or max(batch * h, hv // h) > 65535
        or hv * d * d > int_max
        or batch * hv * d > int_max
        or any(
            max(stride, (batch - 1) * stride + size) > int_max
            for stride, size in ((pitch, width), (a.stride(0), hv), (b.stride(0), hv))
        )
    ):
        return None
    return q.as_strided((batch, width), (pitch, 1))


def launch_packed_decode(
    q,
    k,
    v,
    *,
    warming,
    triton_decode,
    num_householder,
    decay_lower_bound,
    packed_qkv=None,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    scale=None,
    output_state_indices=None,
    use_qk_l2norm=True,
):
    """PLA handles private live pages. Triton handles COW, missing pages and FP32 bias."""
    if num_householder != 1 or decay_lower_bound is not None:
        raise ValueError(
            "SAIL PLA decode requires num_householder=1 and decay_lower_bound=None"
        )
    if packed_qkv is None:
        packed_qkv = packed_pla_qkv(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
            output_state_indices,
        )
        if packed_qkv is None:
            raise ValueError(
                "SAIL PLA decode requires compatible packed PPU QKV and state"
            )
    batch, _, hv, dim = v.shape
    reads = initial_state_indices
    writes = reads if output_state_indices is None else output_state_indices
    with torch.cuda.device(q.device):
        slots = torch.empty_like(reads)
        packed_bias = torch.empty_like(dt_bias, dtype=torch.bfloat16)
        _prepare_packed_decode[(triton.cdiv(batch, 128),)](
            dt_bias,
            packed_bias,
            reads,
            writes,
            slots,
            batch,
            hv,
            triton.next_power_of_2(hv),
            128,
        )
        out = q.new_empty((batch, 1, hv, dim))
        packed_gdn_decoder()(
            packed_qkv,
            a[:, 0],
            b[:, 0],
            A_log,
            packed_bias,
            1.0,
            20.0,
            dim**-0.5 if scale is None else scale,
            initial_state,
            slots,
            out,
            use_qk_l2norm,
            None,
            False,
        )
        recurrence = dict(
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            output_state=None,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            disable_state_update=False,
            output_state_indices=output_state_indices,
            intermediate_states_buffer=None,
            per_token_output_state_indices=None,
            tree_ancestors=None,
            out=out,
        )
        if warming:
            # Eager uses the unmasked Triton specialization. Compile it without
            # applying the recurrence a second time to the same live state.
            triton_decode(q, k, v, **recurrence, compile_only=True)
        return triton_decode(
            q, k, v, **recurrence, compile_only=False, completed_slots=slots
        )
