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

"""PPU GDN packed decode with SAIL PLA."""

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.sail_pla import packed_gdn_decoder


_PLA_TARGETS = ("sail_pla", "sail_pla_gdn_decode_step")


def supports_pla_decode(solution):
    """Feature probes have no QKV buffer to inspect."""
    target = resolve_kernel_override("attention", "gdn_decode_step", None) or solution
    return (
        target is None or target in _PLA_TARGETS
    ) and packed_gdn_decoder() is not None


def decode_view(inputs, state, *, solution, override):
    target = (
        resolve_kernel_override("attention", "gdn_decode_step", override) or solution
    )
    q, _, v = inputs[:3]
    # Packing costs more than one Triton launch in eager mode. Warm exactly
    # the shapes that will use PLA at graph capture.
    if target in _PLA_TARGETS or (
        target is None
        and q.is_cuda
        and q.shape[0] * v.shape[-2] > 3 * current_platform().sm_count
        and (is_warming_up() or torch.cuda.is_current_stream_capturing())
    ):
        return packed_pla_qkv(*inputs, *state)
    return None


def packed_pla_qkv(q, k, v, a, b, A_log, dt_bias, state, reads, writes):
    """Return a packed QKV view when PLA is installed and its ABI matches."""
    if packed_gdn_decoder() is None:
        return None
    from tokenspeed_kernel_ppu.ops.attention.gdn.packed_decode import (
        packed_pla_qkv as packed_view,
    )

    return packed_view(q, k, v, a, b, A_log, dt_bias, state, reads, writes)


@register_kernel(
    "attention",
    "gdn_decode_step",
    name="sail_pla_gdn_decode_step",
    solution="sail_pla",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    priority=Priority.PERFORMANT,
    availability=lambda: packed_gdn_decoder() is not None,
    traits={
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
        "problem_filter": frozenset(
            {lambda traits: traits.get("packed_pla_abi", False)}
        ),
        "head_dim": frozenset({128}),
        "value_head_dim": frozenset({128}),
        "state_dtype": frozenset({torch.bfloat16}),
        "strided_state": frozenset({False, True}),
        "strided_qkv": frozenset({False, True}),
        "padding_safe": frozenset({False, True}),
    },
)
def sail_pla_gdn_decode_step(
    q,
    k,
    v,
    *,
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
    # A named override bypasses platform and trait filters.
    if not current_platform().is_ppu:
        raise ValueError("SAIL PLA decode requires a PPU")
    from tokenspeed_kernel.ops.attention.gdn.triton import (
        _launch_fused_gdn_decode_update,
    )
    from tokenspeed_kernel_ppu.ops.attention.gdn.packed_decode import (
        _prepare_packed_decode,
    )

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
            initial_state_indices=reads,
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
        if is_warming_up():
            # Eager uses the unmasked Triton specialization. Compile it without
            # applying the recurrence a second time to the same live state.
            _launch_fused_gdn_decode_update(q, k, v, **recurrence, compile_only=True)
        return _launch_fused_gdn_decode_update(
            q, k, v, **recurrence, compile_only=False, completed_slots=slots
        )
