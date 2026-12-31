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

"""PPU GDN prefill and packed decode with SAIL PLA."""

import torch
from tokenspeed_kernel._triton import _IS_PPU
from tokenspeed_kernel.ops.attention.gdn import GdnChunkPrefillResult
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region

if _IS_PPU:
    from tokenspeed_kernel_ppu.ops.attention.gdn import pla


@register_kernel(
    "attention",
    "gdn_chunk_prefill",
    name="sail_pla_gdn_chunk_prefill",
    solution="sail_pla",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    priority=Priority.PERFORMANT,
    availability=lambda: _IS_PPU and pla.flashqla() is not None,
    features={"raw_gates"},
    traits={
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
        "problem_filter": frozenset(
            {lambda traits: _IS_PPU and pla.supports_prefill(traits)}
        ),
        "head_dim": frozenset({128}),
        "value_head_dim": frozenset({128}),
        "output_h": frozenset({False}),
        "qk_l2norm": frozenset({True}),
        "state_checkpoints": frozenset({False}),
    },
)
def sail_pla_gdn_chunk_prefill(q, k, v, **kwargs):
    out, state = pla.launch_chunk_prefill(
        q, k, v, workspace=persistent_workspace_region(), **kwargs
    )
    return GdnChunkPrefillResult(out=out, final_state=state)


def supports_pla_decode(solution):
    """Feature probes have no QKV buffer to inspect."""
    target = resolve_kernel_override("attention", "gdn_decode_step", None) or solution
    return (
        target in (None, "sail_pla", "sail_pla_gdn_decode_step")
        and pla.packed_gdn_decoder() is not None
    )


def decode_view(inputs, state, *, solution, override):
    target = (
        resolve_kernel_override("attention", "gdn_decode_step", override) or solution
    )
    return pla.decode_view(
        inputs,
        state,
        target=target,
        sm_count=current_platform().sm_count,
        warming=is_warming_up(),
    )


@register_kernel(
    "attention",
    "gdn_decode_step",
    name="sail_pla_gdn_decode_step",
    solution="sail_pla",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    priority=Priority.PERFORMANT,
    availability=lambda: _IS_PPU and pla.packed_gdn_decoder() is not None,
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
def sail_pla_gdn_decode_step(q, k, v, **kwargs):
    from tokenspeed_kernel.ops.attention.gdn.triton import (
        _launch_fused_gdn_decode_update,
    )

    return pla.launch_packed_decode(
        q,
        k,
        v,
        warming=is_warming_up(),
        triton_decode=_launch_fused_gdn_decode_update,
        **kwargs
    )
