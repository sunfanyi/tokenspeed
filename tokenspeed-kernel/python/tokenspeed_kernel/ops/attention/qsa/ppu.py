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

"""PPU FlashAttention adapter for direct-slot QSA."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.sail_attention import available, qsa_attention


@triton.jit(
    do_not_specialize=["width", "stride_row", "stride_column", "cache_slots"],
    do_not_specialize_on_alignment=[
        "width",
        "stride_row",
        "stride_column",
        "cache_slots",
    ],
)
def _compact_slots_kernel(
    selected,
    slots,
    counts,
    width,
    stride_row,
    stride_column,
    cache_slots,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    indices = tl.load(
        selected + row * stride_row + columns.to(tl.int64) * stride_column,
        columns < width,
        other=-1,
    )
    valid = (columns < width) & (indices > 0) & (indices < cache_slots)
    destination = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(slots + row * width + destination, indices.to(tl.int32), valid)
    tl.store(counts + row, tl.sum(valid.to(tl.int32)))


_COMMON_TRAITS = {
    "head_dim": frozenset({256}),
    "value_head_dim": frozenset({256}),
    "equal_head_dims": frozenset({True}),
    "q_heads_per_kv": frozenset(range(1, 33)),
    "scalar_scales": frozenset({True}),
    "kv_aligned_16": frozenset({True}),
}
_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_fp8",
    solution="ppu",
    capability=_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(torch.float8_e4m3fn),
                v_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
        }
    ),
    traits=_COMMON_TRAITS,
    availability=available,
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_bf16",
    solution="ppu",
    capability=_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(torch.bfloat16),
                v_cache=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    traits={**_COMMON_TRAITS, "unscaled_kv": frozenset({True})},
    availability=available,
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
def ppu_flash_attention_qsa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    metadata_capacity_rows: int | None,
    k_scale: float | None,
    v_scale: float | None,
) -> torch.Tensor:
    """Run SDK QSA on independent query rows, including compact MTP rows.

    Non-positive selected slots are padding. FP8 K/V use scalar descales and
    also round Q to E4M3FN with unit scale before native attention.
    """
    del max_seqlen_q, metadata_capacity_rows
    if selected_slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("PPU QSA slots must be int32 or int64")
    rows, width = selected_slots.shape
    if rows == 0 or width == 0:
        return torch.zeros_like(q)
    slots = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    counts = torch.empty(rows, device=q.device, dtype=torch.int32)
    _compact_slots_kernel[(rows,)](
        selected_slots,
        slots,
        counts,
        width,
        selected_slots.stride(0),
        selected_slots.stride(1),
        k_cache.shape[0],
        BLOCK=triton.next_power_of_2(width),
        num_warps=4,
    )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
