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

"""T-HEAD BF16 and per-channel FP8 GEMMs."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import ScaleFormat, format_signatures
from tokenspeed_kernel.thirdparty.sail import available, fp8_channel_mm

_PPU_15 = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@register_kernel(
    "gemm",
    "mm",
    name="ppu_mm_fp8_channel",
    solution="ppu",
    capability=_PPU_15,
    signatures=format_signatures(
        ("a", "b"),
        "scaled-fp8",
        {torch.float8_e4m3fn},
        scale=ScaleFormat(storage_dtype=torch.float32, granularity="channel"),
    ),
    traits={
        "a_inner_stride_one": frozenset({True}),
        "a_contiguous": frozenset({True}),
        "b_inner_stride_one": frozenset({False}),
        "b_t_contiguous": frozenset({True}),
        "b_layout": frozenset({"KN"}),
        "out_dtype": frozenset({torch.bfloat16}),
        "out_contiguous": frozenset({True}),
        "has_alpha": frozenset({False}),
        "a_scales_per_row": frozenset({True}),
        "b_scales_per_channel": frozenset({True}),
    },
    features={"cuda_graph"},
    availability=available,
    priority=Priority.PERFORMANT,
)
def ppu_mm_fp8_channel(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None = None,
    block_size: list[int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply FP8 [M,K] by [K,N], with FP32 row/column dequant scales."""
    if alpha is not None or block_size is not None:
        raise ValueError("PPU per-channel FP8 GEMM takes no alpha or block_size")
    if out_dtype != torch.bfloat16:
        raise ValueError("PPU FP8 GEMM requires BF16 output")
    if not A.is_contiguous() or not B.t().is_contiguous():
        raise ValueError("PPU FP8 GEMM requires row-major A and column-major B")
    m, n = A.shape[0], B.shape[1]
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=A.device)
    elif out.shape != (m, n) or out.dtype != out_dtype or not out.is_contiguous():
        raise ValueError("PPU FP8 GEMM output must be contiguous BF16 [M,N]")
    if m == 0:
        return out
    return fp8_channel_mm(A, B.t(), A_scales.reshape(m, 1), B_scales.reshape(n, 1), out)


# (N, K) -> (last row count, K splits, stripe width). These are the
# vendor's reduction orders for small BF16 weights on PPU 1.5. Changing
# the order can perturb nearly tied router logits before top-k.
_SMALL_N_STRIPES = {
    (256, 2048): ((28, 16, 32), (32, 1, 256), (96, 3, 256), (128, 2, 256)),
    (512, 2560): ((14, 5, 128), (16, 1, 256), (32, 4, 256), (64, 2, 256)),
}


def _supports_small_n(m: int, n: int, k: int) -> bool:
    schedule = _SMALL_N_STRIPES.get((n, k))
    return schedule is not None and 2 <= m <= schedule[-1][0]


def warm_ppu_mm_bf16_small_n(weight: torch.Tensor) -> None:
    """Prepare all stripe schedules when startup only sees a large prefill."""
    if (
        not _PPU_15.satisfied_by(current_platform())
        or weight.dtype != torch.bfloat16
        or weight.is_cpu
        or not weight.is_contiguous()
        or weight.data_ptr() % 32
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    # Both operands are read-only and the weight already has enough rows.
    for rows, _, _ in _SMALL_N_STRIPES.get(weight.shape, ()):
        ppu_mm_bf16_small_n(weight[:rows], weight, None, None, torch.bfloat16)


@register_kernel(
    "gemm",
    "mm",
    name="ppu_mm_bf16_small_n",
    solution="ppu",
    capability=_PPU_15,
    signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
    traits={
        "mnk_problem_filter": frozenset({_supports_small_n}),
        "a_contiguous": frozenset({True}),
        "b_contiguous": frozenset({True}),
        "b_layout": frozenset({"NK"}),
        "has_alpha": frozenset({False}),
        "operands_aligned_32": frozenset({True}),
        "out_aligned_32": frozenset({True}),
        "out_contiguous": frozenset({True}),
        "out_dtype": frozenset({torch.bfloat16}),
    },
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
def ppu_mm_bf16_small_n(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None = None,
    block_size: list[int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project BF16 rows onto a small bank of BF16 weights, rounding once."""
    from tokenspeed_kernel.ops.gemm._ppu.striped import (
        _reduce_stripes,
        _striped_bf16_mm,
    )

    if (
        A_scales is not None
        or B_scales is not None
        or alpha is not None
        or block_size is not None
    ):
        raise ValueError("PPU BF16 GEMM takes no scales, alpha or block_size")

    m, k = A.shape
    n, weight_k = B.shape
    if k != weight_k or not _supports_small_n(m, n, k):
        raise ValueError(f"Unsupported small-N GEMM shapes {A.shape} and {B.shape}")
    if not A.dtype == B.dtype == out_dtype == torch.bfloat16:
        raise ValueError("Small-N GEMM requires BF16 input, weight and output")
    if not (
        A.is_contiguous() and B.is_contiguous() and (out is None or out.is_contiguous())
    ):
        raise ValueError("Small-N GEMM requires contiguous operands and output")
    for limit, splits, stripe in _SMALL_N_STRIPES[n, k]:
        if m <= limit:
            break
    if splits == 1:
        bm, bn, bk, warps = 16, 16, 256, 2
    elif stripe == 32:
        bm, bn, bk, warps = 16, 64, 32, 4
    else:
        bm, bn, bk, warps = 32, 32, 128, 4
    if out is None:
        out = A.new_empty((m, n), dtype=out_dtype)
    partial = out if splits == 1 else A.new_empty((splits, m, n), dtype=torch.float32)
    _striped_bf16_mm[(triton.cdiv(m, bm), n // bn, splits)](
        A,
        B,
        partial,
        m,
        k,
        n,
        splits,
        bm,
        bn,
        bk,
        stripe,
        num_warps=warps,
        num_stages=4,
    )
    if splits > 1:
        _reduce_stripes[(m * n // 128,)](partial, out, m, n, splits, num_warps=4)
    return out
