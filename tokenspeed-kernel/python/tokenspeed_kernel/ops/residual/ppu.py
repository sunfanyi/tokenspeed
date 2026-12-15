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

"""PPU BF16 hyperconnection mix."""

from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel.ops._ppu_native import load_hgcc
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty import sail

_PPU_HC_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@cache
def _load_fused_hc():
    return load_hgcc(Path(__file__).with_name("_ppu") / "fused_hc.cu", "tokenspeed_hc_")


def _down_projection(normalized: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Split-K can change BF16 rounding. Use DeepGEMM only for packed
    # projections where the reference linear layer reduces K in order.
    if (
        normalized.shape[0] >= 4096
        and weight.shape in ((264, 8192), (328, 10240))
        and weight.data_ptr() % 16 == 0
        and sail.available()
    ):
        return sail.bf16_mm(normalized, weight)
    return torch.nn.functional.linear(normalized, weight)


@register_kernel(
    "residual",
    "hyperconnection_mix",
    name="ppu_fused_gated_residual_mix",
    solution="ppu",
    capability=_PPU_HC_CAPABILITY,
    signatures=format_signatures(
        ("normalized", "projection_weight", "up_weight"), "dense", {torch.bfloat16}
    ),
    traits={
        "hc_count": frozenset({4}),
        "ppu_hc_supported": frozenset({True}),
        "contiguous": frozenset({True}),
    },
    priority=Priority.SPECIALIZED,
)
def ppu_fused_gated_residual_mix(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
    weights_independent: bool,
    packed_up_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from tokenspeed_kernel.ops.residual.triton import _launch_projection_epilogue

    native = _load_fused_hc()
    rows = normalized.shape[0]
    with torch.cuda.device(normalized.device):
        # The packed 8192-wide GEMM changes its split-K order at 25 and 28 rows.
        ordered_shape = (
            (2 <= rows <= 24 or 28 <= rows <= 64)
            and (hidden_size, lowrank, projection_rows) == (2048, 256, 260)
            and projection_weight.shape == (264, 8192)
        ) or (
            2 <= rows <= 16
            and (hidden_size, lowrank) == (2560, 320)
            and projection_rows in (320, 324)
            and projection_weight.shape in ((320, 10240), (328, 10240))
        )
        if (
            ordered_shape
            and (normalized.data_ptr() | projection_weight.data_ptr()) % 16 == 0
        ):
            from tokenspeed_kernel.ops.residual._ppu.ordered_projection import (
                ordered_projection,
            )

            activated, inject = ordered_projection(
                normalized,
                projection_weight,
                lowrank,
                hc_count,
                projection_rows,
                projection_scale,
            )
        else:
            projected = _down_projection(normalized, projection_weight)
            activated, inject = _launch_projection_epilogue(
                projected[:, :projection_rows], lowrank, hc_count, projection_scale
            )
        mixed = normalized.new_empty((rows, hidden_size))
        # These multirow up GEMMs accumulate K tiles in the same order as the fused kernel.
        # Other layouts can select split-K, and a one-row input selects GEMV.
        if (
            rows > 1
            and (hidden_size, lowrank) in ((2048, 256), (2560, 320))
            and up_weight.data_ptr() % 16 == 0
        ):
            native.fused_hc_up(activated, normalized, up_weight, mixed)
        else:
            gates = torch.nn.functional.linear(activated, up_weight)
            native.hc_mix_gates(gates, normalized, mixed)
    return mixed, inject
