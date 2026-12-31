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

"""TP8 expert sharding, packed weights and workspace geometry."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import torch
from tokenspeed_kernel_ppu.ops.monokernel.packing import _pack_mx_scales, pack_matrix


class PackedExperts(NamedTuple):
    """Gluon operands for shared and routed expert projections."""

    router: torch.Tensor
    shared_gate: torch.Tensor
    shared_up: torch.Tensor
    shared_up_scale: torch.Tensor
    shared_down: torch.Tensor
    shared_down_scale: torch.Tensor
    gate_up: torch.Tensor
    gate_up_scales: torch.Tensor
    down: torch.Tensor
    down_scales: torch.Tensor


@dataclass(frozen=True)
class _TP8Experts:
    """Unpacked TP-local expert weights, validated before packing."""

    router: torch.Tensor
    shared_gate: torch.Tensor
    shared_up: torch.Tensor
    shared_up_scale: torch.Tensor
    shared_down: torch.Tensor
    shared_down_scale: torch.Tensor
    gate_up: torch.Tensor
    gate_up_scales: torch.Tensor
    down: torch.Tensor
    down_scales: torch.Tensor

    def __post_init__(self):
        for name, tensor, shape, dtype in self._specs():
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.device != self.gate_up.device
            ):
                raise ValueError(
                    f"{name} requires contiguous {dtype} {shape} on the expert device"
                )

    def pack(self) -> PackedExperts:
        """Return the ten kernel operands in lane order, with adjacent E8M0 pairs.

        Pack once when loading a layer and retain only the result for decode.
        """
        return PackedExperts(
            pack_matrix(self.router),
            self.shared_gate,
            pack_matrix(self.shared_up.view(torch.uint8)),
            self.shared_up_scale,
            pack_matrix(self.shared_down.view(torch.uint8)),
            self.shared_down_scale,
            *self._pack_gate_up(),
            pack_matrix(self.down.flatten(0, 1)),
            _pack_mx_scales(self.down_scales),
        )


@dataclass(frozen=True)
class TP8Experts2048(_TP8Experts):
    """One TP rank's 64 consecutive channels from each of 256 experts.

    Both projections pack E2M1 in K order, low nibble first. Scales are raw
    E8M0 bytes per group of 32. Gate rows precede up rows within each expert.
    """

    @classmethod
    def from_checkpoint(
        cls, tensors: Mapping[str, torch.Tensor], rank: int, device: torch.device
    ) -> "TP8Experts2048":
        """Shard a layer's unshuffled Qwen4 MXFP4-FP8 tensors, keyed relative to mlp."""
        if not 0 <= rank < 8:
            raise ValueError("TP8 rank must be in [0, 8)")
        if tensors["gate.weight"].shape != (256, 2048):
            raise ValueError("Qwen4-35B-A3B requires a [256, 2048] router")
        if "experts.0.gate_proj.weight" not in tensors or tensors[
            "experts.0.gate_proj.weight"
        ].shape != (512, 1024):
            raise ValueError("Expected separate MXFP4 experts with 512 channels")
        channels = slice(rank * 64, (rank + 1) * 64)

        def projection(prefix: str, suffix: str) -> torch.Tensor:
            return torch.cat(
                [
                    tensors[f"{prefix}.{part}_proj.{suffix}"][channels]
                    for part in ("gate", "up")
                ]
            )

        def expert_up(suffix: str) -> torch.Tensor:
            return torch.stack(
                [projection(f"experts.{e}", suffix) for e in range(256)]
            ).to(device)

        def expert_down(suffix: str, width: int) -> torch.Tensor:
            # 64 input channels are 32 packed bytes and two scale groups.
            columns = slice(rank * width, (rank + 1) * width)
            return torch.stack(
                [
                    tensors[f"experts.{e}.down_proj.{suffix}"][:, columns]
                    for e in range(256)
                ]
            ).to(device)

        return cls(
            router=tensors["gate.weight"].to(device),
            shared_gate=tensors["shared_expert_gate.weight"].squeeze(0).to(device),
            shared_up=projection("shared_expert", "weight").to(device),
            shared_up_scale=projection("shared_expert", "weight_scale")
            .squeeze(1)
            .to(device),
            shared_down=tensors["shared_expert.down_proj.weight"][:, channels]
            .contiguous()
            .to(device),
            shared_down_scale=tensors["shared_expert.down_proj.weight_scale"]
            .squeeze(1)
            .to(device),
            gate_up=expert_up("weight"),
            gate_up_scales=expert_up("weight_scale"),
            down=expert_down("weight", 32),
            down_scales=expert_down("weight_scale", 2),
        )

    def _specs(self):
        return (
            ("router", self.router, (256, 2048), torch.bfloat16),
            ("shared_gate", self.shared_gate, (2048,), torch.bfloat16),
            ("shared_up", self.shared_up, (128, 2048), torch.float8_e4m3fn),
            ("shared_up_scale", self.shared_up_scale, (128,), torch.float32),
            ("shared_down", self.shared_down, (2048, 64), torch.float8_e4m3fn),
            ("shared_down_scale", self.shared_down_scale, (2048,), torch.float32),
            ("gate_up", self.gate_up, (256, 128, 1024), torch.uint8),
            ("gate_up_scales", self.gate_up_scales, (256, 128, 64), torch.uint8),
            ("down", self.down, (256, 2048, 32), torch.uint8),
            ("down_scales", self.down_scales, (256, 2048, 2), torch.uint8),
        )

    def _pack_gate_up(self):
        return (
            pack_matrix(self.gate_up.flatten(0, 1)),
            _pack_mx_scales(self.gate_up_scales),
        )


class _TP8Workspace:
    """Scratch for serial MoE calls on one stream, including graph replay."""

    def __init__(self, device, rows, *, hidden, routes, splits, cols, mid, parts):
        self.counter = torch.zeros(64, dtype=torch.int32, device=device)
        self.proj = torch.empty(
            (splits, rows, cols), dtype=torch.float32, device=device
        )
        self.x8 = torch.empty((rows, hidden), dtype=torch.uint8, device=device)
        self.xscale = torch.empty(rows, dtype=torch.float32, device=device)
        self.mid = torch.empty((rows, mid), dtype=torch.uint8, device=device)
        self.midscale = torch.empty(rows, dtype=torch.float32, device=device)
        self.gate = torch.empty(rows, dtype=torch.float32, device=device)
        self.ids = torch.empty((rows, routes), dtype=torch.int32, device=device)
        self.probs = torch.empty((rows, routes), dtype=torch.float32, device=device)
        self.packed = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
        self.scales = torch.empty(
            (rows, hidden // 32), dtype=torch.uint8, device=device
        )
        self.parts = torch.empty(parts, dtype=torch.float32, device=device)
        self.blocks = 132


class TP8Workspace2048(_TP8Workspace):
    def __init__(self, device: torch.device, max_rows: int = 4) -> None:
        if max_rows not in (4, 16):
            raise ValueError("TP8 workspace supports four-row or sixteen-row verify")
        super().__init__(
            device,
            max_rows,
            hidden=2048,
            routes=8,
            splits=16,
            cols=384,
            mid=64,
            parts=(max_rows, 8, 2, 128),
        )


def _pack_gate_up_2560(weight, scales):
    """Interleave 8 gate and 8 up columns per warp during the existing pack."""
    experts, columns, k = weight.shape
    groups = scales.shape[-1]
    # The checkpoint shard holds [gate0..31, up0..31]. Group the warp
    # dimension before the gate/up axis in both packed tensors.
    packed = (
        weight.view(experts * (columns // 64), 2, 4, 8, k // 32, 2, 4, 4)
        .permute(0, 4, 2, 3, 6, 1, 5, 7)
        .contiguous()
    )
    packed_scales = (
        scales.view(experts, columns // 64, 2, 4, 8, groups // 2, 2)
        .permute(0, 1, 3, 5, 4, 2, 6)
        .contiguous()
        .view(experts, columns // 16, groups // 2, 8, 4)
    )
    return packed, packed_scales


@dataclass(frozen=True)
class TP8Experts2560(_TP8Experts):
    """A TP rank owns whole 32-channel MXFP4 groups without requantization."""

    @classmethod
    def from_checkpoint(
        cls, tensors: Mapping[str, torch.Tensor], rank: int, device: torch.device
    ) -> "TP8Experts2560":
        """Shard one layer using keys relative to mlp, before any native repack."""
        if not 0 <= rank < 8:
            raise ValueError("TP8 rank must be in [0, 8)")
        if tensors["gate.weight"].shape != (512, 2560):
            raise ValueError("Qwen3.8 Flash Next requires a [512, 2560] router")
        if tensors["experts.0.gate_proj.weight"].shape != (640, 1280):
            raise ValueError("Expected separate MXFP4 experts with 640 channels")
        channels = slice(rank * 80, (rank + 1) * 80)

        def shared_up(suffix):
            return torch.cat(
                [
                    tensors[f"shared_expert.{part}_proj.{suffix}"][channels]
                    for part in ("gate", "up")
                ]
            )

        # A rank gets two or three whole groups per expert, never half a
        # group. Rotating the slot avoids assigning the third group to the
        # same ranks in every layer. Each output tile pairs 32 gate rows
        # with the corresponding 32 up rows.
        def routed(suffix, stride, pad):
            tmpl = tensors[f"experts.0.gate_proj.{suffix}"]
            gu = tmpl.new_empty((512, 3, 2, 32, 80 * stride))
            down = tmpl.new_empty((512, 2560, 4 * stride))
            for e in range(512):
                slot = (rank + e) % 8
                start = slot * 20 // 8
                end = (slot + 1) * 20 // 8
                n = end - start
                for i, part in enumerate(("gate", "up")):
                    src = tensors[f"experts.{e}.{part}_proj.{suffix}"]
                    shard = src[start * 32 : end * 32]
                    gu[e, :n, i].copy_(shard.reshape(n, 32, 80 * stride))
                gu[e, n:].fill_(pad)
                src = tensors[f"experts.{e}.down_proj.{suffix}"]
                down[e, :, : n * stride].copy_(src[:, start * stride : end * stride])
                down[e, :, n * stride :].fill_(pad)
            return gu.view(512, 192, 80 * stride).to(device), down.to(device)

        gate_up, down = routed("weight", 16, 0)
        gate_up_scales, down_scales = routed("weight_scale", 1, 127)
        shared = shared_up("weight")
        padded_up = shared.new_zeros((192, 2560))
        padded_up[:160].copy_(shared)
        padded_down = shared.new_zeros((2560, 96))
        padded_down[:, :80].copy_(
            tensors["shared_expert.down_proj.weight"][:, channels]
        )
        return cls(
            router=tensors["gate.weight"].to(device),
            shared_gate=tensors["shared_expert_gate.weight"].squeeze(0).to(device),
            shared_up=padded_up.to(device),
            shared_up_scale=shared_up("weight_scale").squeeze(1).to(device),
            shared_down=padded_down.to(device),
            shared_down_scale=tensors["shared_expert.down_proj.weight_scale"]
            .squeeze(1)
            .to(device),
            gate_up=gate_up,
            gate_up_scales=gate_up_scales,
            down=down,
            down_scales=down_scales,
        )

    def _specs(self):
        return (
            ("router", self.router, (512, 2560), torch.bfloat16),
            ("shared_gate", self.shared_gate, (2560,), torch.bfloat16),
            ("shared_up", self.shared_up, (192, 2560), torch.float8_e4m3fn),
            ("shared_up_scale", self.shared_up_scale, (160,), torch.float32),
            ("shared_down", self.shared_down, (2560, 96), torch.float8_e4m3fn),
            ("shared_down_scale", self.shared_down_scale, (2560,), torch.float32),
            ("gate_up", self.gate_up, (512, 192, 1280), torch.uint8),
            ("gate_up_scales", self.gate_up_scales, (512, 192, 80), torch.uint8),
            ("down", self.down, (512, 2560, 64), torch.uint8),
            ("down_scales", self.down_scales, (512, 2560, 4), torch.uint8),
        )

    def _pack_gate_up(self):
        return _pack_gate_up_2560(self.gate_up, self.gate_up_scales)


def pack_draft_experts_2560(w, rank, device):
    """Return the BF16 MTP router, paired gate/up and routed + shared down."""
    if not 0 <= rank < 8:
        raise ValueError("TP8 rank must be in [0, 8)")
    channels = slice(rank * 80, (rank + 1) * 80)
    gate_up = w["mlp.experts.gate_up_proj"]
    down = w["mlp.experts.down_proj"]
    if (
        gate_up.shape != (512, 1280, 2560)
        or down.shape != (512, 2560, 640)
        or gate_up.dtype != torch.bfloat16
        or down.dtype != torch.bfloat16
    ):
        raise ValueError("Expected Qwen3.8 Flash Next BF16 draft experts")

    # Router + 80 shared gate + 80 shared up + one shared gate multiplier.
    router = torch.cat(
        [
            w["mlp.gate.weight"],
            w["mlp.shared_expert.gate_proj.weight"][channels],
            w["mlp.shared_expert.up_proj.weight"][channels],
            w["mlp.shared_expert_gate.weight"],
            gate_up.new_zeros((31, 2560)),
        ]
    )
    up = gate_up.new_empty((512, 192, 2560), device=device)
    up[:, :160].view(512, 2, 80, 2560).copy_(
        gate_up.view(512, 2, 640, 2560)[:, :, channels]
    )
    up[:, 160:].zero_()
    d = down.new_empty((513, 2560, 80), device=device)
    d[:-1].copy_(down[:, :, channels])
    d[-1].copy_(w["mlp.shared_expert.down_proj.weight"][:, channels])
    return (
        pack_matrix(router.to(device)),
        pack_matrix(up.view(-1, 2560)),
        pack_matrix(d.view(-1, 80)),
    )


class TP8Workspace2560(_TP8Workspace):
    def __init__(self, device: torch.device, max_rows: int = 4) -> None:
        if max_rows not in (4, 6, 16):
            raise ValueError("TP8 workspace supports 4-, 6- or 16-row verify")
        # Four live BF16 branches each retain 10 routes × 8 partial tiles.
        super().__init__(
            device,
            max_rows,
            hidden=2560,
            routes=10,
            splits=10,
            cols=704,
            mid=96,
            parts=(4, 10, 8, 192),
        )


def pack_draft_experts_2048(w, rank, device):
    up = (
        w["mlp.experts.gate_up_proj"]
        .view(256, 2, 512, 2048)
        .chunk(8, 2)[rank]
        .contiguous()
    )
    down = w["mlp.experts.down_proj"].chunk(8, 2)[rank].contiguous()
    router = torch.cat(
        [
            w["mlp.gate.weight"],
            w["mlp.shared_expert.gate_proj.weight"].chunk(8)[rank],
            w["mlp.shared_expert.up_proj.weight"].chunk(8)[rank],
            w["mlp.shared_expert_gate.weight"],
            torch.zeros(63, 2048, dtype=torch.bfloat16, device=up.device),
        ]
    )
    return (
        pack_matrix(router.to(device)),
        pack_matrix(up.reshape(-1, 2048).to(device)),
        pack_matrix(
            torch.cat(
                [
                    down,
                    w["mlp.shared_expert.down_proj.weight"]
                    .chunk(8, 1)[rank]
                    .unsqueeze(0),
                ]
            )
            .view(-1, 64)
            .to(device)
        ),
    )
