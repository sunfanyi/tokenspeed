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

"""Weight packing for the Qwen TP8 projection kernels."""

import torch
from tokenspeed_kernel_ppu.ops.monokernel.layout import QwenLayout


def pack_matrix(a):
    """Pack 64-column tiles with 32 bytes of BF16, E4M3 or MXFP4 per K step."""
    n, k = a.shape
    if (
        a.dtype not in (torch.uint8, torch.bfloat16)
        or n % 64
        or k % (32 // a.element_size())
    ):
        raise ValueError(
            "Expected BF16 or packed bytes with N divisible by 64 and K a multiple of 32 bytes"
        )
    size = 4 // a.element_size()
    return (
        a.reshape(n // 64, 4, 2, 8, k // (8 * size), 2, 4, size)
        .permute(0, 4, 1, 3, 6, 2, 5, 7)
        .contiguous()
    )


def _pack_mx_scales(scales: torch.Tensor) -> torch.Tensor:
    """Group E8M0 bytes by 16-column output tile, K step and lane."""
    experts, columns, groups = scales.shape
    # Each lane uses columns i and i + 8, with two consecutive groups per column.
    return (
        scales.view(experts, columns // 16, 2, 8, groups // 2, 2)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(experts, columns // 16, groups // 2, 8, 4)
    )


def pack_hc(weights, prefix, device, inject, layout: QwenLayout):
    def get(key):
        return weights[prefix + key + ".weight"]

    down = get("input_mix_weight_down")
    rank, channels = layout.hc_rank, layout.hidden * 4
    if down.shape != (rank, channels):
        raise ValueError(f"Expected HC down weights [{rank}, {channels}]")
    # Pad the four injection weights to a full 16-channel tile.
    low = torch.zeros((rank + 16, channels), dtype=torch.bfloat16, device=device)
    low[:rank].copy_(down)
    if inject:
        low[rank : rank + 4].copy_(get("block_inject_weight"))
    # GatedResidualSimple scales both projections by 1 / hc_count.
    # Folding the power-of-two factor into the private BF16 buffer is exact.
    low.mul_(0.25)
    tiles, steps = rank // 16 + 1, channels // 256
    # Pack adjacent groups of four warps in the order consumed by _hc_down.
    packed_down = (
        low.view(tiles, 2, 8, steps, 16, 2, 4, 2)
        .permute(4, 0, 3, 2, 6, 1, 5, 7)
        .reshape(tiles * 4, 4, steps, 256)
        .transpose(1, 2)
        .contiguous()
    )
    # An MMA lane owns columns 0, 1, 8 and 9 relative to its column pair.
    # Map those four outputs to the four streams of one hidden channel.
    return (
        get("hc_norm").to(device),
        packed_down,
        pack_matrix(
            get("input_mix_weight_up")
            .to(device)
            .view(2, 2, channels // 64, 4, 4, rank)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(channels, rank)
        ),
    )


def pack_linear(w, rank, device, layout: QwenLayout):
    def get(name):
        return w["linear_attn." + name]

    def shard(a):
        return a.chunk(8)[rank]

    def qkv(t):
        return [shard(a) for a in t.split((2048, 2048, 8 * layout.value_channels))]

    def qkvz(suffix):
        return torch.cat(
            [*qkv(get("in_proj_qkv." + suffix)), shard(get("in_proj_z." + suffix))]
        ).to(device)

    return (
        pack_matrix(qkvz("weight").view(torch.uint8)),
        qkvz("weight_scale").flatten(),
        pack_matrix(
            get("out_proj.weight")
            .chunk(8, 1)[rank]
            .contiguous()
            .to(device)
            .view(torch.uint8)
        ),
        get("out_proj.weight_scale").flatten().to(device),
        torch.cat([shard(get("in_proj_" + k + ".weight")) for k in ("b", "a")]).to(
            device
        ),
        torch.cat(qkv(get("conv1d.weight"))).to(device).float(),
        get("norm.weight").to(device),
        shard(get("A_log")).to(device).float(),
        shard(get("dt_bias")).to(device).float(),
    )


def pack_attention(w, rank, device, layout: QwenLayout, *, draft):
    """Pack local query/gate pairs and one replicated KV head per TP8 rank."""
    if not 0 <= rank < 8:
        raise ValueError("TP8 rank must be in [0, 8)")

    def get(key):
        return w["self_attn." + key].to(device)

    def qkv(suffix):
        q, k, v = [w["self_attn." + key + "_proj." + suffix] for key in ("q", "k", "v")]
        return torch.cat(
            (q.chunk(8)[rank], k.chunk(2)[rank // 4], v.chunk(2)[rank // 4])
        ).to(device)

    a = qkv("weight")
    o = w["self_attn.o_proj.weight"].chunk(8, 1)[rank].contiguous().to(device)
    index = get("indexer.index_qk_proj.weight")
    width = layout.hidden
    query = layout.query_heads * 256
    if (
        a.shape != (2 * query + 2 * 256, width)
        or o.shape != (width, query)
        or index.shape != (640, width)
        or index.dtype != torch.bfloat16
        or a.dtype != o.dtype
        or (draft and a.dtype != torch.bfloat16)
        or (not draft and a.dtype not in (torch.float8_e4m3fn, torch.uint8))
    ):
        raise ValueError("Expected Qwen TP8 QSA projections with BF16 index weights")
    return (
        pack_matrix(a if draft else a.view(torch.uint8)),
        None if draft else qkv("weight_scale").flatten(),
        pack_matrix(o if draft else o.view(torch.uint8)),
        None if draft else get("o_proj.weight_scale").flatten(),
        pack_matrix(index),
        get("q_norm.weight"),
        get("k_norm.weight"),
        get("indexer.q_layernorm.weight"),
        get("indexer.k_layernorm.weight"),
    )


def pack_target(w, rank, device, layout: QwenLayout, experts_type):
    """Pack one TP8 target layer using tensor names relative to layers.<index>."""
    experts = experts_type.from_checkpoint(
        {k[4:]: v for k, v in w.items() if k.startswith("mlp.")}, rank, device
    )
    hc = tuple(
        pack_hc(w, part + "_hyper_connection.", device, True, layout)
        for part in ("attn", "mlp")
    )
    if "linear_attn.A_log" in w:
        attn = pack_linear(w, rank, device, layout)
    else:
        attn = pack_attention(w, rank, device, layout, draft=False)
    return hc, attn, experts.pack()


def pack_draft(tensors, rank, device, layout: QwenLayout, pack_experts):
    """Pack the BF16 NextN layer using tensor names relative to mtp."""
    if not 0 <= rank < 8:
        raise ValueError("TP8 rank must be in [0, 8)")
    w = {
        k.removeprefix("layers.0."): v
        for k, v in tensors.items()
        if k.startswith("layers.0.")
    }
    hc = tuple(
        pack_hc(w, part + "_hyper_connection.", device, True, layout)
        for part in ("attn", "mlp")
    )
    attn = pack_attention(w, rank, device, layout, draft=True)
    experts = pack_experts(w, rank, device)
    d = tuple(
        tensors[name + ".weight"].to(device)
        for name in (
            "pre_fc_norm_embedding",
            "pre_fc_norm_hidden",
            "fc_embedding",
            "fc_hidden",
        )
    )
    return (
        hc,
        attn,
        experts,
        (
            *d[:2],
            pack_matrix(d[2]),
            pack_matrix(d[3]),
            pack_hc(tensors, "hyper_connection_mixer.", device, False, layout),
        ),
    )
