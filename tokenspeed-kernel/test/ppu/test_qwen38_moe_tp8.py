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

"""Single-PPU numerical references for the Qwen3.8 TP8 monokernel."""

from collections import namedtuple

import pytest
import torch
import torch.nn.functional as F

_ON_PPU = torch.cuda.is_available() and torch.cuda.get_device_name().startswith("ZW")
pytestmark = pytest.mark.skipif(not _ON_PPU, reason="Needs a PPU with MXFP4 MMA")

if _ON_PPU:
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.epilogue import (
        draft_moe_2560 as draft_moe,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Experts2560 as TP8Experts,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        pack_draft_experts_2560 as pack_draft_experts,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.moe import (
        tree_moe_tp8_2560 as tree_moe_tp8,
    )

    @gluon.jit
    def verify(c, x, w, s, out, rank, rows: gl.constexpr):
        tree_moe_tp8(x, w, s, out, c, rank, R=rows)

    @gluon.jit
    def verify_block(c, x, w, s, out, rank):
        tree_moe_tp8(x, w, s, out, c, rank, R=6, block_hc=True)

    @gluon.jit
    def draft(c, t, w, s, rows: gl.constexpr):
        draft_moe(c, t, w, s, rows)


def _workspace():
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2560 as TP8Workspace,
    )

    ws = TP8Workspace("cuda", 16)
    fields = [
        "ids",
        "probs",
        "packed",
        "scales",
        "parts",
        "proj",
        "x8",
        "xscale",
        "mid",
        "midscale",
        "gate",
    ]
    scratch = namedtuple("MoEScratch", fields)(*(getattr(ws, f) for f in fields))
    return ws.counter, scratch


def _launch(kernel, grid, *args):
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    kernel[(grid,)](
        *args, num_warps=4, launch_cooperative_grid=True, extern_libs=SYNC_LIBS
    )


def _routing(x, router):
    logits = (x.float()[:, None, :] * router.float()).sum(-1).bfloat16().float()
    values, ids = torch.sort(logits, dim=-1, descending=True, stable=True)
    return ids[:, :10], values[:, :10].softmax(-1)


def _values(device):
    return torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)


def _unpack(packed, scales):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    signed = _values(packed.device)[(codes & 7).long()] * torch.where(
        codes < 8, 1.0, -1.0
    )
    return signed * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


def _round_mx(x):
    groups = x.float().unflatten(-1, (-1, 32))
    maximum = groups.abs().amax(-1, keepdim=True).clamp_min(1.0e-10)
    scale = torch.exp2(torch.ceil(torch.log2(maximum / 6.0)))
    levels = _values(x.device)
    # The first minimum wins, so list the even mantissas first at exact ties.
    ordered = torch.cat((levels[::2], levels[1::2]))
    idx = ((groups.abs() / scale).unsqueeze(-1) - ordered).abs().argmin(-1)
    return (ordered[idx] * groups.sign() * scale).flatten(-2)


def _fp8_linear(x, w, scale):
    peak = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
    q = (x.float() * (448.0 / peak)).to(torch.float8_e4m3fn).float()
    return (q[:, None, :] * w.float()).sum(-1) * (peak / 448.0) * scale


def _target_reference(x, w, s):
    from tokenspeed_kernel.thirdparty.sail import fp8_channel_mm

    ids, probs = _routing(x, w.router)
    torch.testing.assert_close(s.ids.long(), ids)
    torch.testing.assert_close(s.probs, probs)
    gu = _fp8_linear(x, w.shared_up[:160], w.shared_up_scale).bfloat16().float()
    gate, up = gu.chunk(2, -1)
    mid = F.pad((F.silu(gate) * up).bfloat16().float(), (0, 16))
    peak = mid.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    q = (mid * (448.0 / peak)).to(torch.float8_e4m3fn)
    shared_gate = (x.float() * w.shared_gate.float()).sum(-1).sigmoid()
    torch.testing.assert_close(s.mid, q.view(torch.uint8))
    torch.testing.assert_close(s.midscale[:, None], peak / 448.0, atol=0, rtol=2e-7)
    torch.testing.assert_close(s.gate, shared_gate)
    # Match the production FP8 MMA accumulation, including the final
    # 16 padded channels. Scalar FP32 dot products round differently.
    shared = fp8_channel_mm(
        q,
        w.shared_down,
        s.midscale[:, None],
        w.shared_down_scale[:, None],
        torch.empty_like(x),
    ).float()
    # Decode exactly what gate/up left for the subsequent down step.
    buf = s.parts.view(torch.uint8).flatten()
    n = ids.numel()
    packed = buf[: n * 64].view(16, 10, 64)
    scales = buf[n * 64 : n * 68].view(16, 10, 4)
    decoded = _unpack(packed, scales)
    rows = []
    for row, experts in enumerate(ids):
        gu = _unpack(w.gate_up[experts], w.gate_up_scales[experts])
        down = _unpack(w.down[experts], w.down_scales[experts])
        proj = (gu * _round_mx(x[row])).sum(-1).bfloat16().float()
        gate, up = proj.view(10, 3, 2, 32).unbind(2)
        act = (F.silu(gate) * up).reshape(10, 96)
        activated = F.pad(_round_mx(act), (0, 32))
        torch.testing.assert_close(decoded[row], activated, atol=0, rtol=0)
        result = (down * activated[:, None, :]).sum(-1).bfloat16().float()
        routed = torch.zeros_like(result[0])
        for slot in range(10):
            # Separate FP32 multiply and add. The difference from addcmul
            # is visible when ten equal scores each receive weight 0.1.
            routed = routed + result[slot] * s.probs[row, slot]
        rows.append(routed.bfloat16().float())
    out = torch.stack(rows) + shared * s.gate[:, None]
    return out.bfloat16().float()


def test_target_tp8():
    c, s = _workspace()
    gen = torch.Generator(device="cuda").manual_seed(239)

    def data(lo, hi, *shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, generator=gen, device="cuda"
        )

    def dense(*shape):
        return torch.randint(-8, 9, shape, generator=gen, device="cuda").bfloat16()

    # Odd rank. Even experts have three groups and odd experts have two.
    rank = 7
    w = TP8Experts(
        dense(512, 2560) / 256,
        dense(2560) / 256,
        dense(192, 2560).to(torch.float8_e4m3fn),
        torch.full((160,), 1 / 256, device="cuda"),
        dense(2560, 96).to(torch.float8_e4m3fn),
        torch.full((2560,), 1 / 256, device="cuda"),
        data(0, 256, 512, 192, 1280),
        data(118, 121, 512, 192, 80),
        data(0, 256, 512, 2560, 64),
        data(120, 123, 512, 2560, 4),
    )
    w.gate_up[1::2, 128:].zero_()
    w.down[1::2, :, 32:].zero_()
    w.down[:, :, 48:].zero_()
    # Match the unit E8M0 padding used by TP8Experts.from_checkpoint.
    w.down_scales[1::2, :, 2:].fill_(127)
    w.down_scales[:, :, 3:].fill_(127)
    x = dense(16, 2560) / 8
    w.router[:12].copy_(x[0].expand(12, -1))
    w.router[-1].copy_(x[8])
    x[-1].zero_()
    packed = w.pack()
    out = torch.empty_like(x, dtype=torch.float32)
    _launch(verify, 132, c, x, packed, s, out, rank, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(verify, 132, c, x, packed, s, out, rank, 16)
    _launch(verify_block, 144, c, x, packed, s, out, rank)
    block = torch.cuda.CUDAGraph()
    with torch.cuda.graph(block):
        _launch(verify_block, 144, c, x, packed, s, out, rank)
    # Reuse the same scratch with a different mixture of short and long shards.
    original = x.clone()
    for inputs in (original, original.flip(0)):
        x.copy_(inputs)
        s.parts.fill_(float("nan"))
        graph.replay()
        expected = _target_reference(x, w, s)
        torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-5)
        tree = out.clone()
        # The first row exercises ties across experts of both shard widths.
        _launch(verify, 144, c, x, packed, s, out, rank, 6)
        reference = out[:6].clone()
        out.fill_(float("nan"))
        s.parts.fill_(float("nan"))
        block.replay()
        assert torch.equal(out[:6].view(torch.uint8), reference.view(torch.uint8))
        for i in range(0, 16, 4):
            _launch(verify, 144, c, x[i:], packed, s, out, rank, 4)
            torch.testing.assert_close(out[:4], tree[i : i + 4], atol=0, rtol=0)


def test_draft_tp8():
    gen = torch.Generator(device="cuda").manual_seed(125)

    def dense(*shape):
        return torch.randint(-8, 9, shape, generator=gen, device="cuda").bfloat16()

    def alloc(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="cuda")

    c, s = _workspace()
    t = namedtuple("DraftScratch", "mixed partial local normal qkv")(
        dense(4, 2560) / 8,
        alloc(4 * 10 * 704, dtype=torch.float32),
        alloc(4, 2560, dtype=torch.float32),
        alloc(4, 880),
        alloc(4, 704),
    )
    # Place data only in the last TP shard to catch rank and stride errors.
    router = dense(512, 2560) / 256
    router[-1].copy_(t.mixed[1])
    sg = dense(1, 2560) / 256
    gu = alloc(512, 2, 640, 2560)
    down = alloc(512, 2560, 640)
    gu[:, :, 560:] = (
        torch.randn(
            (512, 2, 80, 2560), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        .mul_(32)
        .round_()
        .div_(1024)
    )
    down[:, :, 560:] = (
        torch.randn((512, 2560, 80), device="cuda", dtype=torch.bfloat16, generator=gen)
        .mul_(32)
        .round_()
        .div_(1024)
    )
    shared = dense(2, 640, 2560) / 256
    sd = dense(2560, 640) / 256
    weights = pack_draft_experts(
        {
            "mlp.gate.weight": router,
            "mlp.shared_expert_gate.weight": sg,
            "mlp.shared_expert.gate_proj.weight": shared[0],
            "mlp.shared_expert.up_proj.weight": shared[1],
            "mlp.shared_expert.down_proj.weight": sd,
            "mlp.experts.gate_up_proj": gu.flatten(1, 2),
            "mlp.experts.down_proj": down,
        },
        7,
        "cuda",
    )
    _launch(draft, 144, c, t, weights, s, 4)
    ids, probs = _routing(t.mixed, router)
    torch.testing.assert_close(s.ids[:4].long(), ids)
    torch.testing.assert_close(s.probs[:4], probs)
    actual = t.local.clone()
    x = t.mixed.clone()

    def expert(row, w, d):
        gate, up = (w.float() * row.float()).sum(-1).bfloat16().float().unbind(-2)
        act = (F.silu(gate) * up).bfloat16().float()
        return (d.float() * act[..., None, :]).sum(-1)

    for i, row in enumerate(x):
        factor = (sg.float() * row.float()).sum().bfloat16().float().sigmoid()
        expected = expert(row, shared[:, 560:], sd[:, 560:]) * factor
        routed = expert(row, gu[ids[i], :, 560:], down[ids[i], :, 560:])
        for j in range(10):
            expected = torch.addcmul(expected, probs[i, j], routed[j])
        torch.testing.assert_close(actual[i], expected, atol=2e-5, rtol=2e-5)
        t.mixed[0].copy_(row)
        _launch(draft, 144, c, t, weights, s, 1)
        torch.testing.assert_close(actual[i], t.local[0], atol=0, rtol=0)


def test_target_checkpoint_groups():
    # The first eight experts exercise all eight relative TP slots on rank 7.
    # Make each group distinct, including the last 32 channels and their E8M0
    # bytes. Reuse the same checkpoint storage to avoid a full layer allocation.
    groups = torch.arange(20, dtype=torch.uint8)
    rows = groups.repeat_interleave(32)[:, None]
    tensors = {
        "gate.weight": torch.zeros((512, 2560), dtype=torch.bfloat16),
        "shared_expert_gate.weight": torch.zeros((1, 2560), dtype=torch.bfloat16),
        "shared_expert.down_proj.weight": rows.T.to(torch.float8_e4m3fn).expand(
            2560, -1
        ),
        "shared_expert.down_proj.weight_scale": torch.ones((2560, 1)),
    }
    for part, offset in (("gate", 0), ("up", 32)):
        value = rows + offset
        prefix = f"shared_expert.{part}_proj"
        tensors[f"{prefix}.weight"] = value.to(torch.float8_e4m3fn).expand(-1, 2560)
        tensors[f"{prefix}.weight_scale"] = value.float()
        for e in range(512):
            key = f"experts.{e}.{part}_proj"
            tensors[f"{key}.weight"] = value.expand(-1, 1280)
            tensors[f"{key}.weight_scale"] = (value + 100).expand(-1, 80)
    for e in range(512):
        key = f"experts.{e}.down_proj"
        tensors[f"{key}.weight"] = groups.repeat_interleave(16).expand(2560, -1)
        tensors[f"{key}.weight_scale"] = (groups + 100).expand(2560, -1)

    shard = TP8Experts.from_checkpoint(tensors, 7, torch.device("cpu"))
    torch.testing.assert_close(shard.shared_up_scale[:80], rows[560:, 0].float())
    assert shard.shared_down[:, 80:].float().count_nonzero() == 0
    channel = 0
    for e in (1, 2, 3, 4, 5, 6, 7, 0):
        n = 2 if e % 2 else 3
        for i in range(n):
            base = i * 64
            assert shard.gate_up[e, base, 0].item() == channel
            assert shard.gate_up[e, base + 32, 0].item() == channel + 32
            assert shard.gate_up_scales[e, base, 0].item() == channel + 100
            assert shard.down[e, 0, 16 * i].item() == channel
            assert shard.down_scales[e, 0, i].item() == channel + 100
            channel += 1
        assert not shard.gate_up[e, n * 64 :].count_nonzero()
        assert not shard.down[e, :, n * 16 :].count_nonzero()
        assert (shard.down_scales[e, :, n:] == 127).all()
    assert channel == 20
