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

"""Reference tests for the Qwen4-35B-A3B TP8 Gluon routed expert stage."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW"),
    reason="Needs a PPU with MXFP4 MMA",
)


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


def _reference(x, weights):
    from tokenspeed_kernel.thirdparty.sail import fp8_channel_mm

    logits = (x.float()[:, None, :] * weights.router.float()).sum(-1).bfloat16().float()
    proj = _fp8_linear(x, weights.shared_up, weights.shared_up_scale)
    gate, up = proj.bfloat16().float().chunk(2, dim=-1)
    mid = (torch.nn.functional.silu(gate) * up).bfloat16()
    # The down projection accumulates both K tiles in one FP8 MMA chain.
    # Reference the production GEMM because FP32 matmul rounds differently.
    peak = mid.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
    q = (mid.float() * (448.0 / peak)).to(torch.float8_e4m3fn)
    shared = fp8_channel_mm(
        q,
        weights.shared_down,
        peak / 448.0,
        weights.shared_down_scale[:, None],
        torch.empty_like(x),
    ).float()
    shared_gate = (x.float() * weights.shared_gate.float()).sum(-1).sigmoid()
    values, ids = torch.sort(logits.float(), dim=-1, descending=True, stable=True)
    ids = ids[:, :8]
    probs = values[:, :8].softmax(-1)
    rows = []
    for row, experts in enumerate(ids):
        gate_up = _unpack(weights.gate_up[experts], weights.gate_up_scales[experts])
        down = _unpack(weights.down[experts], weights.down_scales[experts])
        projected = (gate_up * _round_mx(x[row])).sum(-1).bfloat16().float()
        gate, up = projected.chunk(2, dim=-1)
        mid = torch.nn.functional.silu(gate) * up
        result = (down * _round_mx(mid)[:, None, :]).sum(-1)
        routed = torch.zeros_like(result[0])
        for route in range(8):
            routed = torch.addcmul(
                routed, result[route].bfloat16().float(), probs[row, route]
            )
        rows.append(routed.bfloat16().float())
    out = torch.addcmul(torch.stack(rows), shared, shared_gate[:, None])
    return ids, probs, out.bfloat16().float()


def _experts(device, seed):
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Experts2048 as TP8Experts,
    )

    generator = torch.Generator(device=device).manual_seed(seed)

    def data(lo, hi, shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, generator=generator, device=device
        )

    # Dyadic BF16 data keeps the FP32 reference sums exact across reduction orders.
    def dense(shape):
        return (
            torch.randint(-8, 9, shape, device=device, generator=generator).bfloat16()
            / 256
        )

    return TP8Experts(
        dense((256, 2048)),
        dense((2048,)),
        (dense((128, 2048)) * 256).to(torch.float8_e4m3fn),
        torch.full((128,), 1.0 / 256, device=device),
        (dense((2048, 64)) * 256).to(torch.float8_e4m3fn),
        torch.full((2048,), 1.0 / 256, device=device),
        data(0, 256, (256, 128, 1024)),
        data(118, 121, (256, 128, 64)),
        data(0, 256, (256, 2048, 32)),
        data(120, 123, (256, 2048, 2)),
    )


@pytest.fixture
def device():
    from tokenspeed_kernel.thirdparty.sail import available

    if not available():
        pytest.skip("The reference GEMMs require DeepGEMM")
    rank = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
    with torch.cuda.device(rank):
        yield torch.device("cuda", rank)


def test_qwen4_moe_tp8(device):
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.moe import qwen4_moe_tp8

    workspace = TP8Workspace(device)
    weights = _experts(device, 19)
    gen = torch.Generator(device=device).manual_seed(41)
    x = torch.randint(-16, 17, (4, 2048), device=device, generator=gen).bfloat16() / 8
    weights.router[:10].copy_(x[0].expand(10, -1))
    weights.router[255].copy_(x[1])
    x[3].zero_()
    packed = weights.pack()
    # Verify every E8M0 byte, including experts never selected by these inputs.
    for source, words in (
        (weights.gate_up_scales, packed.gate_up_scales),
        (weights.down_scales, packed.down_scales),
    ):
        assert words.numel() == source.numel()
        for half in range(2):
            expected = source.unflatten(1, (-1, 16))[:, :, half * 8 : half * 8 + 8]
            actual = words[..., half * 2 : half * 2 + 2].transpose(2, 3).flatten(3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for rows in (4, 1, 2, 3):
        out = torch.empty(rows, 2048, device=device)
        expected_ids, expected_probs, ref = _reference(x[:rows], weights)
        qwen4_moe_tp8(x[:rows], packed, workspace, out)
        torch.testing.assert_close(workspace.ids[:rows].long(), expected_ids)
        torch.testing.assert_close(workspace.probs[:rows], expected_probs)
        torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


def test_routed_moe_matches_deep_gemm(device):
    from tokenspeed_kernel.thirdparty.sail import mxfp4_moe, prepare_mxfp4_scales
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import quantize_mxfp4
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.moe import qwen4_moe_tp8

    ws = TP8Workspace(device)
    weights = _experts(device, 19)
    # Compare the routed branch in isolation on the same top-k indices.
    weights.shared_down_scale.zero_()
    x = torch.randn(
        (4, 2048),
        device=device,
        generator=torch.Generator(device=device).manual_seed(41),
    ).bfloat16()
    actual = torch.empty_like(x, dtype=torch.float32)
    qwen4_moe_tp8(x, weights.pack(), ws, actual)
    routes, inverse = mxfp4_moe(
        quantize_mxfp4(x),
        (weights.gate_up, prepare_mxfp4_scales(weights.gate_up_scales)),
        (weights.down, prepare_mxfp4_scales(weights.down_scales)),
        ws.ids,
    )
    assert torch.all(inverse >= 0)
    values = routes[inverse.reshape(-1).long()].reshape(4, 8, 2048).float()
    expected = torch.zeros_like(actual)
    for slot in range(8):
        expected = torch.addcmul(expected, values[:, slot], ws.probs[:, slot, None])
    expected = expected.bfloat16().float()
    assert (actual - expected).norm() < 0.001 * expected.norm()


def test_tp8_checkpoint_layout():
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Experts2048 as TP8Experts,
    )

    device = torch.device("cpu")
    with pytest.raises(ValueError, match="router"):
        TP8Experts.from_checkpoint({"gate.weight": torch.empty(512, 2560)}, 0, device)
    tensors = {
        "gate.weight": torch.zeros(256, 2048, dtype=torch.bfloat16),
        "shared_expert_gate.weight": torch.zeros(1, 2048, dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="MXFP4"):
        TP8Experts.from_checkpoint(tensors, 0, device)

    # Distinct values on either side of each TP boundary catch byte/element mixups.
    lanes = torch.arange(512) // 64
    for part, bias in (("gate", 0), ("up", 8)):
        vals = (lanes + bias)[:, None]
        prefix = f"shared_expert.{part}_proj"
        tensors[f"{prefix}.weight"] = (
            vals.float().to(torch.float8_e4m3fn).expand(512, 2048)
        )
        tensors[f"{prefix}.weight_scale"] = vals.float()
        for expert in range(256):
            key = f"experts.{expert}.{part}_proj"
            byte = (vals + expert).to(torch.uint8)
            tensors[f"{key}.weight"] = byte.expand(512, 1024)
            tensors[f"{key}.weight_scale"] = byte.expand(512, 64)
    tensors["shared_expert.down_proj.weight"] = (
        lanes.float().to(torch.float8_e4m3fn).expand(2048, 512)
    )
    tensors["shared_expert.down_proj.weight_scale"] = torch.ones(2048, 1)
    for expert in range(256):
        key = f"experts.{expert}.down_proj"
        tensors[f"{key}.weight"] = lanes[::2].byte().expand(2048, 256)
        tensors[f"{key}.weight_scale"] = lanes[::32].byte().expand(2048, 16)

    shard = TP8Experts.from_checkpoint(tensors, 7, device)
    assert shard.gate_up[13, :, 0].tolist() == [20] * 64 + [28] * 64
    assert shard.gate_up_scales[13, :, 0].tolist() == [20] * 64 + [28] * 64
    assert shard.shared_up_scale.tolist() == [7.0] * 64 + [15.0] * 64
    assert shard.shared_down.float().eq(7).all()
    assert shard.down[255].eq(7).all()
    assert shard.down_scales[255].eq(7).all()


def test_tp8_fp4_rounding(device):
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.moe import _e2m1_2048 as _e2m1
    from tokenspeed_kernel_ppu.ops.monokernel.moe import (
        _native_e2m1_pair_2048 as _native_e2m1_pair,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.primitives import lanes

    @gluon.jit
    def compare(x, ref, actual):
        i = lanes(128)
        lo, hi = gl.load(x + i), gl.load(x + 127 - i)
        gl.store(ref + i, _e2m1(lo) | (_e2m1(hi) << 4))
        gl.store(actual + i, _native_e2m1_pair(lo, hi))

    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    neighbors = midpoints.view(torch.int32)[:, None] + torch.arange(
        -4, 5, dtype=torch.int32
    )
    positive = torch.cat((torch.zeros(1), neighbors.flatten().view(torch.float32)))
    x = torch.cat((positive, -positive)).to(device)
    ref = torch.empty(128, dtype=torch.uint8, device=device)
    actual = torch.empty_like(ref)
    # Use integer bit patterns so both signs of NaN survive tensor creation.
    nonfinite = torch.tensor([0x7F800000, 0x7FC00000], dtype=torch.int32)
    signed = torch.cat((nonfinite, nonfinite | -(1 << 31))).view(torch.float32)
    for values in (x, signed.repeat(32).to(device)):
        compare[(1,)](values, ref, actual, num_warps=4)
        torch.testing.assert_close(actual, ref)
