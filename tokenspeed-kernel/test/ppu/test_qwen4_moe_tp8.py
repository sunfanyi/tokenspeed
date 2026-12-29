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


def _tree_workspace(device):
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.layer import MoEScratch, Qwen4

    workspace = TP8Workspace(device, max_rows=16)
    moe = MoEScratch(*(getattr(workspace, name) for name in MoEScratch._fields))
    return workspace.counter, Qwen4.allocate_scratch(device, 16), moe


def _tree_launch(kernel, *args):
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    kernel[(132,)](
        *args,
        num_warps=4,
        launch_cooperative_grid=True,
        extern_libs=SYNC_LIBS,
    )


def test_tree_fp4_rounding(device):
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


def test_tree_moe_matches_four_row_tiles(device):
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.moe import (
        qwen4_moe_tp8,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.moe import stage_tile_2048 as stage_tile
    from tokenspeed_kernel_ppu.ops.monokernel.moe import (
        tree_moe_tp8_2048 as tree_moe_tp8,
    )

    @gluon.jit
    def verify(c, x, w, s, out):
        pid = gl.program_id(0)
        layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=4, per_phase=1, max_phase=1, order=[1, 0]
        )
        tile = gl.allocate_shared_memory(gl.int32, [2048, 4], layout)
        if pid < 64:
            stage_tile(tile, w.router, pid % 4 * 16 + pid // 4, 8)
        tree_moe_tp8(x, w, s, out, c, None, tile)

    c, t, s = _tree_workspace(device)
    ref = TP8Workspace(device)
    weights = _experts(device, 29)
    gen = torch.Generator(device=device).manual_seed(83)
    x = torch.randint(-16, 17, (16, 2048), device=device, generator=gen).bfloat16() / 8
    # Tie at the top-k boundary, highest expert ID, all-zero activations.
    weights.router[:10].copy_(x[0].expand(10, -1))
    weights.router[-1].copy_(x[8])
    x[15].zero_()
    # Reserve one coordinate per row for deterministic, disjoint sets
    # of eight experts. Keep the remaining coordinates for mixed routes.
    weights.router[:, :16].zero_()
    weights.router[16:144, :16].copy_(
        torch.eye(16, device=device).repeat_interleave(8, 0)
    )
    mixed = x.clone()
    disjoint = torch.zeros_like(x)
    disjoint[:, :16].fill_diagonal_(1)
    packed = weights.pack()
    _tree_launch(verify, c, x, packed, s, t.local)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _tree_launch(verify, c, x, packed, s, t.local)
    # Reuse the same scratch and captured addresses as the active owner
    # count swings between one and eight per expert group.
    for inputs in (mixed, disjoint[:1].expand_as(x), disjoint, mixed):
        x.copy_(inputs)
        graph.replay()
        # Tree verify puts all routed activations in the split-K scratch;
        # the four-row reference overwrites its dead input quantization.
        routed = s.parts.view(torch.uint8).view(-1)
        codes = routed[:4096].view(16, 8 * 32)
        scales = routed[4096 : 4096 + 256].view(16, 8 * 2)
        for row in range(0, 16, 4):
            selection = slice(row, row + 4)
            expected = torch.empty_like(t.local[selection])
            qwen4_moe_tp8(x[selection], packed, ref, expected)
            torch.testing.assert_close(s.ids[selection], ref.ids)
            torch.testing.assert_close(s.probs[selection], ref.probs, atol=0, rtol=0)
            assert torch.equal(codes[selection].view(-1), ref.packed[0])
            assert torch.equal(scales[selection].view(-1), ref.scales[0])
            torch.testing.assert_close(t.local[selection], expected, atol=0, rtol=0)


def test_tree_draft_moe_matches_single_branches(device):
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.epilogue import (
        draft_moe_2048 as draft_moe,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

    @gluon.jit
    def draft(c, t, w, s, rows: gl.constexpr):
        gl.static_assert(rows == 1 or rows == 4)
        draft_moe(c, t, w, s, rows)

    c, t, s = _tree_workspace(device)
    gen = torch.Generator(device=device).manual_seed(107)

    def matrix(n, k):
        a = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen)
        return pack_matrix(a / 32)

    weights = (matrix(448, 2048), matrix(256 * 128, 2048), matrix(257 * 2048, 64))
    x = torch.randn((4, 2048), device=device, generator=gen).bfloat16()
    t.mixed[:4].copy_(x)
    _tree_launch(draft, c, t, weights, s, 4)
    actual = t.local[:4].clone()
    ids, probs = s.ids[:4].clone(), s.probs[:4].clone()
    for row in range(4):
        t.mixed[0].copy_(x[row])
        _tree_launch(draft, c, t, weights, s, 1)
        torch.testing.assert_close(ids[row], s.ids[0])
        torch.testing.assert_close(probs[row], s.probs[0], atol=0, rtol=0)
        torch.testing.assert_close(actual[row], t.local[0], atol=0, rtol=0)


def test_tree_hc_and_fp8_projection_matches_four_row_tiles(device):
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.exchange import exchange_2048 as exchange
    from tokenspeed_kernel_ppu.ops.monokernel.hc import mixer_2048 as mixer
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.projection import (
        preload_o_2048 as preload_o,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.projection import (
        project_o_2048 as project_o,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.projection import (
        project_tiles_2048 as project_tiles,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.projection import quant_2048 as quant
    from tokenspeed_kernel_ppu.ops.monokernel.projection import (
        reduce_tiles_2048 as reduce_tiles,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.sync import _sync

    @gluon.jit(do_not_specialize=["rank"])
    def project(c, x, hc, w, scale, o, peers, t, rows: gl.constexpr, rank, out_scale):
        gl.static_assert(rows == 4 or rows == 16)
        mixer(c, x, hc, t, rows, 8192, 0, False)
        quant(c, t.mixed, t.fp8, t.scale, rows, 2048)
        project_tiles(t.fp8, w, None, t.partial, rows, 512, 2048, 4, True)
        _sync(c)
        reduce_tiles(t.partial, t.gated, t.scale, scale, rows, 512, 4)
        _sync(c)
        quant(c, t.gated, t.fp8, t.scale, rows, 512)
        projected = project_o(t.fp8, preload_o(o), rows)
        exchange(c, peers, rank, projected, t.reduced, rows, 0, t.scale, out_scale)

    c, tree, _ = _tree_workspace(device)
    chain = Qwen4.allocate_scratch(device)
    gen = torch.Generator(device=device).manual_seed(151)

    def bf16(*shape):
        return torch.randn(shape, device=device, generator=gen).bfloat16() / 32

    hc = Qwen4.pack_hc(
        {
            "hc_norm.weight": bf16(8192),
            "input_mix_weight_down.weight": bf16(256, 8192),
            "input_mix_weight_up.weight": bf16(8192, 256),
            "block_inject_weight.weight": bf16(4, 8192),
        },
        "",
        device,
        True,
    )
    w = pack_matrix(bf16(512, 2048).to(torch.float8_e4m3fn).view(torch.uint8))
    o = pack_matrix(bf16(2048, 512).to(torch.float8_e4m3fn).view(torch.uint8))
    scale = torch.linspace(0.5, 1.5, 2048, device=device)
    x = bf16(16, 8192)
    # Use local mailboxes with seven zero contributions. Only rank zero
    # publishes live data, exercising the exact O-projection lane mapping.
    slots = torch.full((8, 3 * 8 * 16384), 1 << 32, device=device, dtype=torch.int64)
    peers = torch.tensor([row.data_ptr() for row in slots], device=device)
    c[1] = 1
    # In the two-phase tree reduction each peer must also return its shard.
    # Publish rank zero first, run the seven zero contributors, then read
    # the completed result on rank zero using the same epoch.
    zero = torch.zeros_like(scale)
    for rank in (*range(8), 0):
        _tree_launch(
            project,
            c,
            x,
            hc,
            w,
            scale,
            o,
            peers,
            tree,
            16,
            rank,
            scale if rank == 0 else zero,
        )
    # The full tile packs four BF16 pairs per lane in MMA operand order.
    # Restore [row, channel] from [K tile, lane row, lane pair, K half,
    # row half, BF16 half] independently of the kernel's address helper.
    tree_low = (
        tree.low.view(16, 8, 4, 2, 2, 2).permute(4, 1, 0, 3, 2, 5).reshape(16, 256)
    )
    for row in range(0, 16, 4):
        selection = slice(row, row + 4)
        _tree_launch(
            project, c, x[selection], hc, w, scale, o, peers, chain, 4, 0, scale
        )
        torch.testing.assert_close(tree_low[selection], chain.low, atol=0, rtol=0)
        for name in ("mixed", "inject", "gated", "reduced"):
            torch.testing.assert_close(
                getattr(tree, name)[selection], getattr(chain, name), atol=0, rtol=0
            )
