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


"""Check the four-branch draft's final TP exchange and HC handoff."""

import pytest
import torch

_HAS_PPU = torch.cuda.is_available() and torch.cuda.get_device_name().startswith("ZW")
pytestmark = pytest.mark.skipif(not _HAS_PPU, reason="Requires PPU Gluon")

if _HAS_PPU:
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.draft import _tree_head
    from tokenspeed_kernel_ppu.ops.monokernel.epilogue import finish_2048 as finish
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.hc import mixer_2048 as mixer
    from tokenspeed_kernel_ppu.ops.monokernel.layer import MoEScratch, Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS, _sync

    @gluon.jit(do_not_specialize=["rank"])
    def tail(c, peers, rank, x, y, w, experts, t, s, final, fused: gl.constexpr):
        finish(
            c,
            peers,
            rank,
            x,
            y,
            w,
            experts,
            t,
            s,
            0,
            4,
            8192,
            True,
            None,
            continuation=(final, None) if fused else None,
        )
        if not fused:
            _sync(c)
            mixer(c, y, final, t, 4, 8192, 0, False)


@pytest.mark.parametrize("rows", [4, 1])
def test_tree_head_paired(rows):
    dev = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=dev).manual_seed(327)
    x = torch.empty(rows, 2048, dtype=torch.bfloat16, device=dev)
    w = pack_matrix(torch.randn(31040, 2048, dtype=x.dtype, device=dev, generator=rng))
    expected = x.new_empty((rows, 31040))
    actual = torch.empty_like(expected)
    for scale in (1.0, 0.0, 8.0):
        x.normal_(generator=rng).mul_(scale)
        expected.fill_(float("nan"))
        actual.fill_(float("nan"))
        _tree_head[(144,)](x, w, expected, rows, False, 2048, num_warps=4)
        _tree_head[(243,)](x, w, actual, rows, True, 2048, num_warps=4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_tree_draft_handoff_replay():
    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    blocks = 144 if sms >= 36 else 132
    rng = torch.Generator(device=dev).manual_seed(152)

    def bf16(*shape):
        return torch.randn(shape, generator=rng, device=dev, dtype=torch.bfloat16) / 32

    def hc(inject):
        return Qwen4.pack_hc(
            {
                "hc_norm.weight": bf16(8192),
                "input_mix_weight_down.weight": bf16(256, 8192),
                "input_mix_weight_up.weight": bf16(8192, 256),
                "block_inject_weight.weight": bf16(4, 8192),
            },
            "",
            dev,
            inject,
        )

    post, final = hc(True), hc(False)
    experts = (
        pack_matrix(bf16(448, 2048)),
        pack_matrix(bf16(256 * 128, 2048)),
        pack_matrix(bf16(257 * 2048, 64)),
    )
    # Rank zero publishes its real values. The seven remote contributions
    # carry zero and a matching tag in the local mailbox simulation.
    slots = torch.full((8, 16 * 4096), 1 << 32, device=dev, dtype=torch.int64)
    peers = torch.tensor([row.data_ptr() for row in slots], device=dev)
    workspace = TP8Workspace(dev, max_rows=16)
    s = MoEScratch(*(getattr(workspace, name) for name in MoEScratch._fields))
    c = workspace.counter
    c[1] = 1
    scratch = [Qwen4.allocate_scratch(dev, 16) for _ in range(2)]
    x = bf16(4, 8192)
    y = [torch.empty_like(x) for _ in range(2)]
    local = torch.randn(4, 2048, generator=rng, device=dev)
    inject = torch.rand(4, 4, generator=rng, device=dev) * 2

    def compare():
        for i, t in enumerate(scratch):
            # The omitted attention mixer normally supplies these gates.
            # finish() overwrites them, so restore both inputs on every replay.
            t.inject[:4].copy_(inject)
            t.local[:4].copy_(local)
            tail[(blocks,)](
                c,
                peers,
                0,
                x,
                y[i],
                post,
                experts,
                t,
                s,
                final,
                bool(i),
                num_warps=4,
                launch_cooperative_grid=True,
                extern_libs=SYNC_LIBS,
            )

    compare()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compare()
    for scale in (1.0, 0.0, 0.03125, 8.0):
        x.normal_(generator=rng).mul_(scale)
        local.normal_(generator=rng).mul_(scale)
        for i in range(2):
            y[i].fill_(float("nan"))
            scratch[i].mixed.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(y[0], y[1], atol=0, rtol=0)
        torch.testing.assert_close(
            scratch[0].mixed[:4], scratch[1].mixed[:4], atol=0, rtol=0
        )
