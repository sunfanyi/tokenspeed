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

"""Fusing MXFP4 quantization and routing preserves the native expert results."""

import pytest
import torch
from ppu.test_sail_gemm_moe import Experts, _plan
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.moe import moe_apply, moe_process_weights
from tokenspeed_kernel.ops.moe.routed_norm import gather_moe_routes
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU required")


@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk",
    [
        (512, 256, 4, 2),
        (512, 256, 257, 8),
        (2048, 512, 32, 8),
        (2048, 512, 64, 8),
        (2048, 512, 128, 8),
        (2048, 512, 256, 8),
        (2560, 640, 32, 10),
        (2560, 640, 64, 10),
        (128, 64, 4, 2),
    ],
)
@pytest.mark.parametrize("solution", [None, "deep_gemm"])
def test_fused_experts_retain_bf16_boundary(
    hidden, intermediate, experts, topk, solution
):
    from tokenspeed_kernel.ops.moe._ppu import (
        finalize_routes,
        local_route_ids,
        quantize_mxfp4,
    )
    from tokenspeed_kernel.thirdparty.sail import mxfp4_moe

    torch.manual_seed(731 if solution is None else 902)
    module = Experts(hidden, intermediate, experts, 0)
    plan = _plan(hidden, intermediate, solution)
    assert plan["apply_kernel_name"] == "ppu_mxfp4_precomputed_moe_apply"
    moe_process_weights(plan, module)
    w13 = module.w13_weight, module.w13_weight_scale
    w2 = module.w2_weight, module.w2_weight_scale

    def reference():
        # Force separate quantization and vendor alignment, including at M <= 16.
        local = local_route_ids(ids, 0, experts)
        routes, inverse = mxfp4_moe(quantize_mxfp4(x), w13, w2, local)
        output = finalize_routes(routes, inverse, local, scores, experts, finalize=True)
        return output, routes, inverse.flatten()

    kernels = set()

    def record_launch(metadata):
        kernels.add(metadata.get()["name"])

    row_sizes = [1, 6, 8, 9, 16, 17, 32, 33, 129]
    for rows in row_sizes:
        x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
        ids = torch.rand(rows, experts * 2, device="cuda").topk(topk).indices
        scores = torch.rand(rows, topk, device="cuda").softmax(-1)

        def forward(*, finalize):
            return moe_apply(
                plan,
                x,
                module,
                None,
                routing_staged=False,
                topk_ids=ids,
                topk_weights=scores,
                do_finalize=finalize,
            )

        expected, reference_routes, reference_inverse = reference()
        # Both paths are bit-exact, so output checks alone cannot detect lost fusion.
        kernels.clear()
        launches = triton.knobs.runtime.launch_enter_hook
        launches.add(record_launch)
        try:
            actual = forward(finalize=True)
        finally:
            launches.remove(record_launch)
        fused = any("_quantize_and_route_kernel" in name for name in kernels)
        assert fused == (rows <= 16 and experts <= 256 and hidden >= 512)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        routes, _, inverse = forward(finalize=False)
        torch.testing.assert_close(
            gather_moe_routes(routes, inverse, rows, topk, hidden),
            gather_moe_routes(reference_routes, reference_inverse, rows, topk, hidden),
            rtol=0,
            atol=0,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward(finalize=True)
        for _ in range(2):
            x.copy_(torch.randn_like(x) * 0.2)
            ids.copy_(torch.rand(rows, experts * 2, device="cuda").topk(topk).indices)
            graph.replay()
            torch.testing.assert_close(captured, reference()[0], rtol=0, atol=0)
        ids.fill_(experts + 7)
        graph.replay()
        torch.testing.assert_close(captured, torch.zeros_like(captured), rtol=0, atol=0)
        del graph, captured, expected, actual


@pytest.mark.parametrize(
    "num_experts,topk",
    [(31, 8), (32, 8), (32, 10), (33, 8), (64, 8), (65, 10), (128, 8), (256, 8)],
)
def test_route_order_and_graph_specialization(num_experts, topk):
    """Check live blocks, sentinel padding and off-rank slots before either GEMM."""
    from tokenspeed_kernel.ops.moe._ppu import quantize_mxfp4
    from tokenspeed_kernel.ops.moe._ppu_fp4 import (
        _quantize_and_route_kernel,
        quantize_and_route,
    )
    from utils import assert_no_triton_compile

    def run(rows):
        x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
        base = num_experts
        ids = (
            torch.rand(rows, 2 * num_experts, device="cuda")
            .topk(topk * 2)
            .indices[:, ::2]
        )
        # Exercise every word boundary and the last bit without repeated IDs.
        boundary = sorted({0, 31, 32, num_experts - 1} & set(range(num_experts)))
        for i, offset in enumerate(boundary):
            ids[:, i:] = torch.where(ids[:, i:] == base + offset, -1, ids[:, i:])
            ids[:, i] = base + offset
        data, local, inverse, alignment = quantize_and_route(x, ids, base, num_experts)
        counts, blocks, tokens, total, owners = alignment
        assert all(t.data_ptr() % 16 == 0 for t in (local, inverse, *alignment))
        ref = quantize_mxfp4(x)
        assert torch.equal(data[0], ref[0])
        assert torch.equal(data[1].view(torch.int16), ref[1].view(torch.int16))
        expected = torch.where(
            (ids >= base) & (ids < base + num_experts), ids - base, -1
        ).int()
        assert torch.equal(local, expected)
        order = expected.flatten().cpu().tolist()
        start = 0
        block = 0
        for e, n in enumerate(counts.tolist()):
            positions = [i for i, k in enumerate(order) if k == e]
            assert n == len(positions)
            if not n:
                continue
            assert blocks[block].tolist() == [e, n, block, start]
            assert tokens[block].tolist() == [i // topk for i in positions] + [rows] * (
                16 - n
            )
            assert inverse[positions].tolist() == list(range(start, start + n))
            assert owners[start : start + n].tolist() == [e] * n
            start += n
            block += 1
        assert total.item() == block
        assert (inverse[expected.flatten() < 0] == -1).all()
        assert (owners[start:] == -1).all()

    run(1)
    with assert_no_triton_compile(_quantize_and_route_kernel):
        for rows in (2, 4, 7, 8, 9, 15, 16):
            run(rows)
