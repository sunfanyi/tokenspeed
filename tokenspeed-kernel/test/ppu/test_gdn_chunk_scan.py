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

import gc
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnRawGates,
    GdnStateCheckpoints,
    gdn_chunk_prefill,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from tokenspeed_kernel.ops.attention.gdn._triton.index import set_total_chunks_hint
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import register_workspace_region
from utils import assert_warmup_covers, compiled_kernels

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize("warm_dense", [False, True])
@pytest.mark.parametrize("warm_checkpoints", [False, True])
def test_chunk_scan_warms_both_tiles_and_preserves_checkpoints(
    device, warm_dense, warm_checkpoints
):
    sm_count = current_platform().sm_count
    heads, k_dim, v_dim = 1, 64, 64
    # Two wide V tiles per sequence. Balanced requests fill the machine,
    # whereas a single nonempty sequence leaves most of it idle.
    batch = (sm_count + 1) // 2
    dense = [64] * batch
    sparse = [0] * (batch - 1) + [sum(dense)]
    generator = torch.Generator(device=device).manual_seed(29)

    def random(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator).mul_(
            0.02
        )

    shape = (1, sum(dense), heads, k_dim)
    k, w, u = [random(shape, torch.bfloat16) for _ in range(3)]
    initial = random((batch, heads, k_dim, v_dim), torch.float32)
    kernel = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn

    def run(lens, with_checkpoints=True, every=64):
        cu = torch.tensor([0, *accumulate(lens)], dtype=torch.int32, device=device)
        set_total_chunks_hint(lens, cu)
        ends = torch.tensor(
            [0, *accumulate(n // every for n in lens)], dtype=torch.int32, device=device
        )
        states = torch.empty((batch, heads, v_dim, k_dim), device=device)
        with patch.object(kernel, "run", wraps=kernel.run) as launch:
            result = chunk_gated_delta_rule_fwd_h(
                k,
                w,
                u,
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=cu,
                state_checkpoints=(
                    GdnStateCheckpoints(every, states, ends)
                    if with_checkpoints
                    else None
                ),
            )
        assert launch.call_args.kwargs["BV"] == (32 if lens == dense else 16)
        return (*result, states)

    def warm():
        with kernel_warmup(enabled=True):
            run(dense if warm_dense else sparse, warm_checkpoints)
        # A warmup-only Triton binary can exist before the driver loads it.
        binaries = compiled_kernels(kernel)
        assert binaries and all(binary.module is not None for binary in binaries)

    assert_warmup_covers(
        [kernel],
        warm,
        lambda case: run(*case),
        [(lens, keep, 128) for lens in (sparse, dense) for keep in (False, True)],
    )

    # The first chunk of the single scan starts from the same state and sees
    # the same inputs as the first balanced request.
    initial[-1].copy_(initial[0])
    sparse_h, sparse_v, sparse_final, sparse_checkpoints = run(sparse)
    dense_h, dense_v, dense_final, dense_checkpoints = run(dense)
    assert torch.equal(sparse_h[:, 0], dense_h[:, 0])
    assert torch.equal(sparse_v[:, :64], dense_v[:, :64])
    assert torch.equal(sparse_checkpoints[0], dense_checkpoints[0])
    assert torch.equal(sparse_checkpoints[0].transpose(-1, -2), dense_final[0])
    assert torch.equal(sparse_checkpoints[-1].transpose(-1, -2), sparse_final[-1])


def _check_pla_plan_workspace():
    workspace = torch.cuda.MemPool()
    register_workspace_region(lambda: torch.cuda.use_mem_pool(workspace))

    def run(lengths):
        torch.manual_seed(73)
        bounds = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
        tokens = sum(lengths)

        def rand(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

        result = gdn_chunk_prefill(
            rand(1, tokens, 4, 128),
            rand(1, tokens, 4, 128),
            rand(1, tokens, 8, 128),
            raw_gates=GdnRawGates(
                rand(tokens, 8), rand(tokens, 8), rand(8).float(), rand(8).float()
            ),
            initial_state=rand(len(lengths), 8, 128, 128),
            cu_seqlens=bounds.cuda(),
            cu_seqlens_cpu=bounds,
            num_householder=1,
            decay_lower_bound=None,
            scale=None,
            qk_l2norm=True,
            solution="sail_pla",
        )
        return result.out.cpu(), result.final_state.cpu()

    expected = {}
    for lengths in ((64, 32), (0, 192, 65), (64, 32), (0, 192, 65)):
        current = run(lengths)
        if lengths in expected:
            for actual, prior in zip(current, expected[lengths], strict=True):
                torch.testing.assert_close(actual, prior, rtol=0, atol=0)
        expected[lengths] = current
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert not any(
            tuple(segment["segment_pool_id"]) == (0, 0)
            for segment in torch.cuda.memory_snapshot()
        )


def test_pla_prefill_plans_release_ordinary_allocations(require):
    require("attention", "gdn_chunk_prefill", "sail_pla", torch.bfloat16, "q")
    # Earlier tests can keep ordinary segments alive in the parent process.
    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pool.submit(_check_pla_plan_workspace).result()
