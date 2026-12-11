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

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnRawGates,
    gdn_chunk_prefill,
    gdn_decode_step,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import register_workspace_region

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


def test_packed_decode_updates_private_and_remapped_pages(device, require):
    require("attention", "gdn_decode_step", "sail_pla", torch.bfloat16, "q")
    torch.manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    q, k, v = rand(4, 1, 16, 128).split((4, 4, 8), dim=2)
    state = rand(6, 8, 128, 128) * 0.02
    inputs = dict(
        a=rand(4, 1, 8),
        b=rand(4, 1, 8),
        A_log=rand(8).float(),
        dt_bias=rand(8).float(),
        initial_state_indices=torch.tensor(
            [1, 2, 3, -1], dtype=torch.int32, device=device
        ),
        output_state_indices=torch.tensor(
            [1, 4, 5, -1], dtype=torch.int32, device=device
        ),
        num_householder=1,
        decay_lower_bound=None,
    )

    def run(solution):
        pool = state.clone()
        out = gdn_decode_step(q, k, v, **inputs, initial_state=pool, solution=solution)
        return out[:3], pool

    expected, reference = run("triton")
    actual, updated = run("sail_pla")
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(updated, reference, rtol=2e-2, atol=3e-2)
    assert torch.equal(updated[2:4], state[2:4])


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
