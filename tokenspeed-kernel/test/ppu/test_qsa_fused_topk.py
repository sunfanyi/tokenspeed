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

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_block_scores,
    qsa_block_topk_select,
    qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.ops.attention.qsa.triton import (
    _qwen4_exp_qsa_score_blocks_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


def select(scores, lengths):
    return qsa_block_topk_select(
        scores, 512, lengths=lengths, enable_pdl=False, solution="ppu", override=None
    )


def assert_topk(scores, lengths, ids):
    assert ids.dtype == torch.int32
    assert ids.shape == (scores.shape[0], 512)
    for row, n in enumerate(lengths.tolist()):
        n = min(scores.shape[1], max(n, 0))
        k = min(n, 512)
        selected = ids[row, :k].long()
        assert ((0 <= selected) & (selected < n)).all()
        assert ids[row, k:].eq(-1).all()
        assert len(selected.unique()) == k
        expected = scores[row, :n].topk(k).values
        assert torch.equal(scores[row, selected].sort(descending=True).values, expected)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_graph_ragged_and_overflow(dtype):
    width = 32768
    storage = torch.randn(11, width * 2 + 1, device="cuda")
    scores = storage[:, 1::2]
    # More than 4096 distinct FP32 values in a single coarse bucket.
    ramp = 1 + torch.arange(width, device="cuda") / 8388608
    scores[0] = ramp
    scores[1] = -ramp
    scores[2] = 0
    scores[3, :8192] = ramp[:8192]
    scores[3, 8192:8500] = 2
    scores[3, 8500:] = -1
    # Exercise both sides of the candidate buffer capacity with exact cutoffs.
    scores[4:6] = ramp
    lens_store = torch.empty(22, dtype=dtype, device="cuda")
    lengths = lens_store[1::2]
    lengths.copy_(
        torch.tensor([width, width, width, width, 4096, 4097, 0, 1, 511, 512, 513])
    )
    assert_topk(scores, lengths, select(scores, lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select(scores, lengths)
    lengths[0] = 511
    lengths[-1] = width
    graph.replay()
    assert_topk(scores, lengths, result)


@pytest.mark.parametrize("rows, cols", [(0, 1024), (3, 0)])
def test_empty(rows, cols):
    scores = torch.empty((rows, cols), device="cuda")
    lengths = torch.zeros(rows, dtype=torch.int32, device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


def test_tied_overflow_with_outliers():
    scores = torch.zeros(3, 32768, device="cuda")
    scores[1:, :27000] = -1
    scores[2, -100:] = 1
    lengths = torch.full((3,), scores.size(1), dtype=torch.int32, device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


def test_int64_frontiers_are_clamped_before_narrowing():
    scores = torch.randn(2, 1027, device="cuda")
    lengths = torch.tensor([1 << 34, -(1 << 34)], device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


@pytest.mark.parametrize("uniform,dtype", [(6, torch.bfloat16), (None, torch.float16)])
def test_streamed_topk_across_request_and_tile_boundaries(uniform, dtype):
    # The ten-row tile cuts through the second request. The last tile has two rows.
    rows, pages, page_size, dim = 12, 65, 16, 64
    cols = pages * page_size
    q = torch.randn(rows, 4, dim, dtype=dtype, device="cuda")
    keys = torch.randn(2 * cols, 1, dim, dtype=dtype, device="cuda")
    table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    owners = torch.arange(rows, device="cuda", dtype=torch.int32)
    owners = owners // 6 if uniform else owners % 2
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, 603, 880, 1001, 33, 55, 832, cols], device="cuda"
    )

    def run():
        return qwen4_exp_qsa_block_topk(
            q,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            block_topk=512,
            queries_per_request=uniform,
            max_partial_bytes=10 * cols * 4,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution="ppu",
            override=None,
        )

    def check(ids):
        # Use the same dot-product accumulation as the logits path, then check the
        # exact score multiset against torch.topk for every valid frontier.
        scores = qsa_block_scores(
            q,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            queries_per_request=uniform,
            enable_pdl=False,
            solution="triton",
            override=None,
        )
        assert_topk(scores, lengths, ids)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    lengths.copy_(lengths.flip(0))
    table.copy_(table.flip(0))
    graph.replay()
    check(result)


@pytest.mark.parametrize("dtype,heads", [(torch.bfloat16, 4), (torch.float16, 3)])
def test_grouped_scores_follow_request_pages_and_row_frontiers(dtype, heads):
    page_size, pages, dim = 16, 257, 128
    cols = page_size * pages
    q = torch.randint(-3, 4, (128, heads, dim), device="cuda").to(dtype)
    keys = torch.randint(-3, 4, (2 * cols, 1, dim), device="cuda").to(dtype)
    table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    row = torch.arange(q.size(0), device="cuda", dtype=torch.int32)
    lengths = cols - row
    lengths[::13] = 0
    lengths[1::13] = 513

    def score(width):
        rows = 2 * width
        return qsa_block_scores(
            q[:rows],
            keys,
            table,
            row[:rows] // width,
            lengths[:rows],
            page_size=page_size,
            queries_per_request=width,
            enable_pdl=False,
            solution="triton",
            override=None,
        )

    with kernel_warmup(enabled=True):
        score(4)
    columns = torch.arange(cols)
    slots = (
        table.cpu()[:, columns // page_size].long() * page_size + columns % page_size
    )
    reference_keys = keys.cpu()[slots, 0].float().transpose(1, 2)
    reference_queries = q.cpu().float()
    frontiers = lengths.cpu()
    with assert_no_triton_compile(_qwen4_exp_qsa_score_blocks_kernel):
        for width in (24, 48, 64):
            actual = score(width).cpu().view(2, width, cols)
            queries = reference_queries[: 2 * width].reshape(2, width * heads, dim)
            dots = queries @ reference_keys
            expected = dots.clamp_min_(0).view(2, width, heads, cols).sum(2)
            valid = columns < frontiers[: 2 * width].view(2, width, 1)
            torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0)


def test_streamed_topk_budget_and_dynamic_rows():
    cols = 1024
    q = torch.randn(9, 4, 64, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(cols, 1, 64, device="cuda", dtype=q.dtype)
    table = torch.arange(cols // 16, device="cuda", dtype=torch.int32)[None]
    owners = torch.zeros(9, device="cuda", dtype=torch.int32)
    lengths = torch.arange(9, device="cuda", dtype=torch.int32) + 3

    def run(rows, budget):
        return qwen4_exp_qsa_block_topk(
            q[:rows],
            keys,
            table,
            owners[:rows],
            lengths[:rows],
            page_size=16,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=budget,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution=None,
            override=None,
        )

    # The zero-scratch implementation admits the same rows as the native selector.
    expected = run(9, 0)
    run(5, 9 * cols * 4)
    with assert_no_triton_compile(_qwen4_exp_qsa_score_blocks_kernel):
        for rows in (3, 7, 9):
            torch.testing.assert_close(run(rows, 9 * cols * 4), expected[:rows])


def test_streamed_topk_large_query_stride_and_release():
    if torch.cuda.mem_get_info()[0] < 5 * (1 << 30):
        pytest.skip("a BF16 strided query crossing 2**31 elements needs 5 GiB free")

    def cycle():
        cols, stride = 640, (1 << 30) + 256
        q = torch.empty_strided(
            (3, 4, 64), (stride, 64, 1), device="cuda", dtype=torch.bfloat16
        )
        q.normal_()
        keys = torch.randn(cols, 1, 64, device="cuda", dtype=q.dtype)
        table = torch.arange(cols // 16, device="cuda", dtype=torch.int32)[None]
        owners = torch.zeros(3, device="cuda", dtype=torch.int32)
        lengths = torch.full_like(owners, cols)
        opts = dict(
            page_size=16,
            block_topk=512,
            queries_per_request=3,
            max_partial_bytes=3 * cols * 4,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution="ppu",
            override=None,
        )
        actual = qwen4_exp_qsa_block_topk(q, keys, table, owners, lengths, **opts)
        expected = qwen4_exp_qsa_block_topk(
            q.contiguous(), keys, table, owners, lengths, **opts
        )
        torch.testing.assert_close(actual.sort().values, expected.sort().values)

    for _ in range(2):
        cycle()
        gc.collect()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
