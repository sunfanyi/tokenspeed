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


"""Global tree proposal scores and lowest-id ties across eight shards."""

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

if current_platform().is_ppu:
    from tokenspeed_kernel.ops.sampling.ppu import (
        logprob_topk_partials,
        merge_logprob_topk,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU validation")


@pytest.mark.parametrize(
    "rows,padded,dtype",
    [
        (1, False, torch.bfloat16),
        (1, True, torch.bfloat16),
        (4, False, torch.bfloat16),
        (4, True, torch.bfloat16),
        (4, True, torch.float32),
    ],
)
def test_sharded_tree_top4_replay(rows, padded, dtype):
    width, ranks = 31040, 8
    # Force a partial block with only two real entries and an empty final
    # rank. The invalid columns are positive and would otherwise all win.
    vocab = 6 * width + 8194 if padded else ranks * width
    x = torch.empty(rows, ranks * width, dtype=dtype, device="cuda")

    def propose():
        parts = []
        for rank in reversed(range(ranks)):
            start = rank * width
            parts.append(
                logprob_topk_partials(
                    x[:, start : start + width],
                    4,
                    columns=max(0, min(width, vocab - start)),
                    vocab_start=start,
                )
            )
        # The prepared column gather returns a noncontiguous rank-major view.
        return merge_logprob_topk(torch.stack(parts, dim=1).transpose(0, 1), 4)

    x.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        propose()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, ids = propose()

    generator = torch.Generator().manual_seed(942)
    real = (torch.randn(rows, vocab, generator=generator) * 3).to(dtype)
    ties = torch.full_like(real, -8)
    ties[:, [0, 8192, width, vocab - 1]] = -0.0
    ties[:, [1, 8191, width - 1, width + 17]] = 0.0
    negative = torch.full_like(real, -27)
    negative[:, [3, 1025, width - 1, width, vocab - 2]] = -6.5
    negative[:, -1] = -3.75
    for data in (real, ties, negative, real.flip(1)):
        x.fill_(1e4)
        x[:, :vocab].copy_(data)
        graph.replay()
        dense = data.float()
        order = dense.argsort(dim=1, descending=True, stable=True)[:, :4]
        expected = dense.gather(1, order) - dense.logsumexp(1, keepdim=True)
        torch.testing.assert_close(ids.cpu(), order, rtol=0, atol=0)
        torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=8e-6)


@pytest.mark.parametrize("hidden", [2048, 2560])
def test_tp8_draft_mailboxes_replay(hidden):
    """Exercise all eight senders and receivers on one PPU with mixed row widths."""
    from tokenspeed_kernel_ppu.ops.monokernel.layout import QWEN4, QWEN38
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS
    from tokenspeed_kernel_ppu.ops.monokernel.top4 import (
        tree_top4_merge,
        tree_top4_split,
    )

    # Queue all publications before the receivers. As in a captured decode,
    # mailbox storage and generation counters survive across graph replays.
    layout = QWEN4 if hidden == 2048 else QWEN38
    slots = torch.zeros((8, layout.peer_words), dtype=torch.int64, device="cuda")
    peers = torch.tensor(
        [t.data_ptr() for t in slots], dtype=torch.int64, device="cuda"
    )
    epochs = torch.zeros((8, 4), dtype=torch.int32, device="cuda")
    x = torch.zeros((8, 4, 31040), dtype=torch.bfloat16, device="cuda")

    def issue(rows):
        splits, block = (4, 8192) if rows == 1 else (8, 4096)
        scores = x.new_empty((8, rows, 4), dtype=torch.float32)
        ids = x.new_empty((8, rows, 4), dtype=torch.int64)
        for rank in range(8):
            tree_top4_split[(rows, splits)](
                x[rank],
                peers,
                rank,
                epochs[rank],
                31040,
                31040,
                splits,
                block,
                layout.tree_top4,
                num_warps=8,
            )
        for rank in range(8):
            tree_top4_merge[(rows,)](
                peers,
                rank,
                epochs[rank],
                scores[rank],
                ids[rank],
                splits,
                block,
                layout.tree_top4,
                num_warps=1,
                extern_libs=SYNC_LIBS,
            )
        return scores, ids

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        issue(1)
        issue(4)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [issue(rows) for rows in (1, 4, 4)]

    rng = torch.Generator(device="cuda").manual_seed(253)
    for i in range(6):
        if i == 0:
            x.fill_(-7)
            x[:, :, [0, 4096, 8192, 31039]] = -0.0
            x[:, :, [1, 3, 8191]] = 0.0
        else:
            x.normal_(std=i, generator=rng)
        graph.replay()
        for scores, ids in outputs:
            rows = scores.shape[1]
            parts = [
                logprob_topk_partials(
                    x[r, :rows], 4, columns=31040, vocab_start=r * 31040
                )
                for r in range(8)
            ]
            ref, tokens = merge_logprob_topk(torch.stack(parts), 4)
            torch.testing.assert_close(ids, tokens.expand_as(ids), rtol=0, atol=0)
            torch.testing.assert_close(scores, ref.expand_as(scores), rtol=0, atol=0)
