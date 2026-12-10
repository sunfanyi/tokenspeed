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

"""Whole-row and vocabulary-sharded tree draws must agree, including path penalties."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.sampling import sonic
from tokenspeed_kernel.ops.sampling.sonic import MAX_K, Indicator, SlotState, VocabShard
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU validation")


def scratch(logits):
    return torch.empty(
        (logits.shape[0], sonic.scratchpad_columns(logits.shape[1])),
        dtype=torch.uint32,
        device=logits.device,
    )


class Ranks:
    def __init__(self, logits, state, slots, offsets, ancestors, steps, ranks):
        self.width = logits.shape[1] // ranks
        self.logits = [x.contiguous() for x in logits.split(self.width, dim=1)]
        self.state = state
        self.slots = slots
        self.offsets = offsets
        self.ancestors = ancestors
        self.steps = steps
        self.landing = torch.empty((ranks, logits.shape[0], 2 * MAX_K), device="cuda")
        self.scratch = [scratch(x) for x in self.logits]
        self.config = sonic.pick(self.width, logits.shape[0])

    def shard(self, rank):
        return VocabShard(
            rank * self.width, None, None, self.gather, self.landing[rank]
        )

    def gather(self, pairs):
        for rank in range(1, len(self.logits)):
            sonic.shard_candidates(
                self.logits[rank],
                self.state,
                self.slots,
                self.offsets,
                None,
                self.scratch[rank],
                self.shard(rank),
                self.config,
                False,
                ancestors=self.ancestors,
                steps=self.steps,
            )
        return self.landing

    def draw(self, out):
        return sonic.tree_targets(
            self.logits[0],
            self.state,
            self.slots,
            self.offsets,
            self.steps,
            self.ancestors,
            out,
            self.scratch[0],
            self.config,
            False,
            shard=self.shard(0),
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["topk", "penalties", "whole", "grammar_bias"])
@pytest.mark.parametrize("ranks,vocab,nodes", [(2, 32768, 6), (8, 248320, 16)])
def test_sharded_tree_draws_match_full_rows(dtype, mode, ranks, vocab, nodes):
    torch.manual_seed(572)
    logits = (torch.randn(nodes, vocab, device="cuda") * 2).to(dtype)
    state = SlotState.allocate(3, 1, vocab, 471, "cuda")
    scalars = (
        torch.tensor([[1.0, 0.95, 0.0, 1.0, 0.0, 0.0]] * 3, device="cuda")
        .T.contiguous()
        .to(dtype)
    )
    state = state.with_scalars(scalars)
    state.top_k.fill_(20)
    params = dict(temperature=1.0, top_k=20, top_p=0.95)
    ancestors = torch.full((nodes, 7), -1, dtype=torch.int32, device="cuda")
    depths = (torch.arange(nodes, device="cuda") % 6).int()
    for row in range(nodes):
        for j in range(row % 6):
            ancestors[row, j] = (j * 4441 + row * 313) % vocab
    if mode == "whole":
        params = {}
        state.top_k.fill_(MAX_K)
        state.top_p.fill_(1.0)
    if mode == "penalties":
        params.update(multiplicative=1.3, frequency=0.4, presence=0.2)
        state.repetition.fill_(1.3)
        state.frequency.fill_(0.4)
        state.presence.fill_(0.2)
        head = logits.float().topk(64, dim=-1).indices
        state.context_counts[1, head.flatten()[::3]] = 1
        state.decode_counts[1, head.flatten()[1::3]] = 2
        ancestors[:, 0] = head[:, 0].int()
    if mode == "grammar_bias":
        params.update(grammar=True, logit_bias=True)
        state.grammar.fill_(0x55555555)
        state.logit_bias[1, ::211] = 3.0
    state.indicators.fill_(int(Indicator.from_params(**params)))
    slots = torch.ones(nodes, dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, 50000, 0], device="cuda", dtype=torch.int64)
    full_out = torch.empty(nodes, 1, device="cuda", dtype=torch.int32)
    shard_out = torch.empty_like(full_out)
    full_scratch = scratch(logits)
    shards = Ranks(logits, state, slots, offsets, ancestors, depths, ranks)
    before = state.decode_counts.clone()
    for step in range(4):
        offsets[1] = 50000 + step * 13
        sonic.tree_targets(
            logits,
            state,
            slots,
            offsets,
            depths,
            ancestors,
            full_out,
            full_scratch,
            sonic.pick(vocab, nodes),
            False,
        )
        shards.draw(shard_out)
        torch.testing.assert_close(shard_out, full_out, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        shards.draw(shard_out)
    graph.replay()
    torch.testing.assert_close(shard_out, full_out, atol=0, rtol=0)
    torch.testing.assert_close(state.decode_counts, before, atol=0, rtol=0)


def test_tree_ancestor_offset_past_int32():
    # Only three int32 cells at far-apart offsets are touched, not the 8 GiB gap.
    vocab = 4096
    stride = (1 << 30) + 16
    storage = torch.empty(2 * stride + 1, device="cuda", dtype=torch.int32)
    ancestors = storage.as_strided((3, 1), (stride, 1))
    ancestors.copy_(torch.tensor([[3], [7], [3]], device="cuda", dtype=torch.int32))
    logits = torch.zeros(3, vocab, device="cuda", dtype=torch.float32)
    logits[:, 3] = 4.0
    logits[:, 7] = 3.0
    state = SlotState.allocate(3, 1, vocab, 42, "cuda")
    scalars = torch.tensor(
        [[1.0, 1.0, 0.0, 1.0, 2.0, 0.0]] * 3, device="cuda"
    ).T.contiguous()
    state = state.with_scalars(scalars)
    state.indicators.fill_(int(Indicator.from_params(top_k=1, frequency=2.0)))
    slots = torch.ones(3, device="cuda", dtype=torch.int64)
    offsets = torch.tensor([0, 50000, 0], device="cuda", dtype=torch.int64)
    steps = torch.zeros(3, device="cuda", dtype=torch.int32)
    expected = torch.tensor([[7], [3], [7]], device="cuda", dtype=torch.int32)
    output = torch.empty_like(expected)
    sonic.tree_targets(
        logits,
        state,
        slots,
        offsets,
        steps,
        ancestors,
        output,
        scratch(logits),
        sonic.pick(vocab, 3),
        False,
    )
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    ranks = Ranks(logits, state, slots, offsets, ancestors, steps, 2)
    ranks.draw(output)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
