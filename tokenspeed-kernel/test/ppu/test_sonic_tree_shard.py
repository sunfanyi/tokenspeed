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

from typing import NamedTuple

import pytest
import torch
from tokenspeed_kernel.ops.sampling import sonic
from tokenspeed_kernel.ops.sampling.sonic import MAX_K, Indicator, SlotState, VocabShard
from tokenspeed_kernel.platform import current_platform

if current_platform().is_ppu:
    from tokenspeed_kernel.ops.sampling import ppu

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


@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_tied_bf16_tree_draws_across_shards(ranks):
    width, rows = 4096, 16
    vocab = ranks * width
    logits = torch.full(
        (rows, vocab), -float("inf"), device="cuda", dtype=torch.bfloat16
    )
    logits[:, ::width] = -2.0
    logits[:, 3::width] = -2.0
    logits[::2, 180:400] = -2.0
    state = SlotState.allocate(2, 1, vocab, 163, "cuda")
    state.top_k.fill_(20)
    state.top_p.fill_(0.95)
    state.indicators.fill_(int(Indicator.from_params(top_k=20, top_p=0.95)))
    slots = torch.ones(rows, dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, 50000], device="cuda", dtype=torch.int64)
    ancestors = torch.full((rows, 15), -1, dtype=torch.int32, device="cuda")
    depths = torch.arange(rows, device="cuda", dtype=torch.int32)
    shards = Ranks(logits, state, slots, offsets, ancestors, depths, ranks)
    full = torch.empty(rows, 1, device="cuda", dtype=torch.int32)
    actual = torch.empty_like(full)
    workspace = scratch(logits)
    for step in range(4):
        offsets[1] = 50000 + step * 23
        sonic.tree_targets(
            logits,
            state,
            slots,
            offsets,
            depths,
            ancestors,
            full,
            workspace,
            sonic.pick(vocab, rows),
            False,
        )
        shards.draw(actual)
        torch.testing.assert_close(actual, full, atol=0, rtol=0)


class _Pools(NamedTuple):
    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    seed: torch.Tensor


@pytest.mark.parametrize("step", range(5))
def test_tp8_shared_proposal_matches_depth_draw(step):
    """Shared alternatives cannot displace the row's own top-p draw."""
    vocab = 4096
    rows, beam = (4, 3) if step else (1, 1)
    ids = torch.tensor([[17, 53, 119, 149]] * rows, device="cuda")
    scores = torch.tensor([[0.0, -0.75, -1.5, -4.0]] * rows, device="cuda")
    logits = torch.full((rows, vocab), -100.0, device="cuda")
    logits.scatter_(1, ids, scores)
    state = SlotState.allocate(2, 1, vocab, 42, "cuda")
    state = state.with_scalars(
        torch.tensor(
            [[1.0, 0.95, 0.0, 1.0, 0.0, 0.0]] * 2, device="cuda"
        ).T.contiguous()
    )
    state.top_k.fill_(20)
    state.indicators.fill_(int(Indicator.from_params(top_k=20, top_p=0.95)))
    pools = _Pools(state.temperature, state.top_k, state.top_p, state.seeds)
    slot = torch.ones(1, dtype=torch.int64, device="cuda")
    frontier = torch.tensor([50000], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 50001], dtype=torch.int64, device="cuda")
    steps = torch.full((rows,), step, dtype=torch.int32, device="cuda")
    paths = torch.full((rows, 15), -1, dtype=torch.int32, device="cuda")
    expected = torch.empty((rows, 1), dtype=torch.int32, device="cuda")
    for _ in range(8):
        sonic.tree_targets(
            logits,
            state,
            slot.repeat(rows),
            offsets,
            steps,
            paths,
            expected,
            scratch(logits),
            sonic.pick(vocab, rows),
            False,
        )
        args = scores, ids, slot, frontier, pools, step, 4, beam
        scores_new, proposed = ppu.tp8_tree_proposal(*args)
        _, old = ppu.tree_proposal(*args)
        assert torch.equal(proposed[:, 0], expected.flatten().long())
        assert torch.equal(proposed[:, 0], old[:, 0])
        assert torch.equal(proposed.sort(1).values, ids)
        assert torch.isfinite(scores_new[:beam]).all()
        if step:
            assert torch.isneginf(scores_new[beam:]).all()
        frontier.add_(59)
        offsets.add_(59)


def test_tp8_shared_proposal_caps_outside_winner_on_replay():
    """An out-of-nucleus token can be a tempting backup, never the first draw."""
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    frontier = torch.tensor([50000], dtype=torch.int32, device="cuda")
    pools = _Pools(
        torch.ones(1, device="cuda"),
        torch.tensor([20], dtype=torch.int32, device="cuda"),
        torch.tensor([0.95], device="cuda"),
        torch.tensor([42], device="cuda"),
    )
    # The first token has more than 95% of the four-token mass.
    scores = torch.tensor([[0.0, -4.0, -4.1, -4.25]], device="cuda")
    ids = torch.tensor([[11, 17, 53, 109]], device="cuda")
    all_tokens = pools._replace(top_p=torch.ones_like(pools.top_p))

    def sample():
        uncapped = ppu.tree_proposal(scores, ids, slot, frontier, all_tokens, 0, 4, 1)
        args = scores, ids, slot, frontier, pools, 0, 4, 1
        old = ppu.tree_proposal(*args)
        new = ppu.tp8_tree_proposal(*args)
        return uncapped, old, new

    sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        (_, open_ids), old, new = sample()
    snapshots = []
    for _ in range(256):
        frontier.add_(31)
        graph.replay()
        snapshots.append(
            (open_ids.clone(), old[1].clone(), new[1].clone(), new[0].clone())
        )
    free, original, proposed, priorities = (torch.cat(part) for part in zip(*snapshots))
    outside = free[:, 0] != 11
    assert outside.any()
    assert (proposed[:, 0] == 11).all()
    assert (proposed[:, 1:] != original[:, 1:]).any()
    # A 0.5 cap before the existing factor of 1.5 gives a 0.75 margin.
    gap = priorities[outside, 0] - priorities[outside, 1]
    torch.testing.assert_close(gap, torch.full_like(gap, 0.75), atol=2e-5, rtol=0)
    for limit, temperature in [(1, 1.0), (2, 1.0), (3, 1.0), (20, 0.0)]:
        pools.top_k.fill_(limit)
        pools.temperature.fill_(temperature)
        graph.replay()
        torch.testing.assert_close(new, old, atol=0, rtol=0)


def test_tp8_shared_proposal_rejects_wrong_geometry():
    state = SlotState.allocate(1, 1, 4096, 42, "cuda")
    pools = _Pools(state.temperature, state.top_k, state.top_p, state.seeds)
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    frontier = torch.tensor([50000], dtype=torch.int32, device="cuda")
    for pool, k, step, beam in [(8, 4, 0, 1), (4, 2, 0, 1), (4, 4, 5, 3), (4, 4, 2, 4)]:
        scores = torch.zeros((4 if step else 1, pool), device="cuda")
        with pytest.raises(ValueError, match="5/4/16"):
            ppu.tp8_tree_proposal(
                scores, scores.long(), slot, frontier, pools, step, k, beam
            )
