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

"""Check child ranking and hidden-row handoff across repeated graph launches."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton.draft_tree import draft_tree_expand
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU validation")


@pytest.mark.parametrize("k,hidden", [(2, 2049), (3, 512), (4, 8192)])
def test_draft_tree_lanes(k, hidden):
    torch.manual_seed(146)
    bs = 3
    start = k + k**2
    slots = 2 * k**2 + k
    device = "cuda"
    children = torch.arange(bs * k**2, device=device).view(bs, k**2)
    child_scores = torch.empty_like(children, dtype=torch.float32)
    hidden_src = torch.randn(bs * k, hidden + 7, dtype=torch.bfloat16, device=device)
    hidden_dst = torch.empty_like(hidden_src)
    entries = torch.empty((bs, slots), dtype=torch.int64, device=device)
    tokens, depths = torch.empty_like(entries), torch.empty_like(entries)
    scores = torch.empty_like(entries, dtype=torch.float32)
    parent = torch.empty((bs, k), dtype=torch.int64, device=device)
    prior = torch.empty_like(parent, dtype=torch.float32)
    masks = torch.empty_like(parent)

    def issue():
        return draft_tree_expand(
            child_scores,
            children,
            prior,
            parent,
            scores,
            entries,
            depths,
            tokens,
            start=start,
            depth=3,
            next_lanes=(masks, hidden_src[:, :hidden], hidden_dst[:, :hidden]),
        )

    def prepare():
        child_scores.copy_(-torch.rand_like(child_scores))
        child_scores[0].zero_()
        child_scores[1, ::2] = float("nan")
        prior.zero_()
        parent.copy_(torch.arange(k, device=device) + k)
        masks.copy_(1 << torch.arange(k, device=device))
        hidden_dst.fill_(-4)

    prepare()
    issue()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        winners = issue()
    for _ in range(3):
        prepare()
        g.replay()
        clean = child_scores.nan_to_num(nan=-torch.inf)
        indices = clean.argsort(dim=1, descending=True, stable=True)[:, :k]
        src = indices // k
        torch.testing.assert_close(parent, indices + start)
        torch.testing.assert_close(winners, children.gather(1, indices))
        torch.testing.assert_close(prior, clean.gather(1, indices), rtol=0, atol=0)
        torch.testing.assert_close(scores[:, start:], clean, rtol=0, atol=0)
        torch.testing.assert_close(tokens[:, start:], children)
        expected = children[:1] // k + k
        torch.testing.assert_close(entries[:, start:], expected.expand(bs, -1))
        assert (depths[:, start:] == 3).all()
        own = 1 << (2 * k + torch.arange(k, device=device))
        torch.testing.assert_close(masks, (1 << src) | own)
        rows = (torch.arange(bs, device=device)[:, None] * k + src).flatten()
        torch.testing.assert_close(
            hidden_dst[:, :hidden], hidden_src[rows, :hidden], rtol=0, atol=0
        )
        assert (hidden_dst[:, hidden:] == -4).all()


def test_tp8_plan_keeps_verified_frontier_and_lane_slots():
    from tokenspeed_kernel.ops.sampling.triton.draft_tree import (
        tp8_seed_tree,
        tp8_tree_plan,
    )

    valid = torch.tensor([0, 50000, 65531], dtype=torch.int32, device="cuda")
    slots = torch.tensor([1], dtype=torch.int64, device="cuda")
    accepted = torch.tensor([1], dtype=torch.int32, device="cuda")
    output = torch.arange(110, 126, dtype=torch.int32, device="cuda")
    ids = torch.tensor([[13, 14, 15, 16]], dtype=torch.int64, device="cuda")
    scores = torch.tensor([[0.0, -0.5, -1.0, -float("inf")]], device="cuda")

    def table(width, dtype=torch.int64):
        return torch.full((2, width), -9, dtype=dtype, device="cuda")

    tables = (
        table(68, torch.float32),
        table(68),
        table(68),
        table(68),
        table(4, torch.float32),
        table(4),
        table(4),
        table(1, torch.int32),
        table(1, torch.int32),
    )

    def issue():
        plan = tp8_tree_plan(valid, slots, accepted, output)
        tp8_seed_tree(scores, ids, plan.frontier, *tables)
        return plan

    issue()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan = issue()
    for n in range(1, 17):
        slot = 1 + n % 2
        slots.fill_(slot)
        accepted.fill_(n)
        graph.replay()
        base = valid[slot].item() + n
        assert plan.gather_ids.item() == n - 1
        assert plan.frontier.item() == base
        assert plan.window.tolist() == [[109 + n] * 16]
        assert plan.positions.tolist() == [[base + i] * 4 for i in range(4)]
        assert plan.starts.tolist() == [base + 4 * i for i in range(4)]
        assert tables[0][0, :4].tolist() == tables[4][0].tolist() == scores[0].tolist()
        assert tables[1][0, :4].tolist() == ids[0].tolist()
        assert tables[2][0, :4].tolist() == [-1] * 4
        assert tables[3][0, :4].tolist() == [1] * 4
        assert tables[5][0].tolist() == [0, 1, 2, 3]
        assert tables[6][0].tolist() == [1, 2, 4, 8]
        assert tables[7][0].item() == base
        assert tables[8][0].item() == base + 16
        for t in tables:
            assert (t[1] == -9).all()
            assert (t[0, 4:] == -9).all()


def test_tp8_plan_appends_only_the_verified_rows():
    from tokenspeed_kernel.ops.sampling.triton.draft_tree import (
        append_proposal_history,
        tp8_tree_plan,
    )

    def ints(data):
        return torch.tensor(data, dtype=torch.int32, device="cuda")

    valid = ints([2, 27, 0])
    slots = ints([1]).long()
    write = ints([0]).long()
    inputs = ints(list(range(150, 166)))
    output = ints(list(range(220, 236)))
    accepted = ints([1])
    old = torch.full((3, 43), -2, dtype=torch.int32, device="cuda")
    new = torch.empty_like(old)
    empty = ints([])

    def issue():
        plan = tp8_tree_plan(
            valid, slots, accepted, output, append=(new, write, inputs)
        )
        append_proposal_history(
            old, write, inputs, empty, empty, plan.frontier, accepted, output, 16
        )

    issue()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        issue()
    for n in range(1, 17):
        for destination in [0, 1, 2]:
            accepted.fill_(n)
            write.fill_(destination)
            old.fill_(-3)
            new.fill_(-3)
            graph.replay()
            torch.testing.assert_close(old, new, rtol=0, atol=0)
            if destination == 2:
                assert (new == -3).all()
            else:
                assert new[destination, 27].item() == 150
                assert new[destination, 28 : 28 + n].tolist() == list(
                    range(220, 220 + min(15, n))
                )


def test_tp8_parent_destination():
    from tokenspeed_kernel.ops.sampling.triton.draft_tree import draft_tree_finalize

    scores = -torch.arange(68, device="cuda", dtype=torch.float32).view(1, 68)
    ids = torch.arange(68, device="cuda", dtype=torch.int64).view(1, 68)
    parent = torch.zeros_like(ids)
    parent[:, :4] = -1
    depths = torch.where(parent == -1, 1, 2)
    root = torch.tensor([100], device="cuda", dtype=torch.int32)
    buf = torch.full((2, 16), -456, dtype=torch.int32, device="cuda")
    y, p = draft_tree_finalize(
        scores,
        parent,
        depths,
        ids,
        root,
        num_nodes=16,
        max_depth=5,
        rank_bits=6,
        parent_out=buf[:1],
    )
    assert p.data_ptr() == buf.data_ptr()
    assert p[0].tolist() == [-1, 0] + [1] * 11 + [0] * 3
    assert y[0].tolist() == [100, 0] + list(range(4, 15)) + [1, 2, 3]
    assert buf[1].tolist() == [-456] * 16
