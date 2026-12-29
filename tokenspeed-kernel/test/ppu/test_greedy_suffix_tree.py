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


"""Verify deterministic suffix forks and the accepted target path on replay."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton.draft_tree import extend_copy_branch
from tokenspeed_kernel.ops.sampling.triton.tree_verify import verify_tree

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires device graph capture"
)


def test_greedy_history_is_a_proposal_only():
    def tensor(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    history = torch.zeros((4, 1024), device="cuda", dtype=torch.int32)
    # Two identical 6-grams straddle a tile boundary. The more recent
    # continuation disagrees with the draft after token 108.
    for end in (9, 511, 900):
        history[2, end - 5 : end + 1] = tensor(range(101, 107))
    history[2, 10:25] = tensor([107, 301] + list(range(500, 513)))
    history[2, 512:527] = tensor(range(107, 122))
    slots = tensor([2, 1])
    frontier = tensor([900, 900])
    tokens = tensor([[106, 107, 108, 301, 302, 303] + list(range(400, 410))] * 2)
    parents = tensor([[-1, 0, 1, 2, 3, 4, 2, 6, 1, 8, 9, 0, 11, 12, 13, 0]] * 2)
    proposal = torch.empty_like(tokens)
    edges = torch.empty_like(parents)
    choices = tensor([list(range(107, 123))] * 2)
    output = torch.empty_like(tokens)
    length = torch.empty_like(frontier)
    path = torch.empty_like(parents)

    def step():
        proposal.copy_(tokens)
        edges.copy_(parents)
        extend_copy_branch(history, slots, frontier, proposal, edges, None, 6)
        verify_tree(output.view(-1), length, path, proposal, edges, choices.view(-1))

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    assert proposal[0].tolist() == list(range(106, 117)) + [301, 302, 303, 405, 409]
    assert edges[0].tolist() == list(range(-1, 10)) + [2, 11, 12, 0, 0]
    assert length.tolist() == [11, 3]
    assert path[0].tolist() == list(range(11)) + [-1] * 5
    assert output[0, :11].tolist() == list(range(107, 118))
    torch.testing.assert_close(proposal[1], tokens[1])
    torch.testing.assert_close(edges[1], parents[1])

    # A target disagreement follows the retained MTP path, then a bonus.
    choices[0, 2] = 301
    choices[0, 11:14] = tensor([302, 303, 700])
    graph.replay()
    assert path[0, :6].tolist() == [0, 1, 2, 11, 12, 13]
    assert output[0, :6].tolist() == [107, 108, 301, 302, 303, 700]
    assert length[0].item() == 6

    # A mixed Sonic pool still bypasses suffix lookup on its K=1 row.
    slots[1] = 1
    history[1].copy_(history[2])
    proposal.copy_(tokens)
    edges.copy_(parents)
    extend_copy_branch(
        history, slots, frontier, proposal, edges, tensor([1, 20, 1, 1]), 6
    )
    torch.testing.assert_close(proposal[0], tokens[0])
    assert proposal[1, :11].tolist() == list(range(106, 117))
    history[1].zero_()

    # Neither isolated request history nor uncommitted tokens may feed a fork.
    slots[0] = 1
    history[1, 895:901] = history[2, 895:901]
    history[1, 910:931] = history[2, 506:527]
    graph.replay()
    torch.testing.assert_close(proposal, tokens)
    torch.testing.assert_close(edges, parents)
