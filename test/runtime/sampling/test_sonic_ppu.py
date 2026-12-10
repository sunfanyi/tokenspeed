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

"""Exercise the registered PPU Sonic backend with real device operations."""

import math
from test.runtime.sampling import test_sonic_backend as contract
from test.runtime.sampling import test_sonic_draft_probs as proposal

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.registry import get_sampling_backend_class
from tokenspeed.runtime.utils.server_args import ServerArgs

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_ppu),
    reason="PPU device coverage",
)


def test_registered_chain_verifies_and_replays():
    args = ServerArgs(model="unused", sampling_backend="sonic")
    backend = get_sampling_backend_class(args)(contract._make_config())
    params = [contract._greedy_sp("ppu", seed=42)]
    slots = contract._prepare(backend, params, n=4, slots=[1])
    logits = torch.full((4, contract.VOCAB), -5.0, device="cuda", dtype=torch.bfloat16)
    logits[:, 7] = 5.0
    candidates = torch.full((1, 4), 7, dtype=torch.int32, device="cuda")
    info = contract._info(slots, drafts=candidates)
    output = LogitsProcessorOutput(next_token_logits=logits)
    eager, count = backend.verify(output, info, candidates, tree=None)
    torch.testing.assert_close(eager, torch.full_like(eager, 7), rtol=0, atol=0)
    assert count.tolist() == [4]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed, replay_count = backend.verify(output, info, candidates, tree=None)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, torch.full_like(replayed, 7), rtol=0, atol=0)
    assert replay_count.tolist() == [4]


@pytest.mark.parametrize("kind", ["close", "unrelated"])
def test_registered_rejection_follows_target(kind):
    torch.manual_seed(31)
    row, probs = proposal._target()
    q = (
        torch.softmax(row.float() + torch.randn(proposal.VOCAB) * 0.7, -1)
        if kind == "close"
        else torch.softmax(torch.randn(proposal.VOCAB) * 2, -1)
    )
    draft_probs = torch.zeros(
        proposal.POOL + 1, proposal.N, proposal.VOCAB, device="cuda"
    )
    draft_probs[:, 0] = q.cuda()
    draws = torch.multinomial(q, proposal.ITERS * proposal.BS, replacement=True).view(
        proposal.ITERS, proposal.BS
    )
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=proposal.BS,
        max_draft_tokens_per_req=proposal.N,
        max_req_pool_size=proposal.POOL,
        vocab_size=proposal.VOCAB,
        device="cuda",
    )
    backend = get_sampling_backend_class(
        ServerArgs(model="unused", sampling_backend="sonic")
    )(config)
    counts, accepted = proposal._verify_many(
        backend, proposal._prepare(backend), row, draft_probs, draws.int().cuda()
    )
    total = proposal.ITERS * proposal.BS
    assert counts[probs == 0].sum().item() == 0
    assert abs(proposal._chi2_deviate(counts, probs, total)) < 5
    expected = torch.minimum(probs, q).sum().item()
    spread = 4 * math.sqrt(expected * (1 - expected) / total) + 0.01
    assert abs(accepted / total - expected) < spread


def test_no_recompilation_for_live_slot_offsets():
    proposal.test_draft_prob_verify_compiles_nothing_after_warm_up()
