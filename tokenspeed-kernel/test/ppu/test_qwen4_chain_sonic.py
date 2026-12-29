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

"""Check PPU TP8 chain draws with the same inputs and Philox offsets."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    sonic,
    vocab_shard_draft_record,
    vocab_shard_draft_stats,
)
from tokenspeed_kernel.ops.sampling.triton import DRAFT_SAMPLE_OFFSET_SALT
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="PPU chain test")


@pytest.mark.parametrize("width", [4, 6])
def test_step_counter_from_lengths(width):
    # Compare every field, including Gumbel argmax IDs and softmax partials.
    torch.manual_seed(904)
    lengths = torch.tensor([0, 61821, 50001], device="cuda", dtype=torch.int32)
    slots = torch.tensor([1], device="cuda", dtype=torch.int64)
    seed = torch.tensor([0, 42, 91], device="cuda", dtype=torch.int64)
    temp = torch.tensor([1.0, 1.0, 0.71], device="cuda")
    logits = torch.randn((1, 31040), device="cuda", dtype=torch.bfloat16)
    logits[0, 391] = -torch.inf
    outs = torch.empty(2, 1, 128, device="cuda")
    for step in range(width - 1):
        slots.fill_(1 + step % 2)
        lengths.add_(31)
        bias = DRAFT_SAMPLE_OFFSET_SALT + step
        for rank in range(8):
            args = (logits, 31040 * rank, slots, temp, seed)
            vocab_shard_draft_stats(
                *args,
                lengths.long() * width + bias,
                outs[0],
                logit_scale=None,
                softcap=None,
            )
            vocab_shard_draft_stats(
                *args,
                lengths,
                outs[1],
                logit_scale=None,
                softcap=None,
                batch_offset=(width, bias),
            )
            torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)


@pytest.mark.parametrize("width", [4, 6])
def test_chain_shard_rejection(width):
    # Simulate all ranks on one accelerator. Include cross-shard ties and
    # a distribution with guaranteed accepted prefixes and rejected tails.
    torch.manual_seed(132)
    cols, k = 31040, sonic.MAX_K
    vocab = cols * 8
    dev = "cuda"
    state = sonic.SlotState.allocate(3, width, vocab, 42, dev)
    scalars = torch.tensor(
        [[1.0, 0.95, 0.0, 1.0, 0.0, 0.0]] * 3, device=dev, dtype=torch.bfloat16
    )
    state = state.with_scalars(scalars.T.contiguous())
    state.indicators.fill_(
        int(sonic.Indicator.from_params(top_k=20, top_p=0.95, greedy_draft=False))
    )
    state.top_k.fill_(20)
    slots = torch.ones((1,), device=dev, dtype=torch.int64)
    offsets = torch.tensor([0, 50001, 0], device=dev, dtype=torch.int64)
    logits = torch.randn(width, vocab, device=dev, dtype=torch.bfloat16)
    ids = torch.arange(width, device=dev) * cols + 93
    row = torch.arange(width, device=dev)
    logits[row, ids] = 40
    logits[-1, ::970] = 12
    gathered = torch.empty(8, width, 3 * k, device=dev)
    scratch = torch.empty(
        (width, sonic.scratchpad_columns(vocab)), device=dev, dtype=torch.uint32
    )
    local = sonic.pick(cols, width)
    logits_by_rank = [t.contiguous() for t in logits.split(cols, dim=1)]
    q = torch.zeros(3, width - 1, vocab, device=dev)

    def shard(rank):
        return sonic.VocabShard(rank * cols, None, None, gather, gathered[rank])

    def gather(pairs):
        for r in range(1, 8):
            sonic.shard_candidates(
                logits_by_rank[r],
                state,
                slots,
                offsets,
                proposals,
                scratch,
                shard(r),
                local,
                False,
                draft_probs=q_by_rank[r],
            )
        return gathered

    def verify(sharded):
        proposed = proposals.clone()
        accepted = torch.empty(1, 1, device=dev, dtype=torch.int32)
        p = torch.empty((width, k), device=dev)
        idx = torch.empty_like(p, dtype=torch.int32)
        q_out = torch.empty_like(p)
        state.decode_counts.zero_()
        sonic.verify(
            logits_by_rank[0] if sharded else logits,
            state,
            slots,
            offsets,
            proposed,
            accepted,
            scratch,
            p,
            idx,
            local if sharded else sonic.pick(vocab, width),
            False,
            shard=shard(0) if sharded else None,
            draft_probs=q_by_rank[0] if sharded else q,
            reject_threshold=2.0,
            candidate_drafts=q_out if sharded else None,
        )
        return accepted, proposed, p, idx, state.decode_counts.clone(), q_out

    for prefix in range(width + 1):
        proposals = ids[None, :].int().clone()
        if prefix < width - 1:
            proposals[0, prefix] += 1
        q.zero_()
        q[1, row[:-1], proposals[0, :-1].long()] = 1.0
        if prefix == width:
            # Dense q on every shard, with less concentrated target logits.
            logits[row, ids] = 4.0
            logits_by_rank = [t.contiguous() for t in logits.split(cols, dim=1)]
            q[1].copy_(torch.softmax(logits[:-1].float(), -1))
            proposals[0, :-1] = torch.multinomial(q[1], 1).view(-1).int()
        q_by_rank = [t.contiguous() for t in q.split(cols, dim=2)]
        whole = verify(False)
        sharded = verify(True)
        for a, b in zip(whole[:-1], sharded[:-1], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        if prefix < width:
            assert sharded[0].item() == prefix
        got = sharded[-1][:-1]
        torch.testing.assert_close(
            got, torch.gather(q[1], 1, sharded[3][:-1].long()), rtol=0, atol=0
        )
        assert sharded[-1][-1].count_nonzero().item() == 0
        offsets[1] += 11

    # Reuse the very same shard-local q buffers after a partial rejection.
    # Drive the step counter with the committed frontier across both rounds.
    lengths = offsets.int().clone()
    logits[row, ids] = 48.0
    logits_by_rank = [t.contiguous() for t in logits.split(cols, dim=1)]
    stats = torch.empty((8, 1, 128), device=dev)
    sampled = torch.empty((8, 1), device=dev, dtype=torch.int32)
    for cut in (1, width - 2):
        for step in range(width - 1):
            scores = torch.randn(1, vocab, device=dev, dtype=torch.bfloat16)
            if step <= cut:
                scores[0, ids[step] + int(step == cut)] = 48.0
            chunks = scores.split(cols, dim=-1)
            for r in range(8):
                vocab_shard_draft_stats(
                    chunks[r],
                    r * cols,
                    slots,
                    state.temperature,
                    state.seeds,
                    lengths,
                    stats[r],
                    logit_scale=None,
                    softcap=None,
                    batch_offset=(width, DRAFT_SAMPLE_OFFSET_SALT + step),
                )
            for r in range(8):
                vocab_shard_draft_record(
                    chunks[r],
                    stats,
                    r * cols,
                    slots,
                    slots,
                    state.temperature,
                    state.top_k,
                    q_by_rank[r][:, step],
                    sampled[r],
                    logit_scale=None,
                    softcap=None,
                    sentinel=3.0,
                )
            assert (sampled == sampled[0]).all()
            proposals[0, step] = sampled[0, 0]
            q[1, step].copy_(torch.cat([x[1, step] for x in q_by_rank]))
            torch.testing.assert_close(
                q[1, step], scores[0].float().softmax(0), rtol=3.0e-5, atol=1.0e-8
            )
        whole = verify(False)
        sharded = verify(True)
        for a, b in zip(whole[:-1], sharded[:-1], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert sharded[0].item() == cut
        assert sharded[1][0, cut].item() == ids[cut].item()
        lengths[1] += sharded[0].item() + 1
        offsets[1] = lengths[1]

    # Force an A proposal. With p=(1/2,1/2) and q=(0.8,0.2), a rejected A
    # must be replaced by B, even though a fresh draw from p could be A.
    a, b = 51, cols * 7 + 231
    logits[0].fill_(-torch.inf)
    logits[0, a] = logits[0, b] = 8.0
    logits_by_rank = [t.contiguous() for t in logits.split(cols, dim=1)]
    proposals[0, 0] = a
    q[1, 0].zero_()
    q[1, 0, a] = 0.8
    q[1, 0, b] = 0.2
    q_by_rank = [t.contiguous() for t in q.split(cols, dim=2)]
    rejected = 0
    for step in range(48):
        offsets[1] = 60000 + step
        whole = verify(False)
        sharded = verify(True)
        torch.testing.assert_close(whole[0], sharded[0], rtol=0, atol=0)
        torch.testing.assert_close(whole[1], sharded[1], rtol=0, atol=0)
        if sharded[0].item() == 0:
            rejected += 1
            assert sharded[1][0, 0].item() == b
    assert 0 < rejected < 48

    # An uninitialized slot carries the no-proposal sentinel. It must
    # reject A even when A has all the target mass.
    q[1].fill_(3.0)
    q_by_rank = [t.contiguous() for t in q.split(cols, dim=2)]
    logits[0, b] = -torch.inf
    logits_by_rank = [t.contiguous() for t in logits.split(cols, dim=1)]
    for sharded in (True, False):
        accepted, result, *_ = verify(sharded)
        assert accepted.item() == 0
        assert result[0, 0].item() == a


def test_flash_next_draft_head_replay():
    """Switch between INT8 and BF16 in the same captured proposal graph."""
    from tokenspeed_kernel_ppu.ops.monokernel.draft import (
        ActiveProposal,
        pack_proposal,
        project_proposal,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

    # Both scales are exactly one. The last column rounds to zero only in
    # INT8. The other column exercises the activation's rounding residual.
    weight = torch.zeros((31040, 2560), device="cuda", dtype=torch.bfloat16)
    row = torch.arange(len(weight), device="cuda")
    col = row % 2559
    weight[row, col] = 127
    weight[:, -1] = 0.25
    x = (torch.arange(2560, device="cuda") % 7 - 3 + 0.25).bfloat16()
    x[-1] = 127
    expected = 127 * x[col].float()
    head = pack_proposal(weight, pack_matrix(weight))
    slots = torch.tensor([1], device="cuda", dtype=torch.int64)
    k = torch.tensor([1, 20], device="cuda", dtype=torch.int32)
    active = ActiveProposal(head, slots, k)
    scratch = FlashNext.allocate_scratch("cuda", rows=6)
    out = weight.new_empty(31040)
    project_proposal(x, active, scratch, out, unroll=8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project_proposal(x, active, scratch, out, unroll=8)
    for top_k in (1, 2, 32, 33, 20, 0):
        k[1] = top_k
        graph.replay()
        ref = expected if 2 <= top_k <= 32 else expected + 127 * 0.25
        torch.testing.assert_close(out, ref.bfloat16(), atol=0, rtol=0)
