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


"""Run with torchrun --standalone --nproc-per-node=8 -m pytest on one PPU host."""

import torch
import torch.distributed as dist


def test_flash_next_proposal_exchange(qwen_tp8_device):
    """Compare IPC replay with an actual all-gather, including the recorded q."""
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import ppu_proposal, tp8
    from tokenspeed_kernel.ops.sampling.triton.vocab_shard_draft import (
        VocabShardDraftInputs,
    )

    device = qwen_tp8_device
    rank = device.index
    run = tp8.for_hidden_size(2560).TP8Decode(dist.group.WORLD, device)
    first = rank * 31040

    def full(shape, value=0, dtype=torch.float32):
        return torch.full(shape, value, device=device, dtype=dtype)

    inputs = VocabShardDraftInputs(
        slots=full((1,), 1, torch.int64),
        writes=full((1,), 2, torch.int64),
        temperature=full((3,), 0.8),
        top_k=full((3,), 20, torch.int32),
        top_p=full((3,), 0.95),
        seed=full((3,), 49, torch.int64),
        frontier=full((3,), 50001, torch.int32),
        offsets=full((3,), 0, torch.int64),
        stats=full((1, 128)),
        landing=full((8, 128)),
        draft_probs=full((3, 5, 31040), -1),
        out=full((1,), 0, torch.int32),
        sentinel=3.0,
        spec_num_tokens=6,
        ranks=8,
    )
    x = full((1, 31040), -10, torch.bfloat16)
    # Cross-shard ties and a state-write slot different from the slot being read.
    x[0, :5] = 2

    def exchange():
        return ppu_proposal.exchange_candidates(
            x, first, inputs, 2, run.peers, rank, run.sample_epoch
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        exchange()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            exchange()
        for k in (20, 1, 33, 32, 0):
            inputs.top_k[1] = k
            inputs.frontier[1].add_(1)
            packet = ppu_proposal.prepare_candidates(x, first, inputs, 2)
            dist.all_gather_into_tensor(inputs.landing, packet)
            expected = ppu_proposal.finish_candidates(
                x, first, inputs, 2, inputs.landing.view(8, 1, 128)
            ).clone()
            expected_q = inputs.draft_probs[2, 2].clone()
            inputs.draft_probs[2, 2].fill_(-1)
            inputs.out.fill_(-1)
            graph.replay()
            torch.testing.assert_close(inputs.out, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                inputs.draft_probs[2, 2], expected_q, atol=0, rtol=0
            )
            assert torch.all(inputs.draft_probs[1, 2] == -1)
    torch.cuda.synchronize()
    dist.barrier()
