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

"""Real Sonic backend tree verification; only the unavailable TP transport is simulated."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.ops.sampling import sonic
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_ppu),
    reason="PPU tree sampler validation",
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_backend_sharded_tree_matches_whole_counts_and_paths(
    monkeypatch, dtype, temperature
):
    monkeypatch.syspath_prepend(
        Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test"
    )
    from ppu.test_sonic_tree_shard import Ranks

    vocab = 4096
    bs = 2
    nodes = 5
    ranks = 4
    cfg = dict(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=bs,
        max_draft_tokens_per_req=nodes,
        draft_tree=True,
        max_req_pool_size=4,
        vocab_size=vocab,
        device="cuda",
        enable_tp_sync=False,
    )
    whole = SonicSamplingBackend(SamplingBackendConfig(**cfg))
    sharded = SonicSamplingBackend(
        SamplingBackendConfig(**cfg, tp_group=tuple(range(ranks)))
    )
    params = []
    for i in range(bs):
        sp = SamplingParams(
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            frequency_penalty=0.2,
            seed=42,
        )
        sp.verify(vocab)
        sp.resolve_seed(str(i))
        sp.normalize(None)
        params.append(sp)
    for backend in [whole, sharded]:
        backend.prepare_step(
            admission_ids=[1, 2],
            request_pool_indices=[1, 2],
            sampling_params_list=params,
            num_tokens_per_req=nodes,
        )
    req = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
    valid = torch.tensor([0, 50000, 50100, 0, 0], device="cuda", dtype=torch.int32)
    info = SamplingBatchInfo(
        req_pool_indices=req, valid_cache_lengths=valid, vocab_size=vocab, device="cuda"
    )
    parents = torch.tensor([[-1, 0, 0, 1, 1]] * bs, device="cuda", dtype=torch.int32)
    depths = torch.tensor([[0, 1, 1, 2, 2]] * bs, device="cuda", dtype=torch.int32)
    tree = TreeVerifyBatch(parents=parents, depths=depths, draft_q=None)
    torch.manual_seed(153)
    for step in range(3):
        logits = (torch.randn(bs * nodes, vocab, device="cuda") * 3).to(dtype)
        candidates = torch.randint(vocab, (bs, nodes), device="cuda", dtype=torch.int32)
        candidates[:, 1] = logits.reshape(bs, nodes, vocab)[:, 0].argmax(-1).int()
        candidates[:, 3] = logits.reshape(bs, nodes, vocab)[:, 1].argmax(-1).int()
        expected, elengths = whole.verify(
            LogitsProcessorOutput(next_token_logits=logits), info, candidates, tree=tree
        )
        expected = expected.clone()
        elengths = elengths.clone()
        paths = torch.empty((bs * nodes, nodes - 1), device="cuda", dtype=torch.int32)
        sonic.tree_paths(candidates, parents, depths, paths)
        offsets = sharded._prepare_sampling_offsets(info)
        state = sharded.state if dtype == torch.bfloat16 else sharded._exact_state
        group = Ranks(
            logits,
            state,
            req.repeat_interleave(nodes),
            offsets,
            paths,
            depths.flatten(),
            ranks,
        )

        def gather(backend, staged, tp_size, tp_group):
            # gather() computes peer candidates using the same kernels as rank 0.
            group.landing[0].copy_(staged)
            return group.gather(group.landing[0])

        monkeypatch.setattr(SonicSamplingBackend, "_gather_pairs", gather)

        def forbidden_full(x):
            raise AssertionError("Tree verification gathered full logits")

        shard = SampledVocabShard(
            group.logits[0],
            vocab // ranks,
            0,
            None,
            None,
            None,
            ranks,
            tuple(range(ranks)),
            forbidden_full,
        )
        got, lengths = sharded.verify(
            LogitsProcessorOutput(next_token_logits=None, vocab_shard=shard),
            info,
            candidates,
            tree=tree,
        )
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
        torch.testing.assert_close(lengths, elengths, atol=0, rtol=0)
        torch.testing.assert_close(
            sharded.accepted_path(bs, nodes),
            whole.accepted_path(bs, nodes),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            sharded.state.decode_counts, whole.state.decode_counts, atol=0, rtol=0
        )
        valid.add_(3)
