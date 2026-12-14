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

import pytest
import torch
from ppu.test_sonic_tree_shard import Ranks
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


@pytest.mark.parametrize("depth", [0, 1, 5, 7])
@pytest.mark.parametrize("mode", ["uniform", "nucleus", "topk"])
def test_shared_draw_top_choice_matches_sonic(depth, mode):
    """An identical eight-token distribution must propose the target draw."""
    bs, vocab, k = 64, 4096, 2
    lanes = k if depth else 1
    rows = lanes * bs
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=bs,
        max_draft_tokens_per_req=16,
        draft_tree=True,
        max_req_pool_size=bs,
        vocab_size=vocab,
        device="cuda",
        enable_tp_sync=False,
    )
    backend = SonicSamplingBackend(cfg)
    params = []
    for i in range(bs):
        param = SamplingParams(
            temperature=1.0,
            top_p=0.8 if mode == "nucleus" else 1.0,
            top_k=2 if mode == "topk" else 8,
            seed=17 + 79 * i,
        )
        param.verify(vocab)
        param.resolve_seed(str(i))
        param.normalize(None)
        params.append(param)
    backend.prepare_step(
        admission_ids=list(range(bs)),
        request_pool_indices=list(range(1, bs + 1)),
        sampling_params_list=params,
        num_tokens_per_req=16,
    )
    req = torch.arange(bs, 0, -1, device="cuda", dtype=torch.int64)
    valid = torch.arange(bs + 1, device="cuda", dtype=torch.int32) * 809 + 49888
    info = SamplingBatchInfo(
        req_pool_indices=req, valid_cache_lengths=valid, vocab_size=vocab, device="cuda"
    )
    offsets = backend._prepare_sampling_offsets(info)
    torch.manual_seed(529)
    tokens = torch.randperm(vocab, device="cuda")[:8].expand(rows, 8).contiguous()
    scores = torch.zeros((rows, 8), device="cuda")
    if mode == "nucleus":
        scores[:, 0] = 4.0
    if mode == "topk":
        scores[:, :2] = 1.0
    logits = torch.full((rows, vocab), -100.0, device="cuda")
    logits.scatter_(1, tokens, scores)
    _, proposals = sonic.tree_proposal(
        scores,
        tokens,
        req,
        valid[req],
        backend.speculative_sampling_pools(),
        depth,
        k,
        k,
    )
    expected = torch.empty((rows, 1), dtype=torch.int32, device="cuda")
    sonic.tree_targets(
        logits,
        backend._exact_state,
        req.repeat_interleave(lanes),
        offsets,
        torch.full((rows,), depth, dtype=torch.int32, device="cuda"),
        torch.full((rows, 15), -1, dtype=torch.int32, device="cuda"),
        expected,
        torch.empty(
            (rows, sonic.scratchpad_columns(vocab)), dtype=torch.uint32, device="cuda"
        ),
        sonic.pick(vocab, rows),
        False,
    )
    torch.testing.assert_close(
        proposals[:, 0], expected.flatten().long(), atol=0, rtol=0
    )
    assert torch.all(proposals[:, 0] != proposals[:, 1])
    if mode == "nucleus":
        assert torch.equal(proposals[:, 0], tokens[:, 0])
    if mode == "topk":
        assert torch.equal(proposals.sort(1).values, tokens[:, :2].sort(1).values)


@pytest.mark.parametrize(
    "k,steps,budget",
    [
        (2, 7, 15),
        (2, 8, 16),
        (3, 5, 16),
        (4, 5, 16),
        (4, 6, 16),
        (4, 7, 16),
        (4, 6, 13),
    ],
)
def test_shared_draw_fixed_beams(k, steps, budget):
    """All selected parents survive; replacing the final level cannot affect earlier choices."""
    from tokenspeed.runtime.execution.drafter.tree import DraftTree

    torch.manual_seed(10)
    bs = 3
    tree = DraftTree(bs, k, steps, budget, "cuda")
    root = torch.zeros(bs, dtype=torch.int32, device="cuda")
    count, extra = divmod(budget - 1, steps)
    beams = [count] * (steps - extra) + [count + 1] * extra
    parent_sets = []
    for last in (0, 1):
        torch.manual_seed(311)
        for i in range(steps):
            rows = bs if i == 0 else bs * k
            local = torch.randn(rows, k, device="cuda").log_softmax(-1)
            if i == steps - 1 and last:
                local = torch.zeros_like(local)
            ids = torch.arange(rows * k, device="cuda").view(rows, k) + i * 100 + 1
            if i == 0:
                tree.seed(bs, local, ids)
            else:
                local.view(bs, k, k)[:, beams[i - 1] :, :] = float("-inf")
                tree.expand(bs, i, local, ids, None)
        sonic.prioritize_tree_lanes(
            tree.entry_scores,
            torch.arange(bs, device="cuda"),
            torch.full((bs,), 20, device="cuda"),
            budget - 1,
            k,
            steps,
        )
        tokens, parents = tree.finalize(bs, root)
        rows = []
        for ts, ps in zip(tokens.tolist(), parents.tolist()):
            levels = [(t - 1) // 100 + 1 for t in ts]
            for d, width in enumerate(beams, 1):
                assert levels.count(d) == width
            for j in range(1, budget):
                assert 0 <= ps[j] < j and levels[ps[j]] == levels[j] - 1
            rows.append(
                sorted((t, ts[p]) for t, p, d in zip(ts, ps, levels) if 0 < d < steps)
            )
        parent_sets.append(rows)
    assert parent_sets[0] == parent_sets[1]


def _check_shared_draw_history_release():
    import gc

    from tokenspeed_kernel.ops.sampling.triton.draft_tree import (
        append_proposal_history,
        extend_copy_branch,
    )

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import RequestHistorySeeds
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("runtime_states"):
        states = RuntimeStates(5, 4096, 4096, 16)
        states.init_proposal_history(73744)
    data = states.proposal_history_ids
    original = data.data_ptr()
    states.seed_request_token_history(
        RequestHistorySeeds((1,), (20,), (tuple(range(100, 120)),))
    )

    def tensor(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def run(bs):
        slots = torch.arange(1, bs + 1, device="cuda", dtype=torch.int64)
        frontier = tensor([28] * bs)
        empty = tensor([])
        inputs = tensor([51, 52, 100, 101, 102, 103] * bs)
        append_proposal_history(
            data,
            slots,
            inputs,
            tensor([20] * bs),
            tensor([6] * bs),
            tensor([26] * bs),
            tensor([1] * bs),
            tensor([104] * bs),
            16,
        )
        roots = tensor([104] + [399] * 15).repeat(bs)
        output = tensor([105, 106] + [398] * 14).repeat(bs)
        append_proposal_history(
            data, slots, roots, empty, empty, frontier, tensor([2] * bs), output, 16
        )
        assert data[1, 20:29].tolist() == [51, 52, 100, 101, 102, 103, 104, 105, 106]
        tok = tensor(
            [
                [
                    106,
                    107,
                    108,
                    999,
                    998,
                    997,
                    996,
                    995,
                    994,
                    993,
                    992,
                    991,
                    990,
                    989,
                    988,
                    987,
                ]
            ]
            * bs
        )
        parent = tensor([[-1, 0, 1, 2, 3, 4, 2, 6, 1, 8, 9, 0, 11, 12, 13, 0]] * bs)
        # Require a full continuation in bounds on this slot.
        extend_copy_branch(data, slots, frontier, tok, parent, tensor([1] * 6), 6)
        assert tok[0, 3].item() == 999
        extend_copy_branch(data, slots, frontier, tok, parent, tensor([20] * 6), 6)
        assert tok[0, :11].tolist() == list(range(106, 117))
        assert tok[0, 11:].tolist() == [999, 998, 997, 991, 987]
        assert parent[0].tolist() == list(range(-1, 10)) + [2, 11, 12, 0, 0]
        if bs > 1:
            assert tok[1, 3].item() == 999
        # A later equal-length occurrence whose continuation disagrees must not hide the older match.
        data[1, 30:37].copy_(data[1, 0:7])
        data[1, 37:39].fill_(388)
        data[1, 50:57].copy_(data[1, 0:7])
        retry = tok.clone()
        retry[0, 2] = 430
        old_parent = tensor([[-1, 0, 1, 2, 3, 4, 2, 6, 1, 8, 9, 0, 11, 12, 13, 0]] * bs)
        extend_copy_branch(
            data, slots, tensor([56] * bs), retry, old_parent, tensor([20] * 6), 6
        )
        assert retry[0, 2].item() == 108
        assert retry[0, 10].item() == 430
        assert old_parent[0, 10].item() == 1
        return tok.cpu(), parent.cpu()

    for batch in (1, 4, 2):
        ref = run(batch)
        cpu = data.cpu()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        assert original == data.data_ptr()
        torch.testing.assert_close(cpu, data.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(run(batch), ref, atol=0, rtol=0)
    states.seed_request_token_history(
        RequestHistorySeeds((1,), (20,), (tuple(range(500, 520)),))
    )
    assert data[1, 6].item() == 506
    with pytest.raises(ValueError, match="complete committed prefix"):
        states.seed_request_token_history(RequestHistorySeeds((1,), (20,), ((10, 11),)))


def test_shared_draw_history_release():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.sampling.test_sonic_backend_tree_shard import _check_shared_draw_history_release; _check_shared_draw_history_release()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            timeout=480,
        )
