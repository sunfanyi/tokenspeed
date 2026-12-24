# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Replay sharded Triton sampling with actual multi-rank collectives."""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))
sys.path.insert(0, str(_TEST_DIR.parent))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-2gpu", exclusive_group="process-groups")


def _run_sharded_sampling(rank, rendezvous):
    from test.runtime.test_logits_processor import _configure_vocab_dp

    import torch.distributed as dist
    from tokenspeed_kernel.workspace import capture_session
    from transformers import PretrainedConfig

    import tokenspeed.runtime.layers.logits_processor as logits_processor_module
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
    from tokenspeed.runtime.sampling.dp_sampling_config import (
        DP_GUMBEL,
        DP_MIXED,
        DP_TOP_P,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        group = (0, 1)
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        set_global_backend(NcclBackend())
        bs, vocab, cols = 4, 8189, 4096
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=2,
            tp_group=group,
            dp_lm_head_tp=True,
            attn_tp_size=1,
        )
        head = ParallelLMHead(
            vocab,
            16,
            params_dtype=torch.bfloat16,
            padding_size=64,
            tp_rank=rank,
            tp_size=2,
            tp_group=group,
        ).cuda()
        config = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_packed_verify=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=bs,
            max_draft_tokens_per_req=1,
            max_req_pool_size=bs + 1,
            vocab_size=vocab,
            device="cuda",
            tp_group=(rank,),
            enable_tp_sync=False,
        )
        sampler = TritonSamplingBackend(config)
        _configure_vocab_dp(
            SimpleNamespace(logits_processor=processor, lm_head=head), sampler
        )
        slots = list(range(bs, 0, -1))
        info = SamplingBatchInfo(
            req_pool_indices=torch.tensor(slots, device="cuda", dtype=torch.int64),
            valid_cache_lengths=torch.arange(bs + 2, device="cuda", dtype=torch.int32),
            vocab_size=vocab,
            device="cuda",
        )
        output = logits_processor_module.LogitsProcessorOutput
        # Each replica produces every owner's logits for a disjoint vocabulary.
        # Keep a separate full-row reference on each owner.
        torch.manual_seed(42)
        full = torch.randn(2 * bs, 2 * cols, dtype=torch.bfloat16, device="cuda")
        full[::2].zero_()
        full[:, vocab:] = 1024
        shard = full[:, rank * cols : (rank + 1) * cols].contiguous()

        def draw(vote):
            candidates = None
            if vote > 1 or vote == DP_MIXED:
                candidates = processor.dp_topk_candidates(shard, [bs, bs], 64)
            return sampler.sample(
                output(
                    next_token_logits=None,
                    dp_vocab_shard=(shard, [bs, bs]) if vote <= 1 else None,
                    vocab_candidates=candidates,
                ),
                info,
            )[0]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for step, (vote, ks, ps) in enumerate(
                [
                    (1, [1] * bs, [1.0] * bs),
                    (20, [20] * bs, [0.95] * bs),
                    (DP_GUMBEL, [-1] * bs, [1.0] * bs),
                    (DP_TOP_P, [-1] * bs, [0.125, 1e-50, 0.95, 0.125]),
                    (DP_MIXED, ([20] * bs if rank else [-1] * bs), [0.95] * bs),
                    (DP_MIXED, [1, -1, 64, -1], [1.0, 1.0, 0.95, 1e-50]),
                ],
                1,
            ):
                params = [
                    SamplingParams(
                        temperature=0.7 + i / 100,
                        top_k=k,
                        top_p=p,
                        seed=2**34 + 100 * rank + i,
                    )
                    for i, (k, p) in enumerate(zip(ks, ps))
                ]
                sampler.prepare_step([step * bs + i for i in slots], slots, params)
                sampler.set_dp_sampling_mode(vote)
                assert sampler.dp_sampling_mode == (64 if vote == 20 else vote)

                for _ in range(3):
                    draw(vote)
                graph = torch.cuda.CUDAGraph()
                try:
                    with capture_session(graph), torch.cuda.graph(graph, stream=stream):
                        result = draw(vote)
                    for delta in (3, 17):
                        info.valid_cache_lengths.add_(delta)
                        full[:, :vocab].neg_()
                        shard.copy_(full[:, rank * cols : (rank + 1) * cols])
                        reference = sampler.sample(
                            output(
                                next_token_logits=full[
                                    rank * bs : (rank + 1) * bs, :vocab
                                ].contiguous(),
                            ),
                            info,
                        )[0].clone()
                        graph.replay()
                        torch.testing.assert_close(result, reference, atol=0, rtol=0)
                        if vote == DP_TOP_P:
                            # Equal logits break ties in global vocabulary order.
                            assert result[0] < ps[0] * vocab
                finally:
                    # The captured collectives retain their communicator.
                    graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices")
def test_sharded_sampling_graph_replay(tmp_path):
    """Exercise actual device collectives, changing requests and graph inputs."""
    torch.multiprocessing.spawn(
        _run_sharded_sampling, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )
