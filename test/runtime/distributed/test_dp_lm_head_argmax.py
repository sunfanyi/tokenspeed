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

"""Cross-DP greedy heads and attention-local heads over real NCCL groups."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.distributed as dist


def _worker():
    fused = "--fused" in sys.argv
    vocab = 32768 if fused else 32
    dtype = torch.bfloat16 if "--bf16" in sys.argv else torch.float32
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    # Compare different GEMM shapes without TF32 rounding changing the reference.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    world = tuple(range(dist.get_world_size()))
    process_group_manager.register_process_group("nccl", world, dist.group.WORLD)
    set_global_backend(NcclBackend())
    if "--ppu-head" in sys.argv:
        try:
            with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
                _check_ppu_head(rank, world)
            torch.cuda.synchronize()
        finally:
            dist.destroy_process_group()
        return

    for first in range(0, 8, 2):
        group = (first, first + 1)
        pg = dist.new_group(list(group), backend="nccl")
        process_group_manager.register_process_group("nccl", group, pg)
    weights = (
        torch.arange(vocab * 4, device=device, dtype=torch.float32).reshape(vocab, 4)
        / (vocab / 2)
        - 4
    )
    weights = weights.to(dtype)
    weights[0] = weights[-1]  # Tie across shards: lowest global ID wins.
    for tp in (8, 2):
        group = world if tp == 8 else (rank // 2 * 2, rank // 2 * 2 + 1)
        local_rank = group.index(rank)
        proc = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            tp_rank=local_rank,
            tp_size=tp,
            tp_group=group,
            attn_tp_size=2,
            dp_lm_head_tp=True,
            skip_all_gather=True,
            do_argmax=True,
        )
        head = (
            ParallelLMHead(
                vocab,
                4,
                params_dtype=dtype,
                padding_size=1,
                tp_rank=local_rank,
                tp_size=tp,
                tp_group=group,
            )
            .to(device)
            .requires_grad_(False)
        )
        with torch.no_grad():
            head.weight.copy_(
                weights[local_rank * (vocab // tp) : (local_rank + 1) * (vocab // tp)]
            )
        proc.prepare_communication(head)
        if fused:
            from tokenspeed_kernel.ops.sampling.cute_dsl import DistArgmaxState

            state = proc._prepared_dist_argmax_state(dtype)
            assert isinstance(state, DistArgmaxState), "requires fused argmax / NVLS"
            assert not state.skip_ping_pong
        draft = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            tp_rank=local_rank,
            tp_size=tp,
            tp_group=group,
            attn_tp_size=2,
            dp_lm_head_tp=True,
            skip_all_gather=True,
            do_argmax=True,
        )
        draft.prepare_communication(head)
        for dp_counts in ((2, 0, 3, 1), (0, 0, 0, 0), (2, 2, 2, 2)):
            counts = [n for n in dp_counts for _ in range(2)]
            hidden = (
                torch.arange(
                    counts[rank] * 4, device=device, dtype=torch.float32
                ).reshape(-1, 4)
                / 8
                + rank // 2
            )
            hidden = hidden.to(dtype)
            metadata = LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                query_shard=None,
                global_num_tokens=[4 * n for n in counts],
                collective_global_num_tokens=counts,
                all_decode_or_idle=True,
            )
            expected = (hidden @ weights.T).argmax(dim=-1)
            # No host synchronization between consecutive target/draft calls.
            outputs = [
                owner(None, hidden, head, metadata)
                for _ in range(8)
                for owner in (proc, draft, draft, draft)
            ]
            for result in outputs:
                torch.testing.assert_close(result.next_token_ids, expected)
            full = proc._get_logits(hidden, head, metadata, require_full_vocab=True)
            torch.testing.assert_close(full, hidden @ weights.T)
            if dp_counts == (2, 2, 2, 2):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        proc(None, hidden, head, metadata)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured_round = [
                        owner(None, hidden, head, metadata)
                        for owner in (proc, draft, draft, draft)
                    ]
                for delta in (1.0, -10.0, 3.0, 10.0):
                    hidden.add_(delta)
                    graph.replay()
                    torch.cuda.synchronize()
                    for captured in captured_round:
                        torch.testing.assert_close(
                            captured.next_token_ids, (hidden @ weights.T).argmax(dim=-1)
                        )
                graph.reset()
        dist.barrier()
    dist.destroy_process_group()


def _check_ppu_head(rank, world):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    size = len(world)
    assert size > 1
    vocab = 512 * size
    tp = {"tp_rank": rank, "tp_size": size, "tp_group": world}
    with torch.device("cuda"):
        head = ParallelLMHead(vocab, 128, params_dtype=torch.bfloat16, **tp)
    options = dict(
        config=PretrainedConfig(vocab_size=vocab),
        skip_all_gather=True,
        do_argmax=True,
        dp_lm_head_tp=True,
        attn_tp_size=1,
        **tp,
    )
    proc = LogitsProcessor(**options)
    proc.prepare_communication(head)
    # Small integers give an exact reference across differently tiled GEMMs.
    full_weight = head.weight.new_empty((vocab, 128)).random_(-3, 4)
    dist.broadcast(full_weight, src=0)
    head.weight.copy_(full_weight.chunk(size)[rank])
    meta = LogitsMetadata(
        ForwardMode.DECODE,
        query_shard=None,
        all_decode_or_idle=True,
        global_num_tokens=[32] * size,
    )
    x = head.weight.new_empty((32, 128)).random_(-3, 4)
    proc(None, x, head, meta)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    graph.enable_debug_mode()
    with torch.cuda.graph(graph):
        result = proc(None, x, head, meta)
    graph.instantiate()
    with TemporaryDirectory() as folder:
        dot = Path(folder) / "head.dot"
        graph.debug_dump(str(dot))
        assert "head_bf16_local_max" in dot.read_text()

    # A zero row ties across every shard. Other rows exercise remote winners.
    for _ in range(2):
        x.random_(-3, 4)
        x[0].zero_()
        graph.replay()
        expected = x @ full_weight.T
        assert torch.equal(result.next_token_logits, x @ head.weight.T)
        assert torch.equal(result.next_token_ids, expected.argmax(dim=-1))
        full = proc._get_logits(x, head, meta, require_full_vocab=True)
        assert torch.equal(full, expected)

    class MaskedFP32Head(LogitsProcessor):
        def _project_logits(self, hidden_states, lm_head, embedding_bias):
            logits = hidden_states.float() @ lm_head.weight.float().T
            if self.tp_rank == 0:
                logits[:, 0] = -torch.inf
            return logits

    custom = MaskedFP32Head(**options)
    custom.prepare_communication(head)
    masked = custom(None, x, head, meta)
    assert masked.next_token_logits.dtype == torch.float32
    # Row zero ties across all ranks. Masking token zero must select token one.
    assert masked.next_token_ids[0].item() == 1


@pytest.mark.parametrize("fused,bf16", [(False, False), (True, False), (True, True)])
def test_dp_lm_head_argmax_nccl(fused, bf16):
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight CUDA GPUs")
    _run_ranks(8, *(["--fused"] if fused else []), *(["--bf16"] if bf16 else []))


def test_ppu_greedy_head():
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = current_platform()
    if (
        not platform.is_ppu
        or platform.arch_version < ArchVersion(1, 5)
        or torch.cuda.device_count() < 2
    ):
        pytest.skip("requires at least two PPU 1.5+ devices")
    _run_ranks(min(8, torch.cuda.device_count()), "--ppu-head")


def _check_ppu_head_release(capture: bool):
    import gc

    from tokenspeed_kernel.ops.sampling import try_project_bf16_max

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        x = torch.randn(259, 128, device="cuda", dtype=torch.bfloat16)
        head = x.new_empty((320, 128)).normal_()
    saved = [(t, t.data_ptr(), t.cpu()) for t in (x, head)]

    def run(rows):
        result = try_project_bf16_max(
            x[:rows], head, vocab_offset=320, first=0, rows=rows
        )
        assert result is not None
        return result

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), saver.named_region("workspace"):
        for size in (1, 17, len(x)):
            run(size)
        reference = [v.cpu() for v in run(len(x))]
    torch.cuda.current_stream().wait_stream(stream)
    if capture:
        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            captured = run(len(x))
    for _ in range(3):
        torch.cuda.synchronize()
        gc.collect()
        if capture:
            saver.pause("cuda_graph")
        saver.pause("weights")
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0
        saver.resume("weights")
        if capture:
            saver.resume("cuda_graph")
        for tensor, ptr, cpu in saved:
            assert ptr == tensor.data_ptr() and torch.equal(tensor.cpu(), cpu)
        if capture:
            graph.replay()
        current = [v.cpu() for v in (captured if capture else run(len(x)))]
        torch.testing.assert_close(current, reference, atol=0, rtol=0)


@pytest.mark.parametrize("capture", [False, True])
def test_ppu_greedy_head_release(capture):
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = current_platform()
    if not platform.is_ppu or platform.arch_version < ArchVersion(1, 5):
        pytest.skip("requires PPU 1.5 or newer")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--head-release",
                *(["--capture"] if capture else []),
            ],
            check=True,
            timeout=600,
        )


def _run_ranks(size, *args):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={size}",
            str(Path(__file__).resolve()),
            *args,
        ],
        check=True,
        timeout=360,
    )


if __name__ == "__main__":
    if "--head-release" in sys.argv:
        _check_ppu_head_release("--capture" in sys.argv)
    else:
        _worker()
