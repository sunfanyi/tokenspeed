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

"""Qwen4 query sharding across prefill, draft handoff and replicated decode."""

from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.execution.query_shard import QueryShardPlan

register_cuda_ci(est_time=60, suite="runtime-1gpu")

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.fixture
def qsa_checkpoint(tmp_path):
    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4MoeConfig

    path = tmp_path / "qwen4"
    Qwen4MoeConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config={"indexer_n_heads": 2},
    ).save_pretrained(path)
    return path


def test_aggregated_qcp_checks_the_resolved_modelscope_target(
    monkeypatch, tmp_path, qsa_checkpoint
):
    from transformers import Qwen3Config

    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    monkeypatch.setenv("TOKENSPEED_USE_MODELSCOPE", "1")
    argv = [
        "--model=test/uncached",
        "--attn-tp-size=2",
        "--query-context-parallel-size=2",
        "--ep-size=2",
        "--moe-backend=mega_moe",
        "--kv-cache-dtype=bfloat16",
        "--disable-prefill-graph",
    ]
    args = prepare_server_args(argv)
    args.mapping.rank = 0
    target = load_model_config(args, str(qsa_checkpoint), draft_of=None)
    assert target.hf_text_config.indexer_n_heads == 2
    config = MHAConfig.generate(args, target)
    assert config.qcp_size == 2 and config.kvp_size == 1
    assert config.component(MHAConfig).attn_tp_size == 1
    with pytest.raises(ValueError, match="replicated BF16 or FP8"):
        replace(config, kv_cache_mxfp8=True)

    for override, reason in (
        ("--moe-backend=deep_gemm", "--moe-backend mega_moe"),
        ("--disaggregation-mode=prefill", "requires aggregated serving"),
    ):
        unsupported = prepare_server_args([*argv, override])
        unsupported.mapping.rank = 0
        with pytest.raises(ValueError, match=reason):
            load_model_config(unsupported, str(qsa_checkpoint), draft_of=None)

    Qwen3Config(architectures=["Qwen3ForCausalLM"]).save_pretrained(tmp_path / "qwen3")
    with pytest.raises(ValueError, match="requires --disaggregation-mode prefill"):
        load_model_config(args, str(tmp_path / "qwen3"), draft_of=None)


def test_aggregated_qcp_chain_mtp_uses_the_same_query_shard(tmp_path, qsa_checkpoint):
    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4MoeConfig
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    args = prepare_server_args(
        [
            f"--model={qsa_checkpoint}",
            "--world-size=4",
            "--data-parallel-size=1",
            "--query-context-parallel-size=4",
            "--ep-size=4",
            "--moe-backend=mega_moe",
            "--draft-moe-backend=flashinfer_cutlass",
            "--speculative-algorithm=MTP",
            "--kv-cache-dtype=fp8_e4m3",
            "--disable-prefill-graph",
        ]
    )
    args.mapping.rank = 1
    target = load_model_config(args, args.model, draft_of=None)
    draft = load_model_config(args, args.model, draft_of=target)
    config = MHAConfig.generate(args, target)
    draft_config = MHAConfig.generate(args, draft, is_draft=True)
    assert draft_config.qcp_group == config.qcp_group == (0, 1, 2, 3)
    assert draft_config.kvp_size == config.kvp_size == 1
    component = draft_config.component(MHAConfig)
    assert component.attn_tp_size == 1
    assert component.num_kv_heads == draft.num_key_value_heads
    assert not args.enforce_eager

    Qwen4MoeConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
    ).save_pretrained(tmp_path / "no_indexer")
    with pytest.raises(ValueError, match="aggregated Qwen4 QSA"):
        load_model_config(args, str(tmp_path / "no_indexer"), draft_of=target)


@pytest.mark.parametrize("lengths", [[1], [4, 1, 5]])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_gather_query_rows_restores_chronological_payloads(monkeypatch, lengths, dtype):
    from test.runtime.distributed.test_query_shard import _plans

    from tokenspeed.runtime.distributed.comm_manager import gather_query_rows

    plans = _plans(sum(lengths), lengths, 4)
    span = torch.arange(sum(lengths) * 6).reshape(-1, 2, 3).to(dtype)
    shards = [span[p.local_row_ids] for p in plans]
    wire_rows = torch.cat(shards).flatten(1)
    for plan, shard in zip(plans, shards):

        def gather(local, group, counts):
            torch.testing.assert_close(local, shard.flatten(1), atol=0, rtol=0)
            assert counts == list(plan.row_counts)
            return wire_rows

        # Emulate only the unavailable peers; the row plan and restoration run unchanged.
        monkeypatch.setattr(
            "tokenspeed.runtime.distributed.comm_manager.token_all_gather_rows", gather
        )
        actual = gather_query_rows(shard, plan, tuple(range(4)))
        torch.testing.assert_close(actual, span, atol=0, rtol=0)


@pytest.mark.parametrize("lengths", [[], [1], [8], [3, 1], [4, 1, 5]])
def test_reduce_query_rows_returns_owned_projections(monkeypatch, lengths):
    from test.runtime.distributed.test_query_shard import _plans, _zigzag_rows

    from tokenspeed.runtime.distributed import comm_manager

    group = tuple(range(4))
    total = sum(lengths)
    partial = torch.arange(total * 8, dtype=torch.bfloat16).reshape(total, 8)
    owners = _zigzag_rows(lengths, len(group))
    participants = []

    def reduce_scatter(rows, peers, counts=None):
        # Each peer contributes the same projection, even on an empty owner.
        participants.append(plan.rank)
        if counts is None:
            return rows.chunk(len(peers))[plan.rank] * len(peers)
        assert min(counts) != max(counts)
        return rows.split(counts)[plan.rank] * len(peers)

    monkeypatch.setattr(comm_manager, "reduce_scatter", reduce_scatter)
    monkeypatch.setattr(comm_manager, "token_reduce_scatter", reduce_scatter)
    for plan in _plans(total, lengths, len(group)):
        actual = comm_manager.reduce_query_rows(partial, plan, group)
        assert torch.equal(actual, partial[owners[plan.rank]] * len(group))
    assert participants == (list(group) if total else [])


@pytest.mark.parametrize("lengths", [[1], [3, 1, 9], [16, 16], [4097]])
@pytest.mark.parametrize("prefix", [0, 63, 124000])
def test_qsa_query_shards_preserve_request_positions_and_compression(lengths, prefix):
    from tokenspeed.runtime.layers.attention.qsa.metadata import QSAQueryShard

    positions = torch.cat([torch.arange(prefix, prefix + n) for n in lengths])
    requests = torch.repeat_interleave(
        torch.arange(len(lengths)), torch.tensor(lengths)
    )
    complete = (positions + 1) // 64
    seen = []
    for rank in range(4):
        plan = QueryShardPlan.from_forward(
            total_tokens=sum(lengths),
            input_lengths=lengths,
            size=4,
            rank=rank,
            device="cpu",
        )
        local = QSAQueryShard.from_span(plan, positions, requests, complete)
        assert local.offsets[0] == 0
        assert local.offsets[-1] == plan.local_rows
        for request, (start, end) in enumerate(zip(local.offsets, local.offsets[1:])):
            selected = local.logical_positions[start:end]
            assert torch.all(local.request_indices[start:end] == request)
            assert torch.all(
                (selected >= prefix) & (selected < prefix + lengths[request])
            )
            assert torch.all(selected[1:] > selected[:-1])
            torch.testing.assert_close(
                local.complete_blocks[start:end], (selected + 1) // 64
            )
            seen.extend((request, int(position)) for position in selected)
        if local.queries_per_request is not None:
            assert all(
                b - a == local.queries_per_request
                for a, b in zip(local.offsets, local.offsets[1:])
            )
    assert sorted(seen) == [
        (request, position)
        for request, length in enumerate(lengths)
        for position in range(prefix, prefix + length)
    ]


@pytest.mark.parametrize("lengths", [[1], [3, 10]])
@pytest.mark.parametrize("quant", ["mxfp4", "nvfp4"])
def test_qcp_mega_moe_routes_each_extend_and_decode_row_once(
    monkeypatch, lengths, quant
):
    from test.runtime.models.test_qwen3_5_mega_moe import CPUExperts, _cpu_topk

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.distributed import comm_manager
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.moe import topk as topk_module
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.layers.quantization.nvfp4 import Nvfp4Config
    from tokenspeed.runtime.models import qwen3_5_moe
    from tokenspeed.runtime.utils.env import global_server_args_dict

    quant_config = (
        Mxfp4Config.from_config({"quant_method": "mxfp4"})
        if quant == "mxfp4"
        else Nvfp4Config()
    )

    monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.MEGA_MOE)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
    monkeypatch.setattr(qwen3_5_moe, "MoELayer", CPUExperts)
    monkeypatch.setattr(topk_module, "moe_topk", _cpu_topk)
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 128)
    config = Qwen4ExpTextConfig(
        hidden_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=0,
        norm_topk_prob=True,
    )
    tokens = sum(lengths)
    x = torch.arange(tokens * 32, dtype=torch.float32).reshape(tokens, 32) / 32
    weight = torch.zeros(8, 32)
    weight[:, 1] = torch.arange(8.0)
    scores, ids = _cpu_topk(x @ weight.T, 2, renormalize=True)
    expected = x * (scores * (ids + 1)).sum(-1, keepdim=True)
    extend_rows = decode_rows = 0
    for rank in range(4):
        mapping = Mapping(
            rank=rank,
            world_size=4,
            attn_tp_size=4,
            attn_qcp_size=4,
            moe_tp_size=1,
            moe_ep_size=4,
        )
        block = qwen3_5_moe.Qwen3_5MoeSparseMoeBlock(config, mapping, quant_config)
        with torch.no_grad():
            block.gate.weight.copy_(weight)
        plan = QueryShardPlan.from_forward(
            total_tokens=tokens, input_lengths=lengths, size=4, rank=rank, device="cpu"
        )
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=len(lengths),
            num_extends=len(lengths),
            input_num_tokens=tokens,
            output_layout=None,
            forward_mode=ForwardMode.EXTEND,
            query_shard=plan,
        )
        counts = block.comm_manager.get_num_tokens(ctx)
        assert counts == (tokens, max(plan.row_counts))
        local = block(x[plan.local_row_ids], *counts, ctx)
        extend_rows += block.experts.rows
        torch.testing.assert_close(local, expected[plan.local_row_ids])

        def gather(rows, group, scattered_num_tokens):
            parts = torch.tensor_split(expected, len(group))
            assert scattered_num_tokens == [len(part) for part in parts]
            torch.testing.assert_close(rows, parts[rank])
            return expected

        monkeypatch.setattr(comm_manager, "token_all_gather", gather)
        decode = replace(
            ctx,
            bs=tokens,
            num_extends=0,
            forward_mode=ForwardMode.DECODE,
            query_shard=None,
        )
        counts = block.comm_manager.get_num_tokens(decode)
        assert counts == (tokens, (tokens + 3) // 4)
        restored = block(x, *counts, decode)
        decode_rows += block.experts.rows
        torch.testing.assert_close(restored, expected)
    assert extend_rows == decode_rows == tokens


@_requires_cuda
@pytest.mark.parametrize("size,rank", [(2, 0), (8, 6)])
def test_qsa_query_sharded_draft_resets_staged_keys_between_prompts(size, rank) -> None:
    from test.runtime.test_qwen4_exp import (
        _QSA_GROUP_GRANULARITIES,
        _qsa_cache_test_indexer,
        _qsa_extend_round,
        _qsa_root,
    )

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    device = "cuda"
    indexer, pool, _, compressed, _ = _qsa_cache_test_indexer(device, head_dim=16)
    indexer.index_n_heads = 3
    indexer.q_layernorm = indexer.k_layernorm
    indexer.block_topk = 64
    indexer.token_topk = 256
    indexer.share_topk_for_mtp_iteration = False
    pool.layerwise_load_tracker = None
    backend = _qsa_root(
        kernel_page_size=64, max_bs=1, spec=1, is_draft=True, device=device
    )
    page = torch.tensor([[1]], dtype=torch.int32, device=device)
    tables = {gid: page for gid in _QSA_GROUP_GRANULARITIES}

    def run_prompt(length: int, column: int) -> torch.Tensor:
        plan = QueryShardPlan.from_forward(
            total_tokens=length,
            input_lengths=[length],
            size=size,
            rank=rank,
            device=device,
        )
        _qsa_extend_round(backend, tables, [length], query_lengths=[length])
        ctx = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=pool,
            bs=1,
            num_extends=1,
            output_layout=ForwardOutputLayout(1, 1, 0, 1),
            input_num_tokens=length,
            forward_mode=ForwardMode.EXTEND,
            query_shard=plan,
            gather_ids=torch.tensor([length - 1], device=device),
        )
        keys = torch.zeros((length + 1, 1, 16), device=device)
        keys[:, :, column] = 1
        queries = torch.ones((length, 48), device=device)
        positions = torch.arange(length + 1, device=device)
        slots = indexer.forward_projected(queries, keys[:-1], positions[:-1], ctx)
        assert slots.shape[0] == plan.local_rows

        backend.refresh_decode_metadata(
            1,
            1,
            page[0],
            torch.tensor([length + 1], dtype=torch.int32, device=device),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        decode = replace(
            ctx,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, 1, 1),
            input_num_tokens=1,
            forward_mode=ForwardMode.DECODE,
            query_shard=None,
            gather_ids=None,
        )
        # Rank 6 has no queries for the six-token prompt, but joins decode.
        query = queries.new_ones((1, queries.shape[1]))
        indexer.forward_projected(query, keys[-1:], positions[-1:], decode)
        return compressed[1, 1, 0].clone()

    fresh = run_prompt(7, 0)
    run_prompt(6, 1)  # Stages a different key at position 6 in the same batch row.
    torch.testing.assert_close(run_prompt(7, 0), fresh)


@_requires_cuda
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows,rank", [(17, 0), (6, 6)], ids=["zigzag", "empty"])
def test_qsa_sharded_prologue_matches_full_span(monkeypatch, cache_dtype, rows, rank):
    from test.runtime.test_qwen4_exp import _qsa_cuda_backend, _qsa_extend_round

    from tokenspeed_kernel.ops.attention.prologue import HeadNorm

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
    from tokenspeed.runtime.layers.paged_attention import (
        PagedAttention,
        QueryShardGather,
    )
    from tokenspeed.runtime.layers.rotary_embedding import MRotaryEmbedding

    root, router, pool, _ = _qsa_cuda_backend(cache_dtype, 1)
    table = torch.tensor([[1]], device="cuda", dtype=torch.int32)
    _qsa_extend_round(router, {FULL_ATTENTION: table}, [rows], query_lengths=[rows])
    ctx = ForwardContext(
        attn_backend=root,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
    )
    plan = QueryShardPlan.from_forward(
        total_tokens=rows, input_lengths=[rows], size=8, rank=rank, device="cuda"
    )
    shard = QueryShardGather(plan, tuple(range(plan.size)))
    ids = plan.local_row_ids
    torch.manual_seed(91)
    with torch.device("cuda"):
        positions = torch.arange(3 * rows).view(3, rows)
        q_gate = torch.randn(rows, 8, 2, 256, dtype=torch.bfloat16)
        kv = torch.randn(rows, 512, dtype=torch.bfloat16)
        qw, kw = torch.randn(2, 256, dtype=torch.bfloat16).unbind()
        layer = PagedAttention(
            8,
            256,
            1 / 16,
            1,
            0,
            rotary_emb=MRotaryEmbedding(
                256, 64, 128, 10000, True, torch.float32, [11, 11, 10], False
            ),
            qk_norm=HeadNorm(
                qw, kw, 1.0, 1e-6, round_before_rope=False, batch_invariant=False
            ),
        )
    layer.bind_cache_group(FULL_ATTENTION)
    cache = [plane.view(torch.uint8) for plane in pool.get_kv_buffer(0)]
    for plane in cache:
        plane.zero_()
    q = layer.prologue(
        q_gate.clone()[:, :, 0], *kv.clone().chunk(2, dim=-1), positions, ctx
    ).q
    expected_q = q.view(torch.uint8).index_select(0, ids)
    expected_kv = [plane.clone() for plane in cache]
    for plane in cache:
        plane.zero_()

    def gather(local, plan, group):
        assert torch.equal(local, kv.index_select(0, ids))
        return kv

    monkeypatch.setattr(
        "tokenspeed.runtime.layers.paged_attention.gather_query_rows", gather
    )
    actual = layer.prologue(
        q_gate.index_select(0, ids)[:, :, 0],
        *kv.index_select(0, ids).chunk(2, dim=-1),
        positions,
        replace(ctx, query_shard=plan),
        key_rows=shard,
    )
    assert torch.equal(actual.q.view(torch.uint8), expected_q)
    for plane, expected in zip(cache, expected_kv, strict=True):
        assert torch.equal(plane, expected)
