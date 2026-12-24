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


"""Qwen4 MXFP4 checkpoint loading and persistent MegaMoE planning."""

import os

import pytest
import torch
from tokenspeed_kernel.ops.moe import deep_gemm
from torch import nn

from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.layers.moe import utils as moe_utils
from tokenspeed.runtime.layers.moe.utils import (
    All2AllBackend,
    MoeBackend,
    mega_moe_capacity,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.models.qwen3_5_moe import (
    Qwen3_5MoeSparseMoeBlock,
)
from tokenspeed.runtime.models.qwen4_exp import _MegaMoERows, load_qwen4_exp_weights
from tokenspeed.runtime.utils.env import global_server_args_dict


@pytest.mark.parametrize(
    "backend,all2all,moe_tp,replicated",
    [
        (MoeBackend.MEGA_MOE, All2AllBackend.NONE, 1, False),
        (MoeBackend.AUTO, All2AllBackend.DEEPEP, 1, False),
        (MoeBackend.AUTO, All2AllBackend.NONE, 1, True),
        (MoeBackend.AUTO, All2AllBackend.NONE, 2, True),
    ],
)
def test_uniform_routing_shares_only_common_rows(
    monkeypatch, backend, all2all, moe_tp, replicated
):
    from test.runtime.models.test_qwen3_5_mega_moe import CPUExperts, _cpu_topk

    from tokenspeed.runtime.layers.moe import topk as topk_module
    from tokenspeed.runtime.models import qwen3_5_moe

    monkeypatch.setenv("TOKENSPEED_MOE_ROUTING_SIMULATION", "uniform")
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", backend)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", all2all)
    monkeypatch.setattr(qwen3_5_moe, "MoELayer", CPUExperts)
    monkeypatch.setattr(topk_module, "moe_topk", _cpu_topk)
    monkeypatch.setattr(topk_module, "_simulated_logits", {})
    config = Qwen4ExpTextConfig(
        hidden_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=0,
    )
    rows = torch.empty(16, config.hidden_size)
    logits = torch.zeros(16, config.num_experts)
    routes = []
    for rank in range(4):
        mapping = Mapping(
            rank=rank,
            world_size=4,
            attn_tp_size=1,
            moe_tp_size=moe_tp,
            moe_ep_size=2 // moe_tp,
        )
        block = Qwen3_5MoeSparseMoeBlock(config, mapping)
        routes.append(block.topk(rows, logits).topk_ids)

    assert torch.equal(routes[0], routes[1]) is replicated
    assert torch.equal(routes[2], routes[3]) is replicated
    assert not torch.equal(routes[0], routes[2])


@pytest.mark.parametrize(
    "prefill,graph,requests,verify,expected",
    [
        (8192, 64, 256, 8, 8192),
        (128, 64, 256, 8, 512),
        (128, 16, 256, 8, 512),
        (128, 16, 64, 1, 128),
        (0, 16, 64, 8, 3072),
    ],
)
def test_capacity_includes_prefill_and_verify(
    monkeypatch, prefill, graph, requests, verify, expected
):
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=2, moe_tp_size=1, moe_ep_size=8
    )
    for key, value in {
        "chunked_prefill_size": prefill,
        "prefill_graph_max_tokens": 0,
        "max_num_seqs": requests,
        "max_cudagraph_capture_size": graph,
        "speculative_num_draft_tokens": verify,
        "max_prefill_tokens": 1024,
        "max_model_len": 2048,
    }.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    assert mega_moe_capacity(mapping.attn.dp_size) == expected


@pytest.mark.parametrize(
    "tp,ep,qcp,prefill,graph,verify,expected",
    [
        (8, 8, 1, 32768, 0, 1, 4096),
        (8, 8, 1, 32769, 0, 1, 4097),
        (8, 8, 1, 16, 129, 1, 17),
        (8, 8, 1, 16, 0, 4, 9),
        (8, 8, 8, 32768, 0, 1, 32768),
        (4, 8, 1, 32768, 0, 1, 32768),
    ],
)
def test_mega_moe_capacity_per_rank(
    monkeypatch, tp, ep, qcp, prefill, graph, verify, expected
):
    for key, value in {
        "chunked_prefill_size": prefill,
        "prefill_graph_max_tokens": graph,
        "max_num_seqs": 16,
        "max_cudagraph_capture_size": 17,
        "speculative_num_draft_tokens": verify,
    }.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    for rank in range(tp):
        mapping = Mapping(
            rank=rank,
            world_size=8,
            attn_tp_size=tp,
            attn_qcp_size=qcp,
            moe_tp_size=1,
            moe_ep_size=ep,
        )
        assert _mxfp4_mega_moe_capacity(mapping) == expected


@pytest.mark.parametrize("max_model_len", [None, 0])
def test_unchunked_mxfp4_megamoe_requires_max_model_len(monkeypatch, max_model_len):
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=2, moe_tp_size=1, moe_ep_size=8
    )
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", -1)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", max_model_len)
    with pytest.raises(ValueError, match="--max-model-len"):
        mega_moe_capacity(mapping.attn.dp_size)


@pytest.mark.parametrize(
    "backend", [MoeBackend.MEGA_MOE, MoeBackend.DEEP_GEMM_MEGA_MOE]
)
@pytest.mark.parametrize("attn_tp", [1, 2])
def test_qwen4_mxfp4_plan_and_checkpoint(monkeypatch, backend, attn_tp):
    if not deep_gemm._HAS_DEEP_GEMM:
        pytest.skip("Blackwell DeepGEMM registry required; test tensors stay on CPU")
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", backend)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
    monkeypatch.setattr(
        process_group_manager, "get_device_process_group", lambda group: None
    )
    mapping = Mapping(
        rank=2, world_size=4, attn_tp_size=attn_tp, moe_tp_size=1, moe_ep_size=4
    )
    for key, value in {
        "mapping": mapping,
        "chunked_prefill_size": 128,
        "prefill_graph_max_tokens": 0,
        "max_num_seqs": 32,
        "max_cudagraph_capture_size": 16,
        "speculative_num_draft_tokens": 4,
    }.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    config = Qwen4ExpTextConfig(
        hidden_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    quant = Mxfp4Config.from_config(
        {
            "quant_method": "mxfp4",
            "modules_to_not_convert": [
                "model.layers.0.mlp.shared_expert.gate_proj",
                "model.layers.0.mlp.shared_expert.up_proj",
                "model.layers.0.mlp.shared_expert.down_proj",
            ],
        }
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        block = Qwen3_5MoeSparseMoeBlock(
            config, mapping, quant, layer_index=0, prefix="model.layers.0.mlp"
        )
    finally:
        torch.set_default_dtype(previous)
    experts = block.experts
    assert experts.plan["apply_kernel_name"] == "deep_gemm_mxfp4_mega_moe_apply"
    assert experts.plan["persistent_max_num_tokens_per_gpu"] == 128
    assert block.shared_expert.gate_up_proj.weight.dtype == torch.bfloat16
    assert block.shared_expert.gate_up_proj.weight.shape == (256, 128)
    assert block.shared_expert.down_proj.weight.shape == (128, 128)
    container = nn.Module()
    container.model = nn.Module()
    layer = nn.Module()
    layer.mlp = block
    container.model.layers = nn.ModuleList([layer])
    weights = []
    for expert_id in range(8):
        for proj, rows, cols in [
            ("gate_proj", 128, 128),
            ("up_proj", 128, 128),
            ("down_proj", 128, 128),
        ]:
            prefix = f"model.language_model.layers.0.mlp.experts.{expert_id}.{proj}"
            weights += [
                (
                    f"{prefix}.weight",
                    torch.full((rows, cols // 2), expert_id + 1, dtype=torch.uint8),
                ),
                (
                    f"{prefix}.weight_scale",
                    torch.full((rows, cols // 32), 120 + expert_id, dtype=torch.uint8),
                ),
            ]
    load_qwen4_exp_weights(
        container, config, mapping, weights, quant_config=None, include_visual=False
    )
    # Rank 2 owns experts 4 and 5; loading other ranks must not overwrite them.
    for local_id, expert_id in enumerate([4, 5]):
        assert torch.all(experts.w13_weight[local_id] == expert_id + 1)
        assert torch.all(experts.w2_weight[local_id] == expert_id + 1)
        assert torch.all(experts.w13_weight_scale[local_id] == 120 + expert_id)
        assert torch.all(experts.w2_weight_scale[local_id] == 120 + expert_id)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Run with python -m torch.distributed.run --nproc-per-node=2",
)
@torch.no_grad()
def test_distributed_qwen4_shared_expert_forward(monkeypatch):
    import torch.distributed as dist
    import torch.nn.functional as F

    from tokenspeed.runtime.layers.linear import LinearBase

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        group = dist.group.WORLD
        monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.MEGA_MOE)
        monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
        monkeypatch.setattr(
            process_group_manager, "get_device_process_group", lambda _: group
        )
        mapping = Mapping(
            rank=group.rank(),
            world_size=group.size(),
            attn_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=group.size(),
        )
        for key, value in {
            "mapping": mapping,
            "chunked_prefill_size": 64,
            "prefill_graph_max_tokens": 0,
            "max_num_seqs": 8,
            "max_cudagraph_capture_size": 8,
            "speculative_num_draft_tokens": 1,
        }.items():
            monkeypatch.setitem(global_server_args_dict, key, value)
        config = Qwen4ExpTextConfig(
            hidden_size=512,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=256,
        )
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("cuda"):
                block = Qwen3_5MoeSparseMoeBlock(
                    config,
                    mapping,
                    Mxfp4Config.from_config({"quant_method": "mxfp4"}),
                    layer_index=0,
                    prefix="model.layers.0.mlp",
                )
        finally:
            torch.set_default_dtype(previous)
        torch.manual_seed(19)
        for name, parameter in block.named_parameters():
            if parameter.dtype == torch.uint8:
                (
                    parameter.random_(120, 123)
                    if "scale" in name
                    else parameter.random_(0, 256)
                )
            else:
                parameter.normal_(0, 0.02)
        for module in block.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
        block.experts.process_weights_after_loading(block.experts)
        block.warmup()
        assert block.experts._moe_backend_state.num_shared_experts == 0
        for rows in (7, 0):
            n = rows if group.rank() == 0 else rows + 3
            x = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
            # Obtain routed output through the real selected backend, then
            # independently compute the BF16 shared expert and sigmoid gate.
            logits, _ = block.gate(x)
            routes = (
                block.topk(x, logits)
                if n
                else block.topk.empty_topk_output(
                    x.device,
                    hidden_states=x,
                    router_logits=logits,
                )
            )
            routed = block.experts(
                hidden_states=x,
                topk_output=routes,
                num_global_tokens=rows * group.size() + 3 * (group.size() - 1),
                max_num_tokens_per_gpu=rows + 3,
                do_finalize=True,
                routing_staged=False,
            ).clone()
            gate, up = F.linear(x, block.shared_expert.gate_up_proj.weight).chunk(2, -1)
            shared = F.linear(
                (F.silu(gate.float()) * up.float()).to(x.dtype),
                block.shared_expert.down_proj.weight,
            )
            shared_gate = torch.sigmoid(
                F.linear(x.float(), block.shared_expert_gate.weight.float())
            )
            expected = (routed.float() + shared.float() * shared_gate).to(x.dtype)
            actual = block(
                x, rows * group.size() + 3 * (group.size() - 1), rows + 3, None
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp,rows", [(2, 2), (4, 16), (8, 16), (8, 32)])
def test_tep_hc_token_ownership(tp, rows):
    residual = torch.arange(rows * 32).reshape(rows, 32)
    residuals = (residual, residual + 1, residual[:, :4])
    for rank in range(tp):
        mapping = Mapping(
            rank=rank, world_size=tp, attn_tp_size=tp, moe_tp_size=1, moe_ep_size=tp
        )
        shard = _MegaMoERows.for_decode(mapping, rows)
        assert shard is not None
        assert shard.start == rank * (rows // tp)
        assert shard.rows == rows
        local = shard.local_residuals(residuals)
        for part, full in zip(local, residuals, strict=True):
            torch.testing.assert_close(part, full.chunk(tp)[rank])


@pytest.mark.parametrize(
    "tp,ep,qcp,rows",
    [
        (8, 8, 1, 0),
        (8, 8, 1, 4),
        (8, 8, 1, 12),
        (4, 8, 1, 16),
        (8, 8, 8, 16),
        (1, 1, 1, 8),
    ],
)
def test_tep_preserves_other_row_layouts(tp, ep, qcp, rows):
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=tp,
        attn_qcp_size=qcp,
        moe_tp_size=1,
        moe_ep_size=ep,
    )
    assert _MegaMoERows.for_decode(mapping, rows) is None


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 4,
    reason="Run with torchrun --nproc-per-node=4 on PPUs",
)
@torch.no_grad()
def test_tep_draft_returns_live_rows(monkeypatch):
    import torch.distributed as dist
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.thirdparty.sail_mega_moe import destroy_buffers

    from tokenspeed.runtime.distributed import comm_ops
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.linear import LinearBase
    from tokenspeed.runtime.models.qwen4_exp_nextn import Qwen4ExpDraftModel

    if not current_platform().is_ppu:
        pytest.skip("PPU MegaMoE required")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    previous = torch.get_default_dtype()
    dist.init_process_group("nccl", device_id=device)
    try:
        mapping = Mapping(
            rank=dist.get_rank(),
            world_size=4,
            attn_tp_size=4,
            moe_tp_size=1,
            moe_ep_size=4,
        )
        backend = NcclBackend()
        monkeypatch.setattr(comm_ops, "get_global_backend", lambda: backend)
        monkeypatch.setattr(
            process_group_manager,
            "get_process_group",
            lambda *args, **kwargs: dist.group.WORLD,
        )
        monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.MEGA_MOE)
        monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
        for key, value in {
            "mapping": mapping,
            "chunked_prefill_size": 64,
            "prefill_graph_max_tokens": 0,
            "max_num_seqs": 8,
            "max_cudagraph_capture_size": 8,
            "speculative_num_draft_tokens": 4,
        }.items():
            monkeypatch.setitem(global_server_args_dict, key, value)
        config = Qwen4ExpTextConfig(
            hidden_size=1024,
            hc_lowrank=128,
            vocab_size=512,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            max_position_embeddings=128,
            num_experts=16,
            num_experts_per_tok=4,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=0,
        )
        config.dtype = torch.bfloat16
        torch.set_default_dtype(torch.bfloat16)
        quant = Mxfp4Config.from_config(
            {"quant_method": "mxfp4", "fp8_channelwise_layers": []}
        )
        with torch.device(device):
            draft = Qwen4ExpDraftModel(config, mapping, quant, prefix="mtp")
        layer = draft.layers[0]
        for name, param in draft.named_parameters():
            param.fill_(127 if "scale" in name and param.dtype == torch.uint8 else 0)
        for module in layer.mlp.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
        experts = layer.mlp.experts
        experts.process_weights_after_loading(experts)
        assert experts.plan["persistent_max_num_tokens_per_gpu"] == 16

        # Replace the KV cache lookup while preserving step-zero row selection.
        def attention(positions, mixed, ctx):
            return (
                mixed
                if ctx.gather_ids is None
                else mixed.index_select(0, ctx.gather_ids)
            )

        monkeypatch.setattr(layer, "self_attention", attention)
        ids = torch.arange(8, device=device)
        inputs = torch.zeros(8, config.hc_count * config.hidden_size, device=device)
        for live_rows in (8, 2):
            ctx = ForwardContext(
                attn_backend=None,
                token_to_kv_pool=None,
                bs=live_rows,
                num_extends=0,
                input_num_tokens=8,
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, live_rows, 1),
                collective_num_tokens=live_rows,
            )
            if live_rows == 2:
                ctx.draft_narrowing = object()
                ctx.gather_ids = torch.tensor([3, 7], device=device)
            output, (residual,) = draft(ids, ids, ctx, input_embeds=inputs)
            assert output.shape == (live_rows, config.hidden_size)
            assert residual.shape == (live_rows, inputs.shape[1])
    finally:
        torch.set_default_dtype(previous)
        destroy_buffers()
        dist.destroy_process_group()
