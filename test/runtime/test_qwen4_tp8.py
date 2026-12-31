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

"""Configuration and routing checks for the Qwen4 TP8 decode path."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.qwen4_ppu_monokernel import validate_tp8_decode
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.utils.hf_transformers_utils import get_config
from tokenspeed.runtime.utils.server_args import (
    draft_takes_decode_monokernel,
    prepare_server_args,
)


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_native_weight_layout(tmp_path, prefix):
    from safetensors.torch import save_file

    from tokenspeed.runtime.models.qwen4_tp8 import _Weights

    shard = "model.safetensors"
    names = ("embed_tokens.weight", "layers.0.proj", "hyper_connection_mixer.up")
    tensors = {prefix + name: torch.tensor([i]) for i, name in enumerate(names)}
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp4"}})
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard)})
    )
    weights = _Weights(str(tmp_path), online_fp8=frozenset())
    for i, name in enumerate(names):
        assert weights.read(weights.text_prefix + name)[""].item() == i


def test_tp8_reads_the_same_dense_fp8_rows_as_the_target(tmp_path):
    from safetensors.torch import save_file

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4MoeTextConfig
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.models.qwen4_exp_dense_fp8 import (
        _target_quant_config,
        qwen4_dense_weights,
    )
    from tokenspeed.runtime.models.qwen4_tp8 import _Weights

    prefix = "model.language_model.layers.0."
    proj = prefix + "linear_attn.out_proj"
    draft = "mtp.layers.0.self_attn.o_proj"
    quant = {"quant_method": "mxfp4", "ignore": [proj, draft]}
    # 57 / (84 / 448) is a half-way case between 288 and 320 in E4M3.
    weight = torch.tensor([[57, 84], [0, 0]], dtype=torch.bfloat16)
    tensors = {f"{proj}.weight": weight, f"{draft}.weight": weight.clone()}
    shard = "model.safetensors"
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quant}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard)})
    )

    original = Mxfp4Config.from_config(quant)
    _, online = _target_quant_config(
        Qwen4MoeTextConfig(quantize_dense_fp8=True), original
    )
    ordinary = dict(qwen4_dense_weights(tensors.items(), online))
    assert ordinary[f"{draft}.weight"].dtype == torch.bfloat16
    packed = _Weights(str(tmp_path), online_fp8=online).read(prefix)
    for name in ("weight", "weight_scale"):
        actual = packed[f"linear_attn.out_proj.{name}"]
        expected = ordinary[f"{proj}.{name}"]
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    ppu = replace(current_platform(), vendor="thead")
    monkeypatch.setattr(
        "tokenspeed.runtime.utils.server_args.current_platform", lambda: ppu
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.sampling.registry.current_platform", lambda: ppu
    )
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "ple_layer_ids": [2],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_value_heads": 32,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "indexer_head_dim": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "hidden_size": 2048,
            "hc_lowrank": 256,
            "hc_count": 4,
            "num_experts": 256,
            "moe_intermediate_size": 512,
            "num_experts_per_tok": 8,
            "vocab_size": 248320,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _args(path, sampling_backend="greedy", *extra):
    return prepare_server_args(
        [
            "--model",
            path,
            "--tensor-parallel-size",
            "8",
            "--moe-backend",
            "deep_gemm",
            "--speculative-algorithm",
            "MTP",
            "--decode-monokernel",
            "--kv-cache-dtype",
            "fp8_e4m3",
            "--mamba-ssm-dtype",
            "bfloat16",
            "--sampling-backend",
            sampling_backend,
            *extra,
        ]
    )


_TREE_ARGS = (
    "--speculative-num-steps",
    "5",
    "--speculative-eagle-topk",
    "4",
    "--speculative-num-draft-tokens",
    "16",
    "--grammar-backend",
    "none",
)


@pytest.mark.parametrize(
    "sampling_backend,draft_head", [("greedy", "bf16"), ("sonic", "int8")]
)
def test_tree_contract(checkpoint, monkeypatch, sampling_backend, draft_head):
    monkeypatch.setenv("TOKENSPEED_PPU_DRAFT_HEAD", draft_head)
    args = _args(checkpoint, sampling_backend, *_TREE_ARGS)
    config = get_config(checkpoint, trust_remote_code=False).text_config
    validate_tp8_decode(config, args)
    with monkeypatch.context() as invalid:
        invalid.setattr(args, "speculative_num_draft_tokens", 15)
        with pytest.raises(ValueError, match="5/4/16"):
            validate_tp8_decode(config, args)
    args.mapping.lm_head.tp_size = 1
    with pytest.raises(ValueError, match="LM head TP8"):
        validate_tp8_decode(config, args)


def test_flash_next_serves_prefill_with_ep_and_packs_tp8_for_decode(
    checkpoint, monkeypatch
):
    config = get_config(checkpoint, trust_remote_code=False).text_config
    config.hidden_size = 2560
    config.hc_lowrank = 320
    config.num_hidden_layers = 48
    config.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 12
    config.num_attention_heads = 24
    config.linear_num_value_heads = 48
    config.num_experts = 512
    config.num_experts_per_tok = 10
    config.moe_intermediate_size = config.shared_expert_intermediate_size = 640
    args = _args(
        checkpoint, "sonic", "--ep-size", "8", "--moe-tp-size", "1", *_TREE_ARGS
    )
    validate_tp8_decode(config, args)
    with monkeypatch.context() as tree_env:
        tree_env.setenv("TOKENSPEED_PPU_DRAFT_HEAD", "int8")
        with pytest.raises(ValueError, match="5/1/6"):
            validate_tp8_decode(config, args)
    with pytest.raises(ValueError, match="EP8"):
        validate_tp8_decode(config, _args(checkpoint, "greedy"))
    config.linear_num_value_heads = 32
    with pytest.raises(ValueError, match="Flash-Next"):
        validate_tp8_decode(config, args)
    config.linear_num_value_heads = 48
    args.speculative_num_steps = 3
    args.speculative_eagle_topk = 1
    args.speculative_num_draft_tokens = 4
    validate_tp8_decode(config, args)
    args.sampling_backend = "greedy"
    with pytest.raises(ValueError, match="sonic"):
        validate_tp8_decode(config, args)
    args.sampling_backend = "sonic"
    args.speculative_num_steps = 5
    args.speculative_num_draft_tokens = 6
    validate_tp8_decode(config, args)
    key = "TOKENSPEED_PPU_DRAFT_HEAD"
    monkeypatch.setenv(key, "int8")
    validate_tp8_decode(config, args)
    args.speculative_num_steps, args.speculative_num_draft_tokens = 3, 4
    with pytest.raises(ValueError, match="5/1/6"):
        validate_tp8_decode(config, args)
    args.speculative_num_steps, args.speculative_num_draft_tokens = 5, 6
    args.sampling_stream = "per-request"
    with pytest.raises(ValueError, match="sampling-stream batch"):
        validate_tp8_decode(config, args)
    args.sampling_stream = "batch"
    args.mapping.lm_head.tp_size = 1
    with pytest.raises(ValueError, match="LM head TP8"):
        validate_tp8_decode(config, args)


def test_qwen4_chain_requires_bf16_draft_head(checkpoint, monkeypatch):
    key = "TOKENSPEED_PPU_DRAFT_HEAD"
    config = get_config(checkpoint, trust_remote_code=False).text_config
    args = _args(checkpoint)
    monkeypatch.setenv(key, "int8")
    with pytest.raises(ValueError, match="Tree 5/4/16"):
        validate_tp8_decode(config, args)
    monkeypatch.setenv(key, "int4")
    with pytest.raises(ValueError, match="must be bf16 or int8"):
        validate_tp8_decode(config, args)


@pytest.mark.parametrize("sampling_backend", ["greedy", "triton", "sonic"])
def test_original_config_selects_target_and_draft(checkpoint, sampling_backend):
    args = _args(checkpoint, sampling_backend)
    assert args.sampling_backend == sampling_backend
    target = get_config(checkpoint, trust_remote_code=False)
    draft = get_config(
        checkpoint,
        trust_remote_code=False,
        is_draft_worker=True,
        speculative_algorithm="MTP",
    )
    assert target.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert target.text_config.model_type == "qwen4_moe_text"
    assert draft.architectures == ["Qwen4ExpForCausalLMNextN"]
    assert draft_takes_decode_monokernel(
        args.decode_monokernel, target.architectures, draft.architectures
    )
    assert not draft_takes_decode_monokernel(
        False, target.architectures, draft.architectures
    )
    assert draft.text_config.num_hidden_layers == 1
    assert draft.text_config.ple_layer_ids == []
    validate_tp8_decode(target.text_config, args)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("enable_replay_ssm", False, "ReplaySSM"),
        ("kv_cache_dtype", "bfloat16", "FP8"),
        ("speculative_num_steps", 2, "MTP"),
        ("enable_memory_saver", True, "release"),
        ("speculative_eagle_topk", 2, "MTP"),
        ("sampling_backend", "triton_full", "sampling-backend"),
    ],
)
def test_rejects_incompatible_verify(checkpoint, name, value, message):
    args = _args(checkpoint, "greedy")
    setattr(args, name, value)
    config = get_config(checkpoint, trust_remote_code=False)
    with pytest.raises(ValueError, match=message):
        validate_tp8_decode(config.text_config, args)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (
            "layer_types",
            (["linear_attention"] * 2 + ["full_attention", "linear_attention"]) * 10,
        ),
        ("rms_norm_eps", 1e-5),
        ("shared_expert_intermediate_size", 1024),
        ("norm_topk_prob", False),
        ("ple_table_layout", "peer_sharded"),
    ],
)
def test_rejects_incompatible_target_config(checkpoint, field, value):
    config = get_config(checkpoint, trust_remote_code=False).text_config
    setattr(config, field, value)
    with pytest.raises(ValueError, match="Qwen4-35B-A3B"):
        validate_tp8_decode(config, _args(checkpoint, "greedy"))


def _resolve_model(architecture, *, enabled):
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.model_loader.utils import get_model_architecture

    config = ModelConfig.__new__(ModelConfig)
    config.hf_config = config.hf_text_config = Qwen4ExpTextConfig(
        architectures=[architecture], decode_monokernel=enabled
    )
    config.quantization = None
    config.model_profile_architecture = architecture
    model_cls, name = get_model_architecture(config)
    assert name == architecture
    return model_cls


@pytest.fixture
def ppu_model(monkeypatch):
    from tokenspeed.runtime.models import qwen4_exp_monokernel

    ppu = replace(current_platform(), vendor="thead")
    monkeypatch.setattr(qwen4_exp_monokernel, "current_platform", lambda: ppu)
    return _resolve_model


def test_target_uses_plan_only_for_single_request_verify(ppu_model):
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.models.qwen4_tp8 import TP8Target

    model_cls = ppu_model("Qwen4MoeForConditionalGeneration", enabled=True).model_cls
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList()
    model.layers_to_capture = set()
    model.monokernel_state = None
    model.embed_tokens = lambda ids: ids
    model.hyper_connection_mixer = SimpleNamespace(mix=lambda x, normalized: (x, [x]))
    ids = torch.arange(16)
    verified = torch.ones_like(ids)
    plan = TP8Target.__new__(TP8Target)
    plan.flash_next = False
    plan.forward = lambda *args: (verified, [])
    model.tp8_target = plan
    ctx = SimpleNamespace(forward_mode=ForwardMode.DECODE, bs=1)
    assert model(ids, ids, ctx)[0] is verified
    embeds = torch.zeros(16, 8)
    assert model(ids, ids, ctx, input_embeds=embeds)[0] is embeds
    ctx.bs = 2
    assert model(ids, ids, ctx)[0] is ids
    ctx.bs, ctx.forward_mode = 1, ForwardMode.EXTEND
    assert model(ids, ids, ctx)[0] is ids


def test_ordinary_mtp_keeps_the_eagle_drafter(ppu_model):
    from tokenspeed.runtime.execution.drafter import get_drafter_impl
    from tokenspeed.runtime.execution.drafter.eagle import Eagle

    cls = ppu_model("Qwen4ExpForCausalLMNextN", enabled=False)
    assert get_drafter_impl("MTP", cls.__new__(cls)) is Eagle


@pytest.mark.parametrize("monokernel", [False, True])
def test_chain_commits_the_accepted_conv_window(monokernel):
    """The next verify must see the previous partial acceptance across a page move."""
    if not (torch.cuda.is_available() and current_platform().is_ppu):
        pytest.skip("Requires PPU GDN replay")
    from test.runtime.test_gdn_state_paging import _ContractPool, _mamba_config_pair

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.registry import _gdn_linear_attn_backend
    from tokenspeed.runtime.utils.server_args import ServerArgs

    config, spec = _mamba_config_pair(
        torch,
        heads=2,
        head_dim=128,
        spec_tokens=4,
        max_bs=1,
        device="cuda",
        replay_ssm=True,
    )
    linear = replace(config.component(LinearAttnConfig), num_v_heads=4)
    args = ServerArgs(
        model="unused", enable_deferred_gdn_state=True, decode_monokernel=monokernel
    )
    backend = _gdn_linear_attn_backend(args, replace(config, components=(spec, linear)))
    conv = torch.zeros(3, 1024, 3, device="cuda", dtype=torch.bfloat16)
    pool = _ContractPool(
        {0: ("linear_attention", conv, conv.new_zeros((3, 4, 128, 128)))}
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(1)
    backend.preallocate_verify_workspace(1, 4)
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    frontier = slots.new_full((3,), 4)
    stopped = torch.zeros_like(frontier, dtype=torch.bool)
    gates = conv.new_zeros((4,), dtype=torch.float32)
    history = conv[1].T.clone()
    for page, accepted in [(1, 1), (2, 2)]:
        backend.refresh_decode_metadata(
            1,
            1,
            slots,
            frontier[1:2] + 4,
            forward_mode=ForwardMode.DECODE,
            block_tables={"linear_attention": slots.new_tensor([[1, page]])},
        )
        backend.prepare_pending_recurrent_state(slots, frontier, allow_defer=True)
        x = conv.new_empty((4, 1024)).normal_()
        raw = torch.cat((history, x))
        history = raw[accepted : accepted + 3]
        if monokernel:
            # A TP8 layer publishes all three taps at every candidate row.
            windows, dest, replay = backend.fused_verify_operands(0, gates, gates)
            windows[dest.long()] = raw.unfold(0, 3, 1)[1:]
            replay.zero_()
        else:
            backend.forward_decode(
                None,
                None,
                None,
                layer=None,
                token_to_kv_pool=pool,
                bs=1,
                mixed_qkv=x,
                conv_weights=conv.new_ones((1024, 4)),
                bias=None,
                activation="silu",
                key_dim=256,
                value_dim=512,
                attention_tp_size=1,
                head_k_dim=128,
                head_v_dim=128,
                a=conv.new_zeros((4, 4)),
                b=conv.new_zeros((4, 4)),
                A_log=gates,
                dt_bias=gates,
                layer_id=0,
            )
        backend.prepare_recurrent_state_acceptance(stopped, frontier, allow_defer=True)
        backend.commit_verified_state(slots.new_tensor([accepted]), accepted_path=None)
        frontier[1] += accepted
        assert torch.equal(conv[page], history.T)


@pytest.mark.parametrize("sharded,rows", [(True, 4), (False, 1)])
def test_flash_next_chain_passes_proposal_scores(monkeypatch, sharded, rows):
    from tokenspeed.runtime.models import qwen4_tp8 as tp

    plan = tp.TP8Draft.__new__(tp.TP8Draft)
    plan.flash_next = True
    plan.layer = SimpleNamespace(hidden_size=2560)
    plan.weights = plan.embedding = plan.head = object()
    written = []
    cache = SimpleNamespace(tree=None)
    monkeypatch.setattr(tp, "_paged", lambda *args, **kwargs: cache)

    def draft(ids, h, selected, y, packed, kv, emb, head, logits, token):
        assert kv is cache and token is None
        assert selected.tolist() == ([2] if rows == 4 else [7])
        assert logits.shape == (31040,)
        logits.fill_(-2)
        logits[11] = 2
        y.copy_(h[2:3] if rows == 4 else h)

    def gather(logits, *args, **kwargs):
        assert kwargs["require_full_vocab"]
        return logits.repeat(1, 8)

    plan.run = SimpleNamespace(
        rank=0, draft=draft, scratch=SimpleNamespace(hidden=torch.empty(16, 10240))
    )
    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(
            sparse_topk=SimpleNamespace(clear_qsa=lambda: written.append(1))
        ),
        token_to_kv_pool=None,
        forward_mode=None,
        draft_narrowing=object() if rows == 4 else None,
        gather_ids=torch.tensor([2]),
        capture_hidden_mode=SimpleNamespace(need_capture=lambda: True),
    )
    processor = SimpleNamespace(
        sampled_logits_vocab_sharded=sharded,
        sampled_vocab_shard=lambda logits, head: SimpleNamespace(
            logits=logits,
            tp_size=8,
            tp_group=tuple(range(8)),
            vocab_start=0,
            columns=31040,
        ),
        _finish_logits=gather,
    )
    h = torch.arange(rows * 10240, dtype=torch.float32).view(rows, 10240)
    ids = torch.arange(7, 7 + rows)
    result = plan.forward(ctx, ids, ids, h, processor, None)
    assert result.next_token_ids is None
    assert (result.next_token_logits is None) == sharded
    assert (result.vocab_shard is not None) == sharded
    scores = result.vocab_shard.logits if sharded else result.next_token_logits
    assert scores.shape == (1, 31040 if sharded else 248320)
    assert scores[0, 11] == 2 and scores[0, 12] == -2
    torch.testing.assert_close(result.hidden_states, h[2:3] if rows == 4 else h)
    assert written == ([1] if rows == 4 else [])


@pytest.mark.parametrize("rows,sampling_stream", [(4, "per-request"), (6, "batch")])
def test_flash_next_chain_records_proposals_in_write_slot(
    monkeypatch, rows, sampling_stream, ppu_model
):
    from test.runtime.drafter_prefill_graph_test_utils import ToyBackend, ToyRunner

    from tokenspeed.runtime.execution.drafter import get_drafter_impl
    from tokenspeed.runtime.execution.drafter.eagle import EagleDraftInput
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.models import qwen4_tp8 as tp
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools

    start = 3 * 31040
    pools = SpeculativeSamplingPools(
        temperature=torch.ones(2),
        top_k=torch.tensor([1, 20], dtype=torch.int32),
        top_p=torch.full((2,), 0.95),
        seed=torch.tensor([11, 20]),
    )
    # Read the active request from slot 1, but publish the new draft to slot 0.
    ib = InputBuffers(1, rows, state_write_padding_pool_index=0, device="cpu")
    ib.req_pool_indices_buf[0] = 1
    ib.seq_lens_buf[0] = 4 + rows
    ib.positions_buf.copy_(torch.arange(4, 4 + rows))
    states = RuntimeStates(1, 248320, 248320, rows, device="cpu")
    states.valid_cache_lengths[1] = 4
    states.init_draft_probs(
        spec_num_tokens=rows, reject_threshold=2.0, shard=(start, 31040)
    )
    sampler = DraftProposalSampler(
        pools=pools,
        runtime_states=states,
        input_buffers=ib,
        spec_num_tokens=rows,
        sampling_stream=sampling_stream,
        vocab_map=None,
        device="cpu",
    )
    plan = tp.TP8Draft.__new__(tp.TP8Draft)
    plan.flash_next = True
    plan.layer = plan.weights = plan.head = plan.embedding = object()
    plan.chain_head = object()
    monkeypatch.setattr(tp, "_paged", lambda *args, **kwargs: None)
    processor = SimpleNamespace(
        sampled_logits_vocab_sharded=True,
        logit_scale=None,
        final_logit_softcapping=None,
        sampled_vocab_shard=lambda logits, head: SimpleNamespace(
            logits=logits,
            tp_size=8,
            tp_group=tuple(range(8)),
            vocab_start=start,
            columns=31040,
        ),
    )

    def propose(shard, inputs, step):
        assert inputs.top_k[inputs.slots].item() == 32
        inputs.draft_probs[inputs.writes, step] = 0
        inputs.draft_probs[inputs.writes, step, step] = 1
        return torch.tensor([shard.vocab_start + step], dtype=torch.int32)

    def chain(ids, hidden, packed, cache, embedding, head, *, sample, **kwargs):
        assert head is (plan.chain_head if rows == 6 else plan.head)
        return torch.stack(
            [sample(torch.zeros(1, 31040), step) for step in range(rows - 1)], dim=1
        )

    if sampling_stream == "per-request":
        # Eagle.sample_draft_step sends the shard to the regular sampler.
        sampler.propose_vocab_shard = lambda shard, *, step: torch.tensor(
            [shard.vocab_start + step], dtype=torch.int32
        )
    else:
        plan._propose_flash_next = propose
    plan.run = SimpleNamespace(
        rank=3,
        draft_chain=chain,
        bind_q38_proposal=lambda head, slots, top_k: head,
    )
    cls = ppu_model("Qwen4ExpForCausalLMNextN", enabled=True)
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.tp8_draft = plan
    model.logits_processor = processor
    model.lm_head = None
    engine = get_drafter_impl("MTP", model)(
        spec_num_tokens=rows,
        spec_num_steps=rows - 1,
        draft_model_runner=ToyRunner(model, "cpu", world_size=8),
        attn_backend=ToyBackend("cpu"),
        input_buffers=ib,
        runtime_states=states,
    )
    engine.draft_sampler = sampler
    inp = EagleDraftInput(
        input_num_tokens=rows,
        num_extends=0,
        accept_lengths=torch.tensor([2]),
        forward_mode=ForwardMode.DECODE,
        base_model_output=torch.arange(rows),
        base_out_hidden_states=torch.zeros(rows, 10240, dtype=torch.bfloat16),
    )
    pools.top_k[1] = 32
    tokens = engine.draft(inp)
    assert tokens.tolist() == [list(range(start, start + rows - 1))]
    if sampling_stream == "per-request":
        return
    assert not states.invalid_draft_rows(
        ib.state_write_req_pool_indices_buf, tokens
    ).any()
    assert (states.draft_sample_ids[1] == -1).all()
    plan.run.rank = 2
    with pytest.raises(ValueError, match="rank order"):
        engine.draft(inp)


@pytest.mark.parametrize("rows", [4, 6])
def test_flash_next_chain_replay_matches_proposals(rows):
    """Single PPU: real device window and proposal sampler, synthetic decoder.

    Change acceptance after capture and compare the sampled window and recorded
    distributions with eager proposals. A non-monotone page table checks
    that the single-row steps use physical rather than logical locations.
    """
    from tokenspeed_kernel.platform import current_platform

    if not (torch.cuda.is_available() and current_platform().is_ppu):
        pytest.skip("Requires PPU Gluon")
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext, PagedCache

    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools

    dev = torch.device("cuda", torch.cuda.current_device())

    def ints(data):
        return torch.tensor(data, device=dev, dtype=torch.int32)

    def buf(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, device=dev, dtype=dtype)

    # Sixteen-bit ring keys and three MRoPE axes share one staging allocation.
    ids, accepted, pool = (
        ints([17, 33, 62, 23, 251, 206][:rows]),
        ints([2]),
        ints([1]).long(),
    )
    valid = ints([11, 61, 5])
    table = ints([3, 1, 2])
    hidden = (
        torch.arange(rows, device=dev)
        .view(rows, 1)
        .expand(rows, 10240)
        .bfloat16()
        .contiguous()
    )
    pos = torch.arange(61, 61 + rows, device=dev)
    locations = table[pos // 64].long() * 64 + pos % 64
    cache = PagedCache(
        ints([61 + rows]),
        table,
        table,
        ints([1]),
        buf(256, 256, dtype=torch.uint8),
        buf(256, 256, dtype=torch.uint8),
        pos.expand(3, -1),
        buf(192, 64),
        (buf(4, 128), buf(3, dtype=torch.int64), buf(4, dtype=torch.int64), locations),
        (buf(4, 512), buf(2, 8192), buf(4, 3, dtype=torch.int64)),
        (64, 192, 0, 512, 8192, 3),
        buf(rows, 64, dtype=torch.float32),
        64,
    )
    pools = SpeculativeSamplingPools(
        temperature=torch.full((3,), 0.8, device=dev),
        top_k=ints([1, 20, 1]),
        top_p=torch.full((3,), 0.95, device=dev),
        seed=ints([7, 538, 99]).long(),
    )
    ib = SimpleNamespace(
        req_pool_indices_buf=pool,
        state_write_req_pool_indices_buf=pool,
        seq_lens_buf=ints([61 + rows]),
        max_bs=1,
    )
    states = RuntimeStates(2, 248320, 248320, rows, device=dev)
    states.valid_cache_lengths.copy_(valid)
    states.init_draft_probs(spec_num_tokens=rows, reject_threshold=2.0)
    states.draft_probs.zero_()
    sampler = DraftProposalSampler(
        pools=pools,
        runtime_states=states,
        input_buffers=ib,
        spec_num_tokens=rows,
        sampling_stream="per-request",
        vocab_map=None,
        device=dev,
    )
    run = FlashNext.TP8Decode.__new__(FlashNext.TP8Decode)
    run.counter = ints([0])
    seen = buf(rows - 1, 5, dtype=torch.int64)
    base = torch.arange(31040, device=dev)

    # Both rows of the real sampler and the hidden-state input affect the
    # following step. Reusing either the first token or the first logits fails.
    def scores(h, token):
        peak = (h[0, 0].long() * 701 + token.long() * 13) % 31040
        return (-(base - peak).abs().float() / 3).bfloat16()

    def execute():
        sampler.prepare_round(accepted, num_extends=0)
        steps = []

        def draft(
            tokens, x, selected, y, packed, kv, embedding, head, out, token, *, direct
        ):
            assert direct == (rows == 6)
            i = len(steps)
            steps.append(i)
            assert x.shape == ((rows, 10240) if i == 0 else (1, 10240))
            assert y.data_ptr() != x.data_ptr() and token is None
            assert kv.staging[0] is cache.staging[0]
            kv.check(dev, tokens.numel(), draft=True)
            assert kv.scores.data_ptr() == cache.scores.data_ptr()
            index = selected.long() if i == 0 else torch.zeros_like(pool)
            last = tokens.index_select(0, index)
            y.copy_(x.index_select(0, index) + i + 1)
            out.copy_(scores(y, last))
            seen[i, 0].copy_(kv.seq_lens[0])
            seen[i, 1].copy_(last[0])
            seen[i, 2].copy_(y[0, 0])
            seen[i, 3].copy_(kv.pos[0, 0])
            seen[i, 4].copy_(kv.staging[3][0])

        def sample(shard, step):
            # Simulate a gathered TP8 head with identical non-local shards.
            return sampler.propose(shard.repeat(1, 8), step=step)

        run.draft = draft
        return run.draft_chain(
            ids,
            hidden,
            None,
            cache,
            None,
            None,
            accepted=accepted,
            pool_index=pool,
            valid_lengths=valid,
            on_prefix=lambda: None,
            sample=sample,
        )

    execute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = execute()
    for count in (1, rows, *range(2, rows)):
        accepted.fill_(count)
        sampler.prepare_round(accepted, num_extends=0)
        tokens = [ids[count - 1 : count]]
        y = hidden[count - 1 : count]
        expected_rows = []
        for i in range(rows - 1):
            y = y + i + 1
            logits = scores(y, tokens[-1]).view(1, -1).repeat(1, 8)
            end = 61 + count + i
            p = 61 if i == 0 else end - 1
            expected_rows.append(
                [
                    end,
                    tokens[-1].item(),
                    y[0, 0].item(),
                    p,
                    [3, 1][p // 64] * 64 + p % 64,
                ]
            )
            tokens.append(sampler.propose(logits, step=i).clone())
        expected = states.draft_probs.clone()
        states.draft_probs.zero_()
        graph.replay()
        assert torch.equal(replayed, torch.stack(tokens, dim=1))
        assert seen.tolist() == expected_rows
        assert torch.equal(states.draft_probs, expected)
