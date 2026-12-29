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

"""Qwen4-Exp multi-token-prediction draft model."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    qwen4_exp_mtp_fuse_inputs,
    select_qwen4_exp_mtp_fuse_inputs_kernel,
)
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.triton import (
    MTP_FUSE_INPUTS_MAX_ROWS,
)
from tokenspeed_kernel.ops.sampling import logprob_topk_shard_supports
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import (
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    qwen4_exp_backend,
)
from tokenspeed.runtime.layers.attention.qsa.metadata import QSADraftRows
from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.dense.w8a8_fp8 import W8A8Fp8LMHead
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
from tokenspeed.runtime.layers.linear import LinearBase, ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    Mxfp4Config,
    quantize_bf16_to_mxfp4,
)
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.model_loader.weight_utils import bind_checkpoint_dir
from tokenspeed.runtime.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpModel,
    _warmup_qwen4_kernels,
    load_qwen4_exp_weights,
)
from tokenspeed.runtime.models.qwen4_exp_monokernel import (
    QSAMonokernelLayer,
    enable_decode_monokernels,
)
from tokenspeed.runtime.utils import add_prefix

# The draft's embedding input projection, BF16 in every Quark export.
_MTP_FC_EMBEDDING = "mtp.fc_embedding"


def _resolve_mtp_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    if quant_config is None:
        return None
    if should_exclude_quant_module("mtp.layers.0", quant_config.exclude_modules):
        return None
    if (
        not isinstance(quant_config, Mxfp4Config)
        or quant_config.quant_method != "quark"
    ):
        return quant_config
    # AMD Quark expands an ``mtp.*`` exclusion into the MTP layer's linear
    # module names only; its fused routed experts (and ``fc_embedding``) are
    # left out of the list but stay BF16 as well.
    if all(
        should_ignore_quant_layer(f"mtp.layers.0.{module}", quant_config.ignored_layers)
        for module in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.shared_expert.gate_up_proj",
            "mlp.shared_expert.down_proj",
        )
    ):
        return None
    # A quantized MTP layer (e.g. FP8 attention and MXFP4 experts) keeps the
    # draft's input projection BF16, but Quark leaves ``fc_embedding`` out of
    # the exclude list; exclude it here so it does not load as MXFP4.
    if should_ignore_quant_layer(_MTP_FC_EMBEDDING, quant_config.ignored_layers):
        return quant_config
    draft_config = copy.copy(quant_config)
    draft_config.ignored_layers = [*quant_config.ignored_layers, _MTP_FC_EMBEDDING]
    return draft_config


# The MTP layer's MoE block: the one module the draft's MXFP4 expert config
# quantizes (its routed experts).
_MTP_MOE_PREFIX = "mtp.layers.0.mlp"
# A routed expert projection of the MTP layer in the checkpoint.
_MTP_EXPERT_WEIGHT = re.compile(
    r"mtp\.layers\.0\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight"
)


def _mtp_mxfp4_experts_config(quant_config: QuantizationConfig | None) -> Mxfp4Config:
    """The quantization config of a draft whose BF16 routed experts quantize
    to MXFP4 at load (``--speculative-draft-moe-quantization mxfp4``).

    It is the target's Quark MXFP4 scheme (weights and, when the target has
    them, dynamic MXFP4 or FP8 activations), with every module but the MTP
    layer's MoE block ignored: the routed experts take the target's MXFP4 MoE
    kernels, and every other draft module stays BF16 as the checkpoint
    holds it.
    """
    if (
        not isinstance(quant_config, Mxfp4Config)
        or quant_config.quant_method != "quark"
        or _resolve_mtp_quant_config(quant_config) is not None
    ):
        raise ValueError(
            "--speculative-draft-moe-quantization mxfp4 needs an AMD Quark MXFP4 "
            "target whose checkpoint keeps the MTP layer BF16, got "
            f"{type(quant_config).__name__}"
        )
    return Mxfp4Config(
        ignored_layers=[f"re:(?!{re.escape(_MTP_MOE_PREFIX)}$)"],
        is_checkpoint_mxfp4_serialized=True,
        is_w4a8_fp8=quant_config.is_w4a8_fp8,
        use_dynamic_mxfp4_activations=quant_config.use_dynamic_mxfp4_activations,
        activation_scale_calculation_mode=quant_config.activation_scale_calculation_mode,
        quant_method=quant_config.quant_method,
        fp8_layer_patterns=[],
        fp8_table_patterns=[],
    )


def _draft_quant_config(
    quant_config: QuantizationConfig | None, moe_quantization: str
) -> QuantizationConfig | None:
    """The MTP draft's quantization config under
    ``--speculative-draft-moe-quantization`` (``moe_quantization``)."""
    if moe_quantization == "none":
        return _resolve_mtp_quant_config(quant_config)
    if moe_quantization == "mxfp4":
        return _mtp_mxfp4_experts_config(quant_config)
    raise ValueError(f"unknown draft MoE quantization {moe_quantization!r}")


def quantize_mtp_experts_to_mxfp4(
    weights: Iterable[tuple[str, torch.Tensor]], device: torch.device
) -> Iterator[tuple[str, torch.Tensor]]:
    """Serialize the MTP layer's BF16 routed experts as MXFP4 in the stream.

    Each expert projection's ``weight`` becomes the packed E2M1 codes and a
    ``weight_scale`` of E8M0 exponents, as the target's Quark experts are
    stored (:func:`quantize_bf16_to_mxfp4`), so the MoE loader takes them like
    the target's. Every other tensor passes through.

    Args:
        weights: The checkpoint's ``(name, tensor)`` stream.
        device: Where to quantize.
    """
    for name, weight in weights:
        if _MTP_EXPERT_WEIGHT.fullmatch(name) is None:
            yield name, weight
            continue
        if weight.dtype != torch.bfloat16:
            raise ValueError(
                f"{name}: MXFP4 draft experts quantize the BF16 checkpoint "
                f"weights, got {weight.dtype}"
            )
        packed, scales = quantize_bf16_to_mxfp4(weight.to(device))
        yield name, packed
        yield f"{name}_scale", scales


def _check_only_experts_quantized(model: nn.Module) -> None:
    """Fail unless the MXFP4 expert config left every dense linear BF16."""
    quantized = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LinearBase)
        and not isinstance(module.quant_method, UnquantizedLinearMethod)
    ]
    if quantized:
        raise RuntimeError(
            "the MXFP4 draft expert config quantized dense draft modules "
            f"{quantized}; only the routed experts take MXFP4"
        )


def _mtp_index_sharing_enabled(config) -> bool:
    text_config = getattr(config, "text_config", config)
    return bool(getattr(text_config, "index_share_for_mtp_iteration", False))


def _build_mtp_lm_head(config, mapping: Mapping, quant_config, prefix: str):
    if mapping.attn.has_dp and not mapping.lm_head.has_tp:
        return ReplicatedLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
    return ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("lm_head", prefix),
        tp_rank=mapping.lm_head.tp_rank,
        tp_size=mapping.lm_head.tp_size,
        tp_group=mapping.lm_head.tp_group,
    )


class Qwen4ExpDraftAttentionDecoderLayer(Qwen4ExpAttentionDecoderLayer):
    """Qwen4-Exp draft attention that removes dead catch-up rows on step zero."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("draft_qkv_weight", None, persistent=False)

    @torch.no_grad()
    def pack_draft_qkv(self) -> None:
        """Keep the original QKV as a view between index Q and index K."""
        if self.indexer is None or not self.attn_output_gate:
            return
        index = self.indexer.index_qk_proj
        if not all(
            isinstance(proj.quant_method, UnquantizedLinearMethod)
            and not proj.quant_method.batch_invariant
            and proj.bias is None
            and proj.weight.dtype == torch.bfloat16
            for proj in (self.qkv_proj, index)
        ):
            return
        iq_size = self.indexer.index_n_heads * self.indexer.index_head_dim
        weight = self.qkv_proj.weight
        iq, ik = index.weight.split([iq_size, self.indexer.index_head_dim])
        if self.draft_qkv_weight is not None:
            # Weight refresh writes QKV through its view. Update the two
            # copied slices without invalidating captured graph addresses.
            self.draft_qkv_weight[:iq_size].copy_(iq)
            self.draft_qkv_weight[-ik.shape[0] :].copy_(ik)
            return
        packed = torch.cat((iq, weight, ik))
        weight.set_(packed.narrow(0, iq_size, weight.shape[0]))
        self.draft_qkv_weight = packed

    def _project_draft_qkv(self, hidden_states, rows):
        """Project all keys, but only the queries needed by this step."""
        iq_size = self.indexer.index_n_heads * self.indexer.index_head_dim
        q_width = iq_size + 2 * self.q_size
        weight = self.draft_qkv_weight
        if rows is None:
            projected = mm(hidden_states, weight)
            queries, keys = projected[:, :q_width], projected[:, q_width:]
        else:
            queries = mm(hidden_states.index_select(0, rows), weight[:q_width])
            keys = mm(hidden_states, weight[q_width:])
        raw_q, q_gate = queries.split([iq_size, 2 * self.q_size], dim=-1)
        q, gate = q_gate.view(-1, self.num_heads, 2, self.head_dim).unbind(2)
        k, v, token_k = keys.split(
            [self.kv_size, self.kv_size, self.indexer.index_head_dim], dim=-1
        )
        return q, k, v, gate, raw_q, token_k.unsqueeze(1)

    def self_attention(self, positions, hidden_states, ctx):
        if (
            not ctx.forward_mode.is_decode()
            or hidden_states.dtype != torch.bfloat16
            or self.draft_qkv_weight is None
            or not hidden_states.shape[0]
            or ctx.query_shard is not None
        ):
            return super().self_attention(positions, hidden_states, ctx)
        backend = qwen4_exp_backend(ctx.attn_backend).indexer_backend
        if backend.tree_verify is not None or backend.tree_draft is not None:
            return super().self_attention(positions, hidden_states, ctx)
        rows = None
        if ctx.draft_narrowing is not None:
            rows = ctx.gather_ids.to(torch.int64).contiguous()
        q, k, v, gate, raw_q, token_k = self._project_draft_qkv(hidden_states, rows)
        selected = self.indexer.forward_projected(
            raw_q, token_k, positions, ctx, projected_query_rows=rows
        )
        if rows is not None:
            # The indexer has published the accepted prefix. RoPE still uses
            # positions in the original window for both the live Q and all K.
            q = self.attn.prologue(
                q, k, v, positions, ctx, sparse=True, query_row_ids=rows
            ).q
            k = v = positions = None
        # Packed queries and gates already contain only the live rows.
        output = super()._attn(positions, q, k, v, gate, ctx, topk_indices=selected)
        return self._project_output(output, None)

    def _attn(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: ForwardContext,
        *,
        topk_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None:
            return super()._attn(
                positions, q, k, v, gate, ctx, topk_indices=topk_indices
            )
        rows = ctx.gather_ids
        if topk_indices is None:
            output = self.attn.attend_live_rows(q, k, v, positions, ctx)
        else:
            # Sparse QSA attends the live rows in the round's own mode.
            ctx.draft_narrowing.publish_accepted_prefix()
            q = self.attn.prologue(q, k, v, positions, ctx, sparse=True).q
            share = ctx.attn_backend.sparse_topk
            live = share.qsa_draft_rows
            if live is None or live.selection is not share.qsa_selection:
                topk_indices = topk_indices.index_select(0, rows)
            output = self.attn(
                q.index_select(0, rows),
                k=None,
                v=None,
                positions=None,
                ctx=ctx,
                topk_indices=topk_indices,
            )
        if gate is not None:
            sigmoid_mul(output, gate.index_select(0, rows))
        return output

    def write_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
        ctx: ForwardContext,
    ) -> None:
        """The layer up to its prologue: write each row's K/V and index key."""
        slots, *index = locations
        mixed, _ = self._prepare_attention(hidden_states, None, input_ids, ctx)
        q, k, v, _ = self._project_qkv(mixed)
        self.attn.write_kv_at(q, k, v, positions, slots, ctx)
        if self.indexer is not None:
            self.indexer.write_split_keys(
                mixed, positions, tuple(index), ctx.token_to_kv_pool
            )

    def forward(self, *args, **kwargs):
        ctx = kwargs["ctx"]
        hidden_states = kwargs["hidden_states"]
        input_ids = kwargs["input_ids"]
        mixed, residuals = self._prepare_attention(
            hidden_states, kwargs["residual"], input_ids, ctx
        )
        attention_output = (
            mixed
            if ctx.forward_mode.is_idle()
            else self.self_attention(kwargs["positions"], mixed, ctx)
        )
        if ctx.draft_narrowing is not None and not ctx.forward_mode.is_idle():
            residuals = tuple(
                value.index_select(0, ctx.gather_ids) for value in residuals
            )
        mixed, residuals = self._finish_attention(attention_output, residuals, ctx)
        return self._run_mlp(mixed, residuals, ctx)


class Qwen4ExpMonokernelDraftAttentionDecoderLayer(
    QSAMonokernelLayer, Qwen4ExpDraftAttentionDecoderLayer
):
    """The MTP draft's QSA layer whose decode steps run as one monokernel
    launch."""


class Qwen4ExpDraftModel(Qwen4ExpModel):
    # The draft layer returns all live rows, including after step-zero narrowing.
    SUPPORTS_SHARDED_HC = False
    ATTENTION_LAYER_CLS = Qwen4ExpDraftAttentionDecoderLayer
    MONOKERNEL_ATTENTION_LAYER_CLS = Qwen4ExpMonokernelDraftAttentionDecoderLayer

    def _decode_monokernel(self) -> bool:
        # Draft steps that reuse the first step's top-k keep the regular
        # layer: the monokernel selects its own top-k.
        return super()._decode_monokernel() and not _mtp_index_sharing_enabled(
            self.config
        )

    def __init__(self, config, mapping, quant_config=None, prefix: str = ""):
        if config.num_hidden_layers != 1:
            raise ValueError("Qwen4-Exp MTP requires exactly one decoder layer")
        super().__init__(
            config, mapping, quant_config, prefix, enable_fp8_attn_proj=False
        )


class Qwen4ExpForCausalLMNextN(nn.Module):
    """One-layer Qwen4-Exp MTP head used by TokenSpeed's MTP drafter."""

    bind_checkpoint_dir = bind_checkpoint_dir
    compute_dsa_topk_first_step = True
    # Later steps use draft-owned inputs, QSA indices and cache metadata.
    supports_draft_overlap = True

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._checkpoint_dir: str | None = None
        config = copy.deepcopy(getattr(config, "text_config", config))
        # --speculative-draft-moe-quantization, declared on every draft config.
        self.moe_quantization: str = config.draft_moe_quantization
        quant_config = _draft_quant_config(quant_config, self.moe_quantization)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.ple_layer_ids = []
        self.config = config
        self.index_share_for_mtp_iteration = _mtp_index_sharing_enabled(config)
        if mapping.attn.has_qcp and self.index_share_for_mtp_iteration:
            raise ValueError(
                "Qwen4-Exp QCP MTP requires index_share_for_mtp_iteration=False; "
                "shared top-k rows are local to their query owner"
            )
        self.mapping = mapping
        self.quant_config = quant_config
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("mtp.fc_embedding", prefix),
        )
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("mtp.fc_hidden", prefix),
        )
        self.model = Qwen4ExpDraftModel(
            config,
            mapping,
            quant_config,
            prefix=add_prefix("mtp", prefix),
        )
        for indexer in self.model.qsa_indexers:
            indexer.share_topk_for_mtp_iteration = self.index_share_for_mtp_iteration
        if self.moe_quantization != "none":
            _check_only_experts_quantized(self)
        self.lm_head = _build_mtp_lm_head(config, mapping, quant_config, prefix)
        self.tp8_draft = None
        # Set by post_quant_warmup when the draft layer runs the decode
        # monokernel: the kernel that runs _fuse_inputs in one launch for a
        # decode step's rows.
        self.fuse_inputs_kernel: Any | None = None
        self.logits_processor = LogitsProcessor(
            config,
            skip_all_gather=mapping.attn.has_dp,
            tp_rank=mapping.lm_head.tp_rank,
            tp_size=mapping.lm_head.tp_size,
            tp_group=mapping.lm_head.tp_group,
            do_argmax=True,
            attn_tp_size=mapping.attn.tp_size,
            dp_lm_head_tp=mapping.attn.has_dp and mapping.lm_head.has_tp,
        )

    def enable_sharded_tree_scoring(self) -> None:
        """Score raw LM head shards only when no logit transform is needed."""
        processor = self.logits_processor
        sharded = (
            processor.logit_scale is None
            and not processor.final_logit_softcapping
            and processor.keep_sampled_logits_vocab_sharded(
                self.lm_head, supports=logprob_topk_shard_supports
            )
        )
        if not sharded and self.config.decode_monokernel and current_platform().is_ppu:
            raise ValueError(
                "Qwen4 TP8 tree proposals require untransformed BF16 vocabulary shards"
            )

    def get_hot_token_id(self):
        return None

    def post_quant_warmup(self) -> None:
        _warmup_qwen4_kernels(self.model)
        if self.config.decode_monokernel and current_platform().is_ppu:
            from tokenspeed.runtime.models.qwen4_tp8 import TP8Draft

            self.tp8_draft = TP8Draft(self.model.layers[0], self._checkpoint_dir)
            return
        # The draft layer is a monokernel layer unless the draft steps reuse
        # the first step's top-k (Qwen4ExpDraftModel._decode_monokernel).
        enable_decode_monokernels(self.model)
        if current_platform().is_ppu and self.model.monokernel_state is None:
            self.model.layers[0].pack_draft_qkv()
        if self.model.monokernel_state is not None and self._can_fuse_inputs():
            self.fuse_inputs_kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(
                MTP_FUSE_INPUTS_MAX_ROWS
            )

    @property
    def fused_draft_chain(self):
        return self.tp8_draft.chain if self.tp8_draft is not None else None

    def _can_fuse_inputs(self) -> bool:
        """Whether the fused input kernel reads this model's weights as they are:
        4 streams, an unsharded embedding and BF16 linears without
        quantization."""
        linears = (self.fc_embedding, self.fc_hidden)
        return (
            self.hc_count == 4
            and self.model.embed_tokens.tp_size == 1
            and all(
                linear.weight.dtype == torch.bfloat16
                and linear.weight.shape == (self.hidden_size, self.hidden_size)
                for linear in linears
            )
        )

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head_module(
        self, embed: torch.Tensor, lm_head: nn.Module
    ) -> None:
        """Share the target head's weights, quantization method and scales together."""
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed
        self.lm_head = lm_head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def quantize_lm_head(self, quantization: str) -> None:
        """Quantize the draft's local vocabulary shard after sharing the target head."""
        if quantization == "fp8_weight_only":
            self.lm_head = Fp8WeightOnlyLMHead(self.lm_head)
        elif quantization == "w8a8_fp8":
            self.lm_head = W8A8Fp8LMHead(self.lm_head)
        else:
            raise ValueError(f"unknown draft LM head quantization {quantization!r}")

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @staticmethod
    def prepare_dsa_topk_for_mtp_decode(
        dsa_topk: tuple[Any | None, Any | None],
        gather_ids: torch.Tensor,
        *,
        num_prefill_rows: int = 0,
    ) -> tuple[Any | None, Any | None]:
        """Select one target-aligned QSA physical-slot row per draft request."""

        del num_prefill_rows
        prefill_topk, decode_topk = dsa_topk
        if isinstance(decode_topk, QSADraftRows):
            return prefill_topk, decode_topk.selection.selected_slots
        if decode_topk is None or decode_topk.shape[0] == 0:
            return dsa_topk
        return prefill_topk, decode_topk.index_select(0, gather_ids)

    def begin_split_round(
        self, ctx: ForwardContext, rows: int
    ) -> tuple[torch.Tensor, ...]:
        """Start a split round: each row's K/V slot and index-key locations."""
        layer = self.model.layers[0]
        slots = ctx.attn_backend.padded_write_locations(
            layer.attn, ctx.forward_mode, rows
        )
        if layer.indexer is None:
            return (slots,)
        return (slots, *layer.indexer.split_round_locations(ctx, rows))

    @torch.no_grad()
    def write_draft_kv(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
    ) -> None:
        """Step 0 over every row up to its prologue: write its K/V and index key."""
        fused = self._fuse_inputs(
            self.model.embed_tokens(input_ids), captured_hidden_states
        )
        self.model.layers[0].write_kv(positions, fused, input_ids, locations, ctx)

    def _fuse_inputs(
        self, input_embeds: torch.Tensor, captured_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.pre_fc_norm_embedding(input_embeds)
        embedded, _ = self.fc_embedding(embedded)
        hidden = self.pre_fc_norm_hidden(captured_hidden_states).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        hidden, _ = self.fc_hidden(hidden)
        return (hidden + embedded.unsqueeze(-2)).flatten(-2)

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        captured_hidden_states: torch.Tensor | None = None,
        **kwargs,
    ):
        del kwargs
        if captured_hidden_states is None and not ctx.forward_mode.is_idle():
            raise ValueError("Qwen4-Exp MTP requires captured HC hidden states")
        if ctx.forward_mode.is_idle():
            fused = self.model.embed_tokens.weight.new_empty(
                (0, self.hc_count * self.hidden_size)
            )
        else:
            if input_embeds is not None:
                raise ValueError("Qwen4-Exp MTP does not accept input_embeds")
            if (
                self.tp8_draft is not None
                and ctx.forward_mode.is_decode()
                and ctx.bs == 1
            ):
                return self.tp8_draft.forward(
                    ctx,
                    input_ids,
                    positions,
                    captured_hidden_states,
                    self.logits_processor,
                    self.lm_head,
                )
            rows = input_ids.shape[0]
            if (
                self.fuse_inputs_kernel is not None
                and ctx.forward_mode.is_decode()
                and rows <= MTP_FUSE_INPUTS_MAX_ROWS
            ):
                # A decode step's rows: the norms, linears and stream add in
                # one launch (the same math as _fuse_inputs).
                fused = captured_hidden_states.new_empty(
                    rows, self.hc_count * self.hidden_size
                )
                qwen4_exp_mtp_fuse_inputs(
                    self.fuse_inputs_kernel,
                    input_ids,
                    self.model.embed_tokens.weight,
                    captured_hidden_states.contiguous(),
                    self.pre_fc_norm_embedding.weight,
                    self.pre_fc_norm_hidden.weight,
                    self.fc_embedding.weight,
                    self.fc_hidden.weight,
                    self.pre_fc_norm_embedding.variance_epsilon,
                    fused,
                )
            else:
                fused = self._fuse_inputs(
                    self.model.embed_tokens(input_ids, query_shard=ctx.query_shard),
                    captured_hidden_states,
                )
        collective_rows, global_rows = (
            (ctx.input_num_tokens, ctx.global_num_tokens)
            if ctx.query_shard is not None or ctx.output_layout.decode_width > 1
            else (ctx.bs, ctx.global_bs)
        )
        with report_collective_sizing(ctx, collective_rows, global_rows):
            try:
                hidden_states, aux_hidden_states = self.model(
                    input_ids,
                    positions,
                    ctx,
                    input_embeds=fused,
                )
            finally:
                if ctx.draft_narrowing is not None:
                    # Later draft steps carry physical slots through decode.
                    ctx.attn_backend.sparse_topk.clear_qsa()
            # The first draft step narrows verify rows to one per request.
            # Keep that row table active through the cross-DP head exchange.
            return self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                LogitsMetadata.from_forward_context(ctx),
                aux_hidden_states,
            )

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        return "mtp" in name or "shared_head" in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        def remap(name):
            if not self.checkpoint_weight_name_filter(name):
                return None
            if name.startswith(
                (
                    "mtp.fc_embedding.",
                    "mtp.fc_hidden.",
                    "mtp.pre_fc_norm_embedding.",
                    "mtp.pre_fc_norm_hidden.",
                )
            ):
                return name.replace("mtp.", "", 1)
            if "shared_head" in name:
                return "lm_head.weight"
            return name.replace("mtp.", "model.", 1)

        if self.moe_quantization == "mxfp4":
            weights = quantize_mtp_experts_to_mxfp4(
                weights, self.model.layers[0].mlp.experts.w13_weight.device
            )
        loaded = load_qwen4_exp_weights(
            self,
            self.config,
            self.mapping,
            weights,
            quant_config=self.quant_config,
            include_visual=False,
            remap_name=remap,
        )
        if "model.layers.0.indexer.index_qk_proj.weight" in loaded:
            layer = self.model.layers[0]
            if layer.draft_qkv_weight is not None:
                layer.pack_draft_qkv()
        return loaded


EntryClass = [Qwen4ExpForCausalLMNextN]
