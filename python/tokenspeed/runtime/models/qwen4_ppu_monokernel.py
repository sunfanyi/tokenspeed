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

"""Qwen4 entry classes for TP8 decode monokernels on PPU.

The target and draft pack their plans after loading ordinary model weights.
Prefill and batched decode reuse the regular layers and their cache layouts.
"""

from __future__ import annotations

from functools import partial

import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.models.qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    _warmup_qwen4_kernels,
)
from tokenspeed.runtime.models.qwen4_exp_nextn import (
    Qwen4ExpDraftModel,
    Qwen4ExpForCausalLMNextN,
)
from tokenspeed.runtime.models.qwen4_tp8 import TP8Draft, TP8Target


class _TargetModel(Qwen4ExpModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tp8_target: TP8Target | None = None

    def _decode_monokernel(self) -> bool:
        # The TP8 plan runs the whole backbone and needs ordinary layer objects.
        return False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors=None,
        input_deepstack_embeds: torch.Tensor | None = None,
    ):
        if (
            self.tp8_target is not None
            and self.tp8_target.can_verify(input_ids, ctx)
            and input_deepstack_embeds is None
            and input_embeds is None
        ):
            return self.tp8_target.forward(self, input_ids, positions, ctx)
        return super().forward(
            input_ids,
            positions,
            ctx,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            input_deepstack_embeds=input_deepstack_embeds,
        )


class _TargetMixin:
    model_cls = _TargetModel

    def __init__(self, config, mapping, quant_config=None, *args, **kwargs):
        text_config = getattr(config, "text_config", config)
        if (
            not text_config.quantize_dense_fp8
            and isinstance(quant_config, Mxfp4Config)
            and quant_config.quant_method == "mxfp4"
            and not quant_config.fp8_layer_patterns
        ):
            raise ValueError(
                "TP8 decode requires FP8 dense projections. For BF16 dense weights, "
                "use --hf-overrides '{\"quantize_dense_fp8\":true}'"
            )
        super().__init__(config, mapping, quant_config, *args, **kwargs)

    def post_quant_warmup(self) -> None:
        super().post_quant_warmup()
        self.model.tp8_target = TP8Target(
            self.model, self._checkpoint_dir, online_fp8=self.online_fp8
        )

    def bind_sampling_backend(self, sampling_backend) -> None:
        sampling_backend.verify_broadcast = self.model.tp8_target.broadcast_verify


class Qwen4ExpMonokernelForCausalLM(_TargetMixin, Qwen4ExpForCausalLM):
    pass


class Qwen4ExpMonokernelForConditionalGeneration(
    _TargetMixin, Qwen4ExpForConditionalGeneration
):
    pass


class Qwen4MoeMonokernelForCausalLM(_TargetMixin, Qwen4MoeForCausalLM):
    pass


class Qwen4MoeMonokernelForConditionalGeneration(
    _TargetMixin, Qwen4MoeForConditionalGeneration
):
    pass


class _DraftModel(Qwen4ExpDraftModel):
    def _decode_monokernel(self) -> bool:
        return False


class Qwen4MonokernelForCausalLMNextN(Qwen4ExpForCausalLMNextN):
    """Fuse the MTP input, draft layer and proposal head for one request."""

    model_cls = _DraftModel

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tp8_draft: TP8Draft | None = None

    def post_quant_warmup(self) -> None:
        _warmup_qwen4_kernels(self.model)
        self.tp8_draft = TP8Draft(self.model.layers[0], self._checkpoint_dir)

    def enable_sharded_tree_scoring(self) -> None:
        from tokenspeed_kernel.ops.sampling.ppu import logprob_topk_shard_supports

        processor = self.logits_processor
        if (
            processor.logit_scale is not None
            or processor.final_logit_softcapping
            or not processor.keep_sampled_logits_vocab_sharded(
                self.lm_head, supports=logprob_topk_shard_supports
            )
        ):
            raise ValueError(
                "Qwen4 TP8 tree proposals require untransformed BF16 vocabulary shards"
            )

    @property
    def fused_draft_chain(self):
        if self.tp8_draft is None:
            return None
        # The target shares its LM head after post_quant_warmup.
        return partial(
            self.tp8_draft.chain, processor=self.logits_processor, lm_head=self.lm_head
        )

    @property
    def supports_tp8_tree_plan(self) -> bool:
        return self.tp8_draft is not None and not self.tp8_draft.flash_next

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
        if (
            self.tp8_draft is not None
            and ctx.forward_mode.is_decode()
            and ctx.bs == 1
            and input_embeds is None
            and captured_hidden_states is not None
        ):
            return self.tp8_draft.forward(
                ctx,
                input_ids,
                positions,
                captured_hidden_states,
                self.logits_processor,
                self.lm_head,
            )
        return super().forward(
            ctx, input_ids, positions, input_embeds, captured_hidden_states, **kwargs
        )


PPU_MONOKERNEL_MODELS = {
    Qwen4ExpForCausalLM: Qwen4ExpMonokernelForCausalLM,
    Qwen4ExpForConditionalGeneration: Qwen4ExpMonokernelForConditionalGeneration,
    Qwen4MoeForCausalLM: Qwen4MoeMonokernelForCausalLM,
    Qwen4MoeForConditionalGeneration: Qwen4MoeMonokernelForConditionalGeneration,
    Qwen4ExpForCausalLMNextN: Qwen4MonokernelForCausalLMNextN,
}
