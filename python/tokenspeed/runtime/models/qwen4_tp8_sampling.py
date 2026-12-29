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


"""Greedy verification for the Qwen4 single-request TP8 decoder."""

import torch

from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

_SHARD_COLUMNS = 248320 // 8
_VERIFY_ROWS = 4


class _GreedyShard(LogitsProcessorOutput):
    """Four local rows awaiting the fused TP8 argmax and chain decision."""


class TP8GreedyBackend(GreedySamplingBackend):
    """Defer only argmax. Preserve the processor's original head projection."""

    def __init__(self, config, run):
        super().__init__(config)
        self.run = run

    def defer_head(self, processor, lm_head, hidden, aux, ctx):
        from tokenspeed.runtime.layers.logits_processor import VocabParallelArgmax

        if (
            ctx.forward_mode != ForwardMode.DECODE
            or ctx.bs != 1
            or ctx.output_layout.decode_width != _VERIFY_ROWS
            or ctx.decode_query_indptr is not None
            or ctx.query_shard is not None
            or ctx.sampled_top_k
            or ctx.target_capture_sink is not None
            or ctx.capture_hidden_mode != CaptureHiddenMode.FULL
            # Tree-capable plans expose a view of the four live rows.
            or not hidden.is_set_to(self.run.scratch.mixed[:_VERIFY_ROWS])
            or aux is None
            or len(aux) != 1
            or not processor.do_argmax
            or processor.dp_lm_head_tp
            or processor.dp_sampling_enabled
            or processor.logit_scale is not None
            or processor.final_logit_softcapping
        ):
            return None
        state = processor._prepared_dist_argmax_state(torch.bfloat16)
        if (
            not isinstance(state, VocabParallelArgmax)
            or tuple(state.tp_group) != tuple(range(8))
            or state.vocab_offset != self.run.rank * _SHARD_COLUMNS
            or lm_head.weight.dtype != torch.bfloat16
            or lm_head.weight.shape != (_SHARD_COLUMNS, 2048)
        ):
            return None
        logits = processor._project_logits(hidden, lm_head, None)
        if (
            logits.shape != (_VERIFY_ROWS, _SHARD_COLUMNS)
            or logits.dtype != torch.bfloat16
            or not logits.is_contiguous()
        ):
            return None
        return _GreedyShard(next_token_logits=logits, hidden_states=aux[0])

    def verify(
        self, logits_output, sampling_info, candidates, *, tree, query_start_loc=None
    ):
        if not isinstance(logits_output, _GreedyShard):
            return super().verify(
                logits_output,
                sampling_info,
                candidates,
                tree=tree,
                query_start_loc=query_start_loc,
            )
        if (
            tree is not None
            or query_start_loc is not None
            or sampling_info.vocab_mask is not None
            or candidates.shape != (1, 4)
        ):
            raise ValueError("TP8 greedy head requires one unmasked four-token chain")
        predict = self._predict_buf[:4]
        length = self._accept_length_buf[:1]
        # Unused rows remain untouched. The parent's verifier broadcasts
        # the entire buffer when a different batch shape writes those rows.
        self.run.verify_greedy(
            logits_output.next_token_logits,
            candidates,
            predict,
            length,
            self._accept_index_buf[:4],
        )
        return predict, length
