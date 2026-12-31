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

"""MTP chains and optional Sonic tree proposals for Qwen4 monokernels on PPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from tokenspeed.runtime.execution.drafter.eagle import Eagle, EagleDraftInput
from tokenspeed.runtime.utils.env import envs

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.tree_spec import TreeSpec
    from tokenspeed.runtime.sampling.backends.base import (
        SamplingBackend,
        SpeculativeSamplingPools,
    )


class Qwen4MonokernelDrafter(Eagle):
    """Use the ordinary MTP loop for prefill and batched decode."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tp8_tree = False
        self._proposal_pool = 0
        self._proposal_beams: tuple[int, ...] = ()
        self._proposal_pools: SpeculativeSamplingPools | None = None

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        super().bind_sampling_backend(sampling_backend)
        pool = envs.TOKENSPEED_TREE_PROPOSAL_POOL.get()
        if not pool or not sampling_backend.config.draft_tree:
            return
        from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

        if not isinstance(sampling_backend, SonicSamplingBackend):
            return
        if self.hot_token_ids is not None or self.draft_sampler is not None:
            raise ValueError("Tree proposals require full-vocabulary draft logits")
        self._proposal_pool = pool
        self._proposal_pools = sampling_backend.speculative_sampling_pools()

    @override
    def bind_tree(self, tree_spec: TreeSpec) -> None:
        config = tree_spec.config
        if self._proposal_pool:
            if not config.topk <= self._proposal_pool <= 16:
                raise ValueError("Tree proposal pool must lie between topk and 16")
            count, extra = divmod(config.num_nodes - 1, config.num_steps)
            if count == 0 or count + int(extra > 0) > config.topk:
                raise ValueError("Need one to topk lanes at every depth")
            # Early guesses are usually more accurate. Spend the remainder on later levels.
            self._proposal_beams = tuple(
                count + int(i >= config.num_steps - extra)
                for i in range(config.num_steps)
            )
        super().bind_tree(tree_spec)
        model = self.draft_model_runner.model
        model.enable_sharded_tree_scoring()
        self._tp8_tree = model.supports_tp8_tree_plan

    @override
    def _seed_tree_lanes(self, bs, logits_output, frontier, plan=None):
        if plan is None:
            return super()._seed_tree_lanes(bs, logits_output, frontier)
        from tokenspeed_kernel.ops.sampling.triton.draft_tree import (
            tp8_seed_tree,
        )

        scores, draft_ids = self._tree_candidates(logits_output, bs, frontier, 0)
        tree, lanes = self.draft_tree, self.tree_lanes
        tp8_seed_tree(
            scores,
            draft_ids,
            frontier,
            tree.entry_scores,
            tree.entry_tokens,
            tree.entry_parent,
            tree.entry_depth,
            tree.lane_scores,
            tree.lane_entry,
            lanes.lane_mask,
            lanes.frontier,
            lanes.window_seq_lens,
        )
        hidden = logits_output.hidden_states.repeat_interleave(4, dim=0)
        return draft_ids, hidden

    @override
    def _draft_window(self, bs: int, next_tokens: torch.Tensor) -> torch.Tensor:
        """The next verify window: the chain's tokens, or the best tree's
        (whose parents become the next round's tree)."""
        if self.tree_spec is None:
            return next_tokens
        if self._proposal_pool:
            from tokenspeed_kernel.ops.sampling.sonic import prioritize_tree_lanes

            prioritize_tree_lanes(
                self.draft_tree.entry_scores[:bs],
                self.input_buffers.req_pool_indices_buf[:bs],
                self._proposal_pools.top_k,
                self.draft_tree.num_nodes - 1,
                self.draft_tree.topk,
                self.spec_num_steps,
            )
        if bs == 1 and self._tp8_tree and self.hot_token_ids is None:
            tokens, _ = self.draft_tree.finalize(
                bs, next_tokens[:, 0], parent_out=self.tree_spec.draft_parent_buf[:bs]
            )
            return tokens
        return super()._draft_window(bs, next_tokens)

    @override
    def _tree_candidates(self, logits_output, bs, frontier, step):
        shard = logits_output.vocab_shard
        width = self._proposal_pool or self.draft_tree.topk
        if shard is None:
            from tokenspeed_kernel.ops.sampling import logprob_topk

            logits = logits_output.next_token_logits
            if logits.shape[-1] != self.tree_vocab_size:
                raise RuntimeError(
                    f"tree drafting ranks all {self.tree_vocab_size} draft tokens, "
                    f"got logits of width {logits.shape[-1]}"
                )
            scores, ids = logprob_topk(logits, width)
        else:
            scores, ids = shard.tree_logprob_topk(width)
        if not self._proposal_pool:
            return scores, ids
        from tokenspeed_kernel.ops.sampling import sonic

        if self._proposal_pools is None:
            raise RuntimeError("Missing Sonic sampling pools")
        proposal = sonic.tree_proposal
        if (
            bs == 1
            and shard is not None
            and shard.tree_top4 is not None
            and shard.logits.is_contiguous()
            and self._tp8_tree
            and self._proposal_pool == 4
        ):
            proposal = sonic.tp8_tree_proposal
        return proposal(
            scores,
            ids,
            self.input_buffers.req_pool_indices_buf[:bs],
            frontier,
            self._proposal_pools,
            step,
            self.draft_tree.topk,
            self._proposal_beams[step - 1] if step else 1,
        )

    def _try_fused_draft_chain(self, inp: EagleDraftInput) -> torch.Tensor | None:
        """Run the model's single-request decode chain over this round's views."""
        chain = self.draft_model_runner.model.fused_draft_chain
        if (
            chain is None
            or inp.num_extends
            or inp.input_num_tokens != self.spec_num_tokens
            or inp.query_shard is not None
            or self.tree_lanes is not None
            or self.hot_token_ids is not None
            or self.dp_size != 1
            or self.input_buffers.all_extends_mid_chunk
        ):
            return None

        # Greedy overlap snapshots the window once. Sampled steps keep the
        # slots live until the sampler has written each proposal and its q.
        sampler = self.draft_sampler
        if sampler is None and (
            self.decode_overlap is None or self.runtime_states.draft_probs is not None
        ):
            return None

        self._attach_dsa_topk((None, None))
        return chain(
            inp,
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            positions=self.input_buffers.positions_buf[: self.spec_num_tokens],
            pool_index=self.input_buffers.req_pool_indices_buf[:1],
            valid_lengths=self.runtime_states.valid_cache_lengths,
            on_window=self.decode_overlap.record_prefix if sampler is None else None,
            sample_draft_step=self.sample_draft_step if sampler is not None else None,
            shard_inputs=sampler.batch_shard_inputs() if sampler is not None else None,
            record_draft_samples=self.runtime_states.record_draft_samples,
        )

    @override
    def draft(
        self,
        draft_input: EagleDraftInput,
    ) -> torch.Tensor:
        bs = draft_input.accept_lengths.shape[0]
        plan = None
        if (
            bs == 1
            and self.tree_lanes is not None
            and self._tp8_tree
            and draft_input.num_extends == 0
            and draft_input.forward_mode.is_decode()
            and draft_input.input_num_tokens == 16
            and draft_input.query_shard is None
            and draft_input.base_model_output.numel() == 16
            and draft_input.base_model_output.is_contiguous()
        ):
            from tokenspeed_kernel.ops.sampling.triton.draft_tree import tp8_tree_plan

            plan = tp8_tree_plan(
                self.runtime_states.valid_cache_lengths,
                self.input_buffers.req_pool_indices_buf[:1],
                draft_input.accept_lengths,
                draft_input.base_model_output,
            )
        elif bs == 1 and draft_input.forward_mode.is_decode():
            window = self._try_fused_draft_chain(draft_input)
            if window is not None:
                return window
        return self._draft(draft_input, plan)
