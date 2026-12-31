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

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.eagle import (
    AcceptedPrefixPublisher,
    Eagle,
    EagleDraftInput,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.sampled_vocab_shard import (
    SampledVocabShard,
    gather_topk_pairs,
)
from tokenspeed.runtime.models.qwen4_tp8 import TP8TreeOutput
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.tree_spec import TreeSpec
    from tokenspeed.runtime.sampling.backends.base import (
        SamplingBackend,
        SpeculativeSamplingPools,
    )


def _tree_logprob_topk(
    shard: SampledVocabShard, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange each shard's best tokens and normalization statistics."""
    from tokenspeed_kernel.ops.sampling.ppu import (
        logprob_topk_partials,
        merge_logprob_topk,
    )

    staged = logprob_topk_partials(
        shard.logits, k, columns=shard.columns, vocab_start=shard.vocab_start
    )
    rows, width = staged.shape
    landing = staged.new_empty((shard.tp_size * rows, width))
    gathered = gather_topk_pairs(staged, landing, shard.tp_size, shard.tp_group)
    return merge_logprob_topk(gathered, k)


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

    def _seed_tp8_tree(self, logits_output, frontier):
        from tokenspeed_kernel.ops.sampling.ppu import tp8_seed_tree

        scores, draft_ids = self._tree_candidates(logits_output, 1, frontier, 0)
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
            from tokenspeed_kernel.ops.sampling.ppu import prioritize_tree_lanes

            prioritize_tree_lanes(
                self.draft_tree.entry_scores[:bs],
                self.input_buffers.req_pool_indices_buf[:bs],
                self._proposal_pools.top_k,
                self.draft_tree.num_nodes - 1,
                self.draft_tree.topk,
                self.spec_num_steps,
            )
        if bs == 1 and self._tp8_tree and self.hot_token_ids is None:
            from tokenspeed_kernel.ops.sampling.ppu import tp8_finalize_tree

            tree = self.draft_tree
            return tp8_finalize_tree(
                tree.entry_scores[:1],
                tree.entry_parent[:1],
                tree.entry_depth[:1],
                tree.entry_tokens[:1],
                next_tokens[:, 0],
                self.tree_spec.draft_parent_buf[:1],
            )
        return super()._draft_window(bs, next_tokens)

    @override
    def _tree_candidates(self, logits_output, bs, frontier, step):
        shard = logits_output.vocab_shard
        width = self._proposal_pool or self.draft_tree.topk
        top4 = (
            logits_output.tree_top4
            if isinstance(logits_output, TP8TreeOutput)
            and shard is not None
            and width == 4
            and shard.logits.shape[0] in (1, 4)
            and shard.logits.is_contiguous()
            else None
        )
        if shard is None:
            from tokenspeed_kernel.ops.sampling.triton import logprob_topk

            logits = logits_output.next_token_logits
            if logits.shape[-1] != self.tree_vocab_size:
                raise RuntimeError(
                    f"tree drafting ranks all {self.tree_vocab_size} draft tokens, "
                    f"got logits of width {logits.shape[-1]}"
                )
            scores, ids = logprob_topk(logits, width)
        elif top4 is not None:
            scores, ids = top4(shard.logits)
        else:
            scores, ids = _tree_logprob_topk(shard, width)
        if not self._proposal_pool:
            return scores, ids
        from tokenspeed_kernel.ops.sampling import ppu

        if self._proposal_pools is None:
            raise RuntimeError("Missing Sonic sampling pools")
        proposal = ppu.tree_proposal
        if bs == 1 and self._tp8_tree and top4 is not None:
            proposal = ppu.tp8_tree_proposal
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

    def _draft_tp8_tree(self, inp: EagleDraftInput) -> torch.Tensor:
        """Use precomputed lane positions and write slots for the single 5/4/16 tree."""
        from tokenspeed_kernel.ops.sampling.ppu import tp8_tree_plan

        plan = tp8_tree_plan(
            self.runtime_states.valid_cache_lengths,
            self.input_buffers.req_pool_indices_buf[:1],
            inp.accept_lengths,
            inp.base_model_output,
        )
        output, topk = self._run_first_step(
            1,
            inp,
            AcceptedPrefixPublisher(self.attn_backend, plan.frontier),
            inputs=(inp.base_model_output, plan.gather_ids),
        )
        ids, hidden = self._seed_tp8_tree(output, plan.frontier)
        lanes = self.lanes_per_request
        rank_rows = None
        if inp.global_num_tokens is not None:
            batch = (
                inp.global_bs if inp.global_bs is not None else [1] * self.world_size
            )
            rank_rows = [n * lanes for n in batch]

        with self.attn_backend.override_num_extends(0):
            for i in range(1, self.spec_num_steps):
                ctx = ForwardContext(
                    bs=1,
                    num_extends=0,
                    output_layout=ForwardOutputLayout(0, 0, 1, lanes),
                    attn_backend=self.attn_backend,
                    token_to_kv_pool=self.token_to_kv_pool,
                    input_num_tokens=lanes,
                    forward_mode=ForwardMode.DECODE,
                    capture_hidden_mode=CaptureHiddenMode.LAST,
                    global_num_tokens=rank_rows,
                    global_bs=inp.global_bs,
                    all_decode_or_idle=inp.all_decode_or_idle,
                )
                self._attach_dsa_topk(topk)
                with nvtx_range(
                    "draft_forward", color="red"
                ), self.tree_lanes.lane_forward():
                    self.attn_backend.publish_draft_step_locations(
                        cache_start=plan.starts[i - 1 : i], num_tokens=lanes
                    )
                    output = self.draft_model_runner.forward(
                        ctx=ctx,
                        input_ids=ids.reshape(-1),
                        positions=plan.positions[i - 1],
                        captured_hidden_states=hidden,
                        spec_step_idx=i,
                    )
                    topk = self._extract_dsa_topk(topk)
                with nvtx_range("draft_sample", color="yellow"):
                    ids, hidden = self._expand_tree_lanes(1, i, output)
        return self._draft_window(1, plan.window)

    @override
    def draft(self, draft_input: EagleDraftInput) -> torch.Tensor:
        if (
            draft_input.accept_lengths.shape[0] == 1
            and draft_input.forward_mode.is_decode()
        ):
            if self.tree_lanes is None:
                window = self._try_fused_draft_chain(draft_input)
                if window is not None:
                    return window
            elif (
                self._tp8_tree
                and draft_input.num_extends == 0
                and draft_input.input_num_tokens == 16
                and draft_input.query_shard is None
                and draft_input.base_model_output.numel() == 16
                and draft_input.base_model_output.is_contiguous()
                and self.hot_token_ids is None
                and not self.draft_uses_mrope
            ):
                return self._draft_tp8_tree(draft_input)
        return super().draft(draft_input)
