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

"""Sonic verifies a PPU draft tree using the target's draws.

Each node uses its depth as the random key and its ancestor path for
penalties. The walk accepts the child matching its parent's draw, so no
draft probabilities are needed. Shards gather candidates as for chains.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import sonic
from tokenspeed_kernel.ops.sampling.triton import verify_tree
from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.sampling.tree_verify import accepted_path_rows

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch


class SonicTreeVerifier:
    """Batch scratch for a fixed tree. Slot state stays on the sampling backend."""

    def __init__(self, rows: int, depth: int):
        self.slots = torch.empty((rows,), dtype=torch.int64)
        self.paths = torch.empty((rows, depth), dtype=torch.int32)
        self.targets = torch.empty((rows, 1), dtype=torch.int32)

    def warmup(
        self,
        backend: SonicSamplingBackend,
        logits: torch.Tensor,
        slots: tuple[torch.Tensor, torch.Tensor],
        offsets: torch.Tensor,
        candidates: torch.Tensor,
        *,
        shard: SampledVocabShard | None = None,
    ) -> None:
        # A chain is valid at every tree size. Cover both slot alignments.
        max_bs, n = candidates.shape
        nodes = torch.arange(n, dtype=torch.int32, device=logits.device)
        parents = (nodes - 1).repeat(max_bs, 1)
        depths = nodes.repeat(max_bs, 1)
        for mapping in slots:
            for bs in range(1, max_bs + 1):
                predict, lengths = self._draw(
                    backend,
                    logits[: bs * n],
                    mapping[:bs],
                    offsets,
                    candidates[:bs],
                    parents[:bs],
                    depths[:bs],
                    shard=shard,
                )
                sonic.count_emitted(backend.state, mapping[:bs], predict, lengths)

    def _draw(
        self,
        backend: SonicSamplingBackend,
        logits: torch.Tensor,
        slot_mapping: torch.Tensor,
        offsets: torch.Tensor,
        candidates: torch.Tensor,
        parents: torch.Tensor,
        depths: torch.Tensor,
        *,
        shard: SampledVocabShard | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One tree verify over whole rows or their vocabulary shards; returns ``(predict, accept_lengths)``, with the path in ``accepted_path``.

        Every node row draws once (``sonic.tree_targets``) and the walk packs
        the draws along the accepted path into predict (``verify_tree``); the
        caller counts the emitted tokens once the ranks agree on them.
        """

        state = backend._check_logits(logits, shard)

        bs, n = candidates.shape
        rows = bs * n

        slots = self.slots[:rows]
        slots.view(bs, n).copy_(slot_mapping[:, None])

        tokens = candidates.to(torch.int32)
        paths = sonic.tree_paths(tokens, parents, depths, self.paths[:rows])
        targets = sonic.tree_targets(
            logits,
            state,
            slots,
            offsets,
            depths.view(-1),
            paths,
            self.targets[:rows],
            backend.scratchpad[:rows],
            sonic.pick(logits.shape[1], rows),
            enable_pdl=pdl_enabled(),
            shard=None if shard is None else backend._vocab_shard(shard),
        )

        predict = backend._predict_buf[:rows]
        lengths = backend._accept_length_buf[:bs]
        # The walk writes predict along each path only; past it, valid ids for the logprob gather.
        predict.zero_()
        verify_tree(
            predict,
            lengths,
            backend.accepted_path(bs, n),
            tokens,
            parents,
            targets.view(-1),
        )

        return predict, lengths

    def verify(
        self,
        backend: SonicSamplingBackend,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        tree: TreeVerifyBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accept each request's draft tree on the target's own draws and count what it emits.

        Synthetic lengths force chains only, as on the greedy backend.
        """

        bs, n = candidates.shape

        shard = logits_output.vocab_shard
        logits = logits_output.next_token_logits if shard is None else shard.logits

        slot_mapping = sampling_info.req_pool_indices[:bs]
        predict, accept_lengths = self._draw(
            backend,
            logits,
            slot_mapping,
            backend._prepare_sampling_offsets(sampling_info),
            candidates,
            tree.parents,
            tree.depths,
            shard=shard,
        )

        # Rank 0 wins on gathered rows (see sample()), and every rank then counts the same tokens.
        if logits_output.vocab_shard is None:
            backend.broadcast_verify_outputs()
        # The fp32 scalars share these decode counts.
        sonic.count_emitted(backend.state, slot_mapping, predict, accept_lengths)

        if backend.config.enable_output_logprobs:
            # predict is packed along the path; score it against the path's own rows.
            path_logits = logits.index_select(
                0, accepted_path_rows(backend.accepted_path(bs, n))
            )
            backend._write_logprob_outputs(
                logits_output, path_logits, sampling_info, predict
            )

        return predict, accept_lengths
