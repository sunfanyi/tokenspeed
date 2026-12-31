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

"""Index a QSA verify tree or its active draft lanes without writing committed KV."""

import torch

from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    qsa_compressed_field,
    qsa_raw_key_field,
    qsa_rope_position_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.layers.attention.qsa.metadata import (
    QSALayout,
    decode_query_lengths,
)
from tokenspeed.runtime.utils.env import envs


def allocate_tree_lanes(pool, slots, dtype):
    """Keep each draft lane's uncommitted keys and rotary positions per layer."""
    buffers = {}
    for field in pool.arena.plan.fields:
        if not field.field_id.endswith(".qsa.raw_key"):
            continue
        layer = cache_field_layer_id(field.field_id)
        if layer not in pool.field_layer_range:
            continue
        raw = pool.arena.field(qsa_raw_key_field(layer))
        rope = pool.arena.field(qsa_rope_position_field(layer))
        comp = pool.arena.field(qsa_compressed_field(layer))
        buffers[layer] = (
            torch.empty((slots, *raw.shape[2:]), device=raw.device, dtype=dtype),
            rope.new_empty((slots, 3)),
            comp.new_empty((slots, comp.shape[-1])),
        )
    return buffers


class TreeVerifyBuffers:
    """Additional target staging for keys completed on a branch of the tree."""

    def __init__(self, pool, layers, shape, raw, positions):
        compressed = [pool.arena.field(qsa_compressed_field(i)) for i in layers]
        self.compressed_cache = compressed[0]
        self.boundary_keys = self.compressed_cache.new_empty(
            (len(compressed), *shape, raw.shape[-1])
        )
        self.qsa_locs = positions.new_empty(shape)
        self.compressed_addresses = torch.tensor(
            [c.data_ptr() for c in compressed], dtype=torch.uint64, device=raw.device
        )

    @property
    def nbytes(self):
        # The compressed cache is owned by the arena.
        return (
            self.boundary_keys.nbytes
            + self.qsa_locs.nbytes
            + self.compressed_addresses.nbytes
        )


def tree_forward_layout(
    ctx,
    backend,
    rows,
    *,
    compressed_token_page_size,
    recent_page_size,
    compress_ratio,
    block_topk,
) -> QSALayout:
    """Share a per-forward tree layout across the indexer and TP8 kernels."""
    from tokenspeed_kernel.ops.attention.qsa.tree import tree_metadata

    cached = ctx.attn_backend.sparse_topk.qsa_metadata
    if cached is not None:
        if (
            not isinstance(cached, QSALayout)
            or cached.tree is None
            or cached.logical_positions.shape[0] != rows
            or cached.seq_lens.shape[0] < ctx.bs
        ):
            raise RuntimeError("Invalid QSA tree layout for this forward")
        return cached

    metadata = backend.metadata_for(ctx.forward_mode)
    seq_lens = metadata.seq_lens[: ctx.bs]
    queries = decode_query_lengths(ctx, rows, force_uniform=True)
    lane = backend.tree_draft
    if lane is not None:
        mask, prefix, width = lane.lane_mask, lane.frontier[: ctx.bs], lane.num_slots
    else:
        mask, width = backend.tree_verify.mask, backend.tree_verify.num_nodes
        prefix = seq_lens - width
    tree, columns = tree_metadata(
        mask,
        prefix,
        queries,
        width,
        metadata.qsa_block_table,
        metadata.recent_block_table,
        compressed_token_page_size,
        recent_page_size,
        compress_ratio,
        block_topk,
    )
    logical, requests, qsa_locs, recent_locs, complete_blocks = columns
    if lane is None:
        backend.tree_qsa_locs(ctx.bs).copy_(qsa_locs)
    full = backend.full_attn_backend.group_view(FULL_ATTENTION, ctx.bs)
    layout = QSALayout(
        tree=tree,
        seq_lens=seq_lens,
        logical_positions=logical,
        request_indices=requests,
        qsa_locs=qsa_locs,
        recent_locs=recent_locs,
        complete_blocks=complete_blocks,
        queries_per_request=queries,
        qsa_page_table=metadata.qsa_block_table,
        full_page_table=full.page_table,
        full_kernel_page_size=full.kernel_page_size,
        reset_draft_tags=None,
    )
    ctx.attn_backend.sparse_topk.qsa_metadata = layout
    return layout


def index_tree(indexer, ctx, backend, raw_q, token_k, positions, cache):
    from tokenspeed_kernel.ops.attention.qsa.tree import (
        compress_tree_keys,
        select_tree_blocks,
        stage_lanes,
        tree_slots,
    )

    raw, compressed, position_cache = cache
    rows = raw_q.shape[0]
    layout = tree_forward_layout(
        ctx,
        backend,
        rows,
        compressed_token_page_size=indexer.compressed_token_page_size,
        recent_page_size=indexer.recent_page_size,
        compress_ratio=indexer.compress_ratio,
        block_topk=indexer.block_topk,
    )
    tree = layout.tree
    requests = layout.request_indices
    lane = backend.tree_draft
    sparse = ctx.attn_backend.sparse_topk
    shared = sparse.decode if indexer.share_topk_for_mtp_iteration else None
    if shared is not None:
        # Step zero selected the accepted prefix, shared by every sibling.
        if lane is not None and shared.shape[0] == ctx.bs:
            shared = shared.repeat_interleave(lane.topk, dim=0)
        if shared.shape[0] < rows:
            raise RuntimeError(
                "QSA MTP top-k reuse requires target-aligned step-0 indices"
            )

    rope = indexer._position_values(positions)
    if lane is not None:
        tree_raw, tree_rope, boundary = backend.tree_lane_buffers(indexer.layer_id)
        stage_lanes(token_k, rope, requests, tree, tree_raw, tree_rope)
        staging = None
    else:
        tree_raw, tree_rope = token_k, rope
        boundary = backend.tree_boundary_keys(indexer.layer_id, ctx.bs)
        staging = backend.verify_staging_buffers(indexer.layer_id, ctx.bs)

    capacity = layout.qsa_page_table.shape[1] * compressed.shape[1]
    rank = capacity > indexer.block_topk
    prepare_query = shared is None and rank
    rotary = indexer.rotary_emb
    if prepare_query and not rotary.is_neox_style:
        raise ValueError("QSA indexer RoPE requires neox-style embeddings")
    sections = getattr(rotary, "mrope_section", None)
    query = compress_tree_keys(
        token_k,
        layout.logical_positions,
        requests,
        layout.recent_locs,
        raw,
        rope,
        position_cache,
        indexer.k_layernorm.gemma_weight,
        indexer.k_layernorm.variance_epsilon,
        rotary.cos_sin_cache,
        layout.qsa_locs,
        indexer.recent_page_size,
        indexer.compress_ratio,
        tree=tree,
        tree_raw=tree_raw,
        tree_rope=tree_rope,
        boundary_keys=boundary,
        stage_verify_buffers=staging,
        query=raw_q if prepare_query else None,
        query_norm_weight=indexer.q_layernorm.gemma_weight if prepare_query else None,
        query_norm_epsilon=(
            indexer.q_layernorm.variance_epsilon if prepare_query else None
        ),
        num_query_heads=indexer.index_n_heads if prepare_query else 0,
        sections=tuple(sections) if sections else None,
        interleaved=bool(getattr(rotary, "mrope_interleaved", False)),
    )
    if shared is not None:
        return shared[:rows]

    # Only unranked slots are layer-invariant. Ranked blocks depend on each layer's QK.
    if rank or tree.packed_slots is None:
        blocks = None
        if rank:
            blocks = select_tree_blocks(
                query,
                compressed,
                layout.qsa_page_table,
                requests,
                tree,
                indexer.compress_ratio,
                boundary,
                indexer.block_topk,
                layout.queries_per_request,
                envs.TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB.get() << 20,
            )
        tree.packed_slots = tree_slots(
            blocks,
            requests,
            layout.logical_positions,
            layout.complete_blocks,
            tree,
            layout.full_page_table,
            layout.full_kernel_page_size,
            indexer.compress_ratio,
            block_topk=indexer.block_topk,
            pack=True,
        )
    selected = tree.packed_slots.slots
    sparse.qsa_selection = None
    if indexer.share_topk_for_mtp_iteration:
        sparse.decode = selected
    return selected
