"""Build the decode specializations reachable up to a rank's request limit."""

from functools import lru_cache
from weakref import WeakKeyDictionary

import torch
from tokenspeed_kernel.ops.attention.qsa.metadata import PackedQSASlots
from tokenspeed_kernel.workspace import zeroed_state
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
    fits_prepare_workspace,
    get_optimal_configs,
    get_prepare_configs,
)

# TVM links each module on its first call on each device. Keep no model or
# tensors alive, and discard the entry when its compiled attention is evicted.
_launched = WeakKeyDictionary()


@lru_cache(maxsize=128)
def _representatives(
    max_batch, query_width, heads, kv_heads, width, dtype, packed=False
):
    # Query rows are dynamic. Pick the smallest legal batch for each pair
    # of attention and preparation configurations; larger rows with the
    # same configuration can only tighten the workspace/index bounds.
    variants = {}
    for batch in range(1, max_batch + 1):
        rows = batch * query_width
        cfg = get_optimal_configs(
            heads,
            kv_heads,
            rows,
            dtype,
            queries_per_req=query_width,
            slot_width=width,
            packed=packed,
        )
        prepare = (
            get_prepare_configs(batch, cfg.block_q, rows) if cfg.block_q > 1 else None
        )
        variants.setdefault((cfg, prepare), (batch, cfg))
    return tuple(variants.values())


def warmup_decode(
    q,
    k,
    v,
    slots,
    *,
    max_batch,
    query_width,
    scale,
    k_scale,
    v_scale,
    sparse_metadata,
    solution,
    override,
    packed_slots=None,
):
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel
    from tokenspeed_kernel.selection import resolve_kernel_override

    forced = resolve_kernel_override("attention", "qsa_sparse_attention", override)
    if forced not in (None, "ppu", "ppu_tilelang_sparse_qsa"):
        return
    pool, kv_heads, dim = k.shape
    heads = q.shape[1]
    width = slots.shape[1]
    if not width or k.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        return
    if not kv_heads or heads % kv_heads or not 1 <= heads // kv_heads <= 32:
        return

    for batch, cfg in _representatives(
        max_batch,
        query_width,
        heads,
        kv_heads,
        width,
        k.dtype,
        packed_slots is not None,
    ):
        rows = batch * query_width
        if rows > q.shape[0] and cfg.block_q > 1:
            # Only independent rows can reuse a single dummy query.
            continue
        if not fits_prepare_workspace(
            rows,
            heads,
            kv_heads,
            width,
            k.dtype,
            query_width,
            q.device,
            packed=packed_slots is not None,
        ):
            # A forced backend reports this layout error if a real request
            # needs it. Warming a different, supported batch must still work.
            continue
        selected = slots[:rows]
        packed = None
        if packed_slots is not None:
            packed = PackedQSASlots(
                selected,
                packed_slots.counts[:rows],
                packed_slots.cu_seqlens_q[: rows + 1],
            )
        kernel = select_qsa_sparse_attention_kernel(
            q[:rows],
            k,
            v,
            selected,
            packed_slots=packed,
            max_seqlen_q=query_width,
            k_scale=k_scale,
            v_scale=v_scale,
            sparse_metadata=sparse_metadata,
            override=override,
            solution=solution,
            scale=scale,
        )
        if kernel.name != "ppu_tilelang_sparse_qsa":
            continue
        from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op import (
            TileLangCompileError,
            _build_attention,
            attention,
        )
        from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
            build_prepare,
        )

        try:
            compiled = _build_attention(
                heads,
                kv_heads,
                dim,
                width,
                scale,
                k.dtype,
                cfg,
                pool * kv_heads * dim > 2**31 - 1,
                q.dtype,
                packed_slots is not None,
                device=q.device,
            )
            prepare = (
                build_prepare(
                    slots, pool, cfg.block_q, batch, sparse_metadata, num_queries=rows
                )
                if cfg.block_q > 1
                else pool
            )
            launches = _launched.setdefault(compiled, set())
            key = q.device, prepare
            if key not in launches:
                probe = q[:rows]
                counts = packed.counts if packed is not None else None
                if rows > q.shape[0]:
                    # Tree nodes and the drafter's single-query step can link
                    # larger variants without a full-batch model forward.
                    probe = q[:1].expand(rows, -1, -1)
                    selected = slots[:1].expand(rows, -1)
                    if counts is not None:
                        counts = counts[:1].expand(rows).contiguous()
                attention(
                    probe,
                    k,
                    v,
                    selected,
                    scale=scale,
                    queries_per_req=query_width,
                    batches=batch,
                    prefill_metadata=sparse_metadata,
                    packed_counts=counts,
                    zeroed_state=zeroed_state,
                )
                launches.add(key)
        except TileLangCompileError:
            if forced is not None:
                raise
