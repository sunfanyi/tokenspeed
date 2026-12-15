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

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import pairwise

import torch
from tokenspeed_kernel.ops.attention._signature import (
    attention_format_signature,
    mxfp8_attention_format_signature,
)
from tokenspeed_kernel.ops.attention.prologue.types import QueryRounding
from tokenspeed_kernel.ops.attention.qsa.metadata import (
    PackedQSASlots,
    QSASparseMetadata,
    QSAWorkspace,
)
from tokenspeed_kernel.ops.kvcache import valid_fp4_kv_layout
from tokenspeed_kernel.ops.tuning import (
    get_autotune_max_num_tokens,
    get_decode_warmup_bounds,
    is_warming_up,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import (
    resolve_kernel_override,
    select_kernel,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import (
    NVFP4_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


def _blockscaled_signature_and_scales(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
):
    """Pick dense vs MXFP8 signature and build the scale kwargs splat.

    q_scale selects the block-scaled path; k_scale/v_scale must accompany it.
    Returns (signature, scale_kwargs) for the paged-KV-cache entry points.
    """
    if q_scale is not None:
        assert (
            k_scale is not None and v_scale is not None
        ), "MXFP8 attention requires q_scale, k_scale, and v_scale together"
        signature = mxfp8_attention_format_signature(
            q=q, k_cache=k_cache, v_cache=v_cache
        )
    else:
        signature = attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache)
    return signature, dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)


LSE_LN = math.log2(math.e)


# ===-----------------------------------------------------------------------===#
# QSA Sparse Attention
# ===-----------------------------------------------------------------------===#


def _warmup_uses_cute_dsl(
    mode: str,
    kernel_name: str,
    *,
    override: str | None,
    solution: str | None,
) -> bool:
    """Apply dispatch precedence: a resolved override takes priority over solution."""
    effective_override = resolve_kernel_override("attention", mode, override)
    if effective_override is not None:
        return effective_override in ("cute_dsl", kernel_name)
    return solution in (None, "cute_dsl")


def _kv_aligned_16(cache: torch.Tensor) -> bool:
    return (
        cache.stride(-1) == 1
        and cache.data_ptr() % 16 == 0
        and all(
            stride * cache.element_size() % 16 == 0 for stride in cache.stride()[:-1]
        )
    )


def _head_traits(q_heads, kv_heads, head_dim, k_dim, v_dim, kv_aligned_16):
    return {
        "num_q_heads": q_heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "value_head_dim": v_dim,
        "equal_head_dims": head_dim == k_dim == v_dim,
        "q_heads_per_kv": q_heads // kv_heads if q_heads % kv_heads == 0 else None,
        "kv_aligned_16": kv_aligned_16,
    }


@lru_cache(maxsize=128)
def _query_dtype(
    q_heads,
    kv_heads,
    head_dim,
    k_dim,
    v_dim,
    kv_aligned_16,
    is_decode,
    solution,
    override,
):
    # PPU FP8 attention consumes the paged cache at unit scale. Its registered
    # kernels select on head geometry and alignment, independent of batch size.
    traits = _head_traits(q_heads, kv_heads, head_dim, k_dim, v_dim, kv_aligned_16)
    traits.update(scalar_scales=True, unscaled_kv=False, is_decode=is_decode)
    registry = KernelRegistry.get()
    native = registry.get_by_name("ppu_flash_attention_qsa_fp8")
    if native is None or not spec_matches_traits(native, traits):
        return torch.bfloat16
    signature = format_signature(
        q=dense_tensor_format(torch.bfloat16),
        k_cache=dense_tensor_format(torch.float8_e4m3fn),
        v_cache=dense_tensor_format(torch.float8_e4m3fn),
    )
    consumer = select_kernel(
        "attention",
        "qsa_sparse_attention",
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )
    if "q_scale" in registry.get_by_name(consumer.name).features:
        return QueryRounding.PREFER_BF16_THEN_E4M3
    return torch.bfloat16


def qsa_query_dtype(
    activation: torch.dtype,
    q_heads: int,
    head_dim: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    is_decode: bool,
    solution: str | None,
    override: str | None,
) -> torch.dtype | QueryRounding:
    """Choose prologue storage for sparse attention reading KV at unit scale.

    Head geometry and cache layout follow the actual QSA consumer. The PPU
    FP8 implementation accepts either BF16 or its unit-scale E4M3 rounding.
    """
    if (
        activation is not torch.bfloat16
        or k_cache.dtype is not torch.float8_e4m3fn
        or v_cache.dtype is not torch.float8_e4m3fn
        or not current_platform().is_ppu
    ):
        return activation
    return _query_dtype(
        q_heads,
        k_cache.shape[-2],
        head_dim,
        k_cache.shape[-1],
        v_cache.shape[-1],
        _kv_aligned_16(k_cache) and _kv_aligned_16(v_cache),
        is_decode,
        solution,
        resolve_kernel_override("attention", "qsa_sparse_attention", override),
    )


def resolve_ppu_qsa_backend(backend: str, kv_dtype: torch.dtype) -> str | None:
    """Resolve a service-level QSA backend once for each target or draft leaf."""
    if backend == "auto":
        return None
    if backend == "tilelang":
        name = "ppu_tilelang_sparse_qsa"
    elif backend == "fa3" and kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        suffix = "fp8" if kv_dtype == torch.float8_e4m3fn else "bf16"
        name = f"ppu_flash_attention_qsa_{suffix}"
    else:
        raise ValueError(f"Unsupported QSA backend {backend!r} for KV dtype {kv_dtype}")
    effective = resolve_kernel_override("attention", "qsa_sparse_attention", name)
    if effective != name:
        raise ValueError(
            f"--qsa-backend {backend} conflicts with kernel override {effective!r}"
        )
    return name


def select_qsa_sparse_attention_kernel(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    max_seqlen_q: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    sparse_metadata: QSASparseMetadata | None,
    override: str | None,
    solution: str | None,
    packed_slots: PackedQSASlots | None = None,
    scale: float | None = None,
):
    """Select the ``qsa_sparse_attention`` kernel for validated inputs.

    Arguments follow ``qsa_sparse_attention``; ``q`` must have at least one row.

    Returns:
        The selected kernel.
    """

    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_fp8_prefill_layout,
    )
    from tokenspeed_kernel.ops.attention.qsa.flashinfer_prims import (
        can_use_primts_fp4_layout,
    )
    from tokenspeed_kernel.ops.attention.qsa.flashinfer_sparse import (
        can_use_flashinfer_sparse_layout,
    )

    # FP4 serves the same logical head width for separate and inline scales.
    fp4_kv = k_cache.dtype == torch.uint8
    head_dim = q.shape[-1]
    key_head_dim = head_dim if fp4_kv else k_cache.shape[-1]
    value_head_dim = head_dim if fp4_kv else v_cache.shape[-1]
    query_width = 1 if max_seqlen_q is None else max_seqlen_q
    scalar_scales = not isinstance(k_scale, torch.Tensor) and not isinstance(
        v_scale, torch.Tensor
    )
    supported_tma_gather_layout = False
    if not fp4_kv and max_seqlen_q is None and sparse_metadata is not None:
        from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
            can_use_cute_dsl_tma_gather_qsa,
        )

        supported_tma_gather_layout = can_use_cute_dsl_tma_gather_qsa(
            q, k_cache, v_cache, sparse_metadata
        )
    traits = {
        "batch_size": q.shape[0] // query_width,
        "q_len": query_width,
        **_head_traits(
            q.shape[1],
            k_cache.shape[1],
            head_dim,
            key_head_dim,
            value_head_dim,
            _kv_aligned_16(k_cache) and _kv_aligned_16(v_cache),
        ),
        "selected_width": selected_slots.shape[1],
        "is_decode": max_seqlen_q is not None,
        "has_sparse_metadata": sparse_metadata is not None,
        "block_size": None if sparse_metadata is None else sparse_metadata.block_size,
        "block_topk": (
            None
            if sparse_metadata is None
            else sparse_metadata.selected_blocks.shape[1]
        ),
        "page_size": None if sparse_metadata is None else sparse_metadata.page_size,
        "scalar_scales": scalar_scales,
        "supported_primts_layout": (
            head_dim == 256
            and sparse_metadata is not None
            and can_use_primts_fp4_layout(
                k_cache, v_cache, k_scale, v_scale, sparse_metadata.page_size
            )
            if fp4_kv
            else scalar_scales
        ),
        "supported_flashinfer_sparse_layout": can_use_flashinfer_sparse_layout(
            q, k_cache, v_cache, k_scale, v_scale, sparse_metadata, scale=scale
        ),
        "unscaled_kv": not fp4_kv and k_scale is None and v_scale is None,
        "supported_tma_gather_layout": supported_tma_gather_layout,
        "supported_fp8_prefill_layout": not fp4_kv
        and max_seqlen_q is None
        and can_use_cute_dsl_fp8_prefill_layout(
            q, k_cache, v_cache, selected_slots, sparse_metadata
        ),
    }
    forced = (
        resolve_kernel_override("attention", "qsa_sparse_attention", override)
        if override is not None
        else None
    )
    force_fa3 = forced in (
        "ppu_flash_attention_qsa_bf16",
        "ppu_flash_attention_qsa_fp8",
    )
    if current_platform().is_ppu and not force_fa3:
        from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import (
            MAX_SLOTS,
            can_group_blocks,
        )
        from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
            fits_prepare_workspace,
        )

        # Long, ragged GQA8 prefills use the four-query physical-block
        # union. Single-row decode compacts slots without group metadata.
        grouped_prefill = (
            max_seqlen_q is None
            and q.shape[0] > 512
            and k_cache.shape[1] >= 2
            and q.shape[1] == 8 * k_cache.shape[1]
        )
        packed = packed_slots is not None and packed_slots.slots is selected_slots
        traits["prefer_ppu_tilelang"] = k_cache.dtype == torch.float8_e4m3fn and (
            packed
            or max_seqlen_q == 1
            or (
                (max_seqlen_q is not None or grouped_prefill)
                and can_group_blocks(sparse_metadata, selected_slots, k_cache.shape[0])
            )
        )
        # The PPU tile kernel gathers contiguous pools and uses unit-scale MMA.
        # The 32-bit Q/output and index offsets must cover the full batch.
        traits["ppu_tilelang_layout"] = (
            (scale is None or scale > 0)
            and k_cache.is_contiguous()
            and v_cache.is_contiguous()
            and selected_slots.dtype in (torch.int32, torch.int64)
            and 1 < k_cache.shape[0] <= MAX_SLOTS
            and fits_prepare_workspace(
                q.shape[0],
                q.shape[1],
                k_cache.shape[1],
                selected_slots.shape[1],
                k_cache.dtype,
                max_seqlen_q,
                q.device,
                packed=packed,
            )
            and max(q.numel(), selected_slots.numel()) < 1 << 31
            and traits["scalar_scales"]
            and k_scale in (None, 1.0)
            and v_scale in (None, 1.0)
        )
    if fp4_kv:
        signature = format_signature(
            q=dense_tensor_format(q.dtype),
            k_cache=tensor_format("nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE),
            v_cache=tensor_format("nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE),
        )
    else:
        signature = attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache)
    kernel = select_kernel(
        "attention",
        "qsa_sparse_attention",
        signature,
        features=frozenset({"q_scale"}) if q.dtype == torch.float8_e4m3fn else None,
        traits=traits,
        solution=solution,
        override=override,
    )
    if (
        kernel.name == "ppu_tilelang_sparse_qsa"
        and resolve_kernel_override("attention", "qsa_sparse_attention", override)
        is not None
    ):
        # A named override bypasses the registry's layout and dtype checks.
        spec = KernelRegistry.get().get_by_name(kernel.name)
        if (
            not traits.get("ppu_tilelang_layout")
            or signature not in spec.format_signatures
            or not spec_matches_traits(spec, {**traits, "prefer_ppu_tilelang": True})
        ):
            raise ValueError("PPU TileLang QSA cannot consume this KV or slot layout")
    elif force_fa3:
        spec = KernelRegistry.get().get_by_name(kernel.name)
        if signature not in spec.format_signatures or not spec_matches_traits(
            spec, traits
        ):
            raise ValueError("PPU FA3 QSA cannot consume this KV or query layout")
    return kernel


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int | None,
    metadata_capacity_rows: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    override: str | None,
    solution: str | None,
    sparse_metadata: QSASparseMetadata | None,
    q_scale: float | None = None,
    packed_slots: PackedQSASlots | None = None,
) -> torch.Tensor:
    """Attend to a per-query list of physical QSA KV-cache slots.

    Args:
        q: Query tensor shaped ``[tokens, query_heads, head_dim]``.
        k_cache: Flattened key cache shaped
            ``[cache_slots, kv_heads, head_dim]``. Slot 1 must contain finite
            values for masked reads; slot 0 may contain NaN/Inf. An FP4 cache
            stores ``head_dim // 2`` uint8 E2M1 bytes per head, followed by
            ``head_dim // 16`` E4M3 bytes when scales are inline.
        v_cache: Flattened value cache shaped
            ``[cache_slots, kv_heads, value_head_dim]`` with the same slot 1
            requirement. Both caches must have at least two slots.
        selected_slots: Physical cache slots shaped ``[tokens, budget]``;
            non-positive values are ignored.
        scale: Softmax scale applied to query-key scores.
        max_seqlen_q: Uniform query tokens per request for decode: 1 for
            normal decode and ``spec_num_tokens`` for compact speculative
            decode. Pass None for prefill or mixed/ragged queries, including
            a prefill containing only one token.
        metadata_capacity_rows: Row capacity reserved by stateful fallback
            implementations. Pass ``None`` to use the actual query-row count;
            workspace-free kernels ignore it.
        k_scale: Optional scalar FP8 key descale, or the FP4 key scale plane
            shaped ``[cache_slots, kv_heads, head_dim // 16]`` (uint8 E4M3
            bytes, one scale per 16 channels, no global scale).
        v_scale: Optional scalar FP8 value descale, or the FP4 value scale
            plane with four consecutive tokens interleaved within each head.
            Pass ``None`` for both FP4 scale planes for inline scales.
        override: Optional registered kernel name or solution override.
        solution: Optional kernel solution selected through normal capability
            and shape filtering.
        sparse_metadata: Logical representation of the same slots, enabling
            grouped attention kernels. Pass ``None`` explicitly for direct-slot
            kernels. FP8 queries require logical metadata for PrimTS.
        q_scale: Positive Python scalar query descale required for E4M3 FP8 Q.
        packed_slots: Optional compact slot lengths produced alongside the exact
            selected slot tensor. Supported kernels consume them directly.

    Returns:
        Attention output shaped
        ``[tokens, query_heads, value_head_dim]`` with the query dtype, or BF16
        for FP8 queries.

    The CuTe DSL implementation is preferred for supported uniform decode on
    SM100/SM103/SM107. SM107 BF16 prefill with compatible logical metadata uses
    TMA gather; SM100/SM103 use FlashInfer PrimTS QSA for supported BF16 inputs
    with logical metadata and for E4M3 FP8 Q with E4M3 FP8 KV.
    SM107 FP8 prefill uses native CuTe FP8 Q/P operands
    for its supported dense geometry; these extra roundings can change outputs.
    Other supported NVIDIA inputs retain FA2.
    GFX950 uses the Gluon kernel and other AMD GPUs the portable Triton kernel.
    SM100/SM103 D256 FP4 KV uses PrimTS with compatible logical metadata and
    cache strides. The portable Triton kernel reads FP4 KV over physical slots.
    On PPU, TileLang and SAIL FlashAttention read the paged cache directly.
    The FP8 paths round Q to E4M3FN with unit scale.
    Selection preserves prefill versus decode before adapting ragged inputs to
    independent one-token query rows.
    """

    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("QSA sparse attention expects rank-three Q/K/V tensors")
    fp8_q = q.dtype == torch.float8_e4m3fn
    if fp8_q != (q_scale is not None):
        raise ValueError("QSA q_scale is required for FP8 queries only")
    if isinstance(q_scale, torch.Tensor):
        raise TypeError("QSA q_scale must be a Python scalar")
    if q_scale is not None and (
        isinstance(q_scale, bool)
        or not isinstance(q_scale, (int, float))
        or not math.isfinite(q_scale)
        or q_scale <= 0
    ):
        raise ValueError("QSA q_scale must be finite and positive")
    if selected_slots.ndim != 2 or selected_slots.shape[0] != q.shape[0]:
        raise ValueError("QSA selected slots must have one row per query token")
    query_width = 1 if max_seqlen_q is None else max_seqlen_q
    if query_width < 1:
        raise ValueError("QSA max_seqlen_q must be positive")
    if q.shape[0] % query_width:
        raise ValueError("QSA query rows must be divisible by max_seqlen_q")
    if sparse_metadata is not None:
        sparse_metadata.validate(
            q.shape[0], selected_slots.shape[1], query_width=max_seqlen_q
        )
    if q.shape[0] == 0:
        value_dim = q.shape[-1] if k_cache.dtype == torch.uint8 else v_cache.shape[-1]
        return q.new_empty(
            (0, q.shape[1], value_dim),
            dtype=torch.bfloat16 if fp8_q else q.dtype,
        )
    if k_cache.shape[0] < 2 or v_cache.shape[0] < 2:
        raise ValueError("QSA caches must include slot 1 for masked reads")
    if k_cache.dtype == torch.uint8:
        if not valid_fp4_kv_layout(
            k_cache, v_cache, k_scale, v_scale, head_dim=q.shape[-1]
        ):
            raise ValueError(
                "FP4 KV attention requires matching uint8 rows with inline or separate scales"
            )
    elif isinstance(k_scale, torch.Tensor) or isinstance(v_scale, torch.Tensor):
        raise ValueError("block-scale planes require an FP4 KV cache")
    # A graph break can replace the slot tensor without updating the sidecar.
    if packed_slots is not None and packed_slots.slots is not selected_slots:
        packed_slots = None
    if is_warming_up() and max_seqlen_q is not None and current_platform().is_ppu:
        bounds = get_decode_warmup_bounds()
        if bounds is not None:
            from tokenspeed_kernel.ops.attention.qsa.ppu_tilelang_warmup import (
                warmup_decode,
            )

            warmup_decode(
                q,
                k_cache,
                v_cache,
                selected_slots,
                packed_slots=packed_slots,
                max_batch=bounds[0],
                query_width=max_seqlen_q,
                scale=scale * q_scale if fp8_q else scale,
                k_scale=k_scale,
                v_scale=v_scale,
                sparse_metadata=sparse_metadata,
                solution=solution,
                override=override,
            )
    if (
        not fp8_q
        and is_warming_up()
        and k_cache.dtype != torch.uint8
        and _warmup_uses_cute_dsl(
            "qsa_sparse_attention",
            "cute_dsl_blackwell_qsa_sparse_attention",
            override=override,
            solution=solution,
        )
    ):
        from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
            _warmup_qsa_sparse_attention,
        )

        _warmup_qsa_sparse_attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            max_rows=get_autotune_max_num_tokens(),
        )
    kernel = select_qsa_sparse_attention_kernel(
        q,
        k_cache,
        v_cache,
        selected_slots,
        max_seqlen_q=max_seqlen_q,
        k_scale=k_scale,
        v_scale=v_scale,
        sparse_metadata=sparse_metadata,
        override=override,
        solution=solution,
        packed_slots=packed_slots,
        scale=scale,
    )
    metadata_kwargs = {}
    if kernel.name == "ppu_tilelang_sparse_qsa":
        metadata_kwargs["allow_compile_fallback"] = (
            resolve_kernel_override("attention", "qsa_sparse_attention", override)
            is None
        )
    features = KernelRegistry.get().get_by_name(kernel.name).features
    if "packed_qsa_slots" in features and packed_slots is not None:
        metadata_kwargs["packed_slots"] = packed_slots
    if "qsa_sparse_metadata" in features:
        metadata_kwargs["sparse_metadata"] = sparse_metadata
        # Grouped attention reads request boundaries from its logical metadata.
        query_width = max_seqlen_q
    if fp8_q:
        metadata_kwargs["q_scale"] = q_scale
    return kernel(
        q,
        k_cache,
        v_cache,
        selected_slots,
        scale=scale,
        max_seqlen_q=query_width,
        metadata_capacity_rows=metadata_capacity_rows,
        k_scale=k_scale,
        v_scale=v_scale,
        **metadata_kwargs,
    )


# ===-----------------------------------------------------------------------===#
# QSA BF16 KV Scratch
# ===-----------------------------------------------------------------------===#


def qsa_prefill_reads_fp8_cache(q_heads: int, kv_heads: int) -> bool:
    """Whether large QSA prefill calls attend an FP8 E4M3 cache directly.

    SM107 grouped prefill reads the original cache for eight or twelve
    query heads per KV head over two KV heads.

    Args:
        q_heads: Query heads per rank.
        kv_heads: KV heads per rank.

    Returns:
        True when prefill calls should read the FP8 cache directly.
    """
    platform = current_platform()
    return (
        platform.is_nvidia
        and platform.arch_version == ArchVersion(10, 7)
        and kv_heads == 2
        and q_heads in (16, 24)
    )


def qsa_block_prefill_if_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    metadata: QSASparseMetadata,
    *,
    max_seq_len: int,
    scale: float,
    out: torch.Tensor,
    host_seq_lens: tuple[int, ...] | None = None,
) -> torch.Tensor | None:
    """Attend to logical QSA blocks when the grouped FP8 prefill layout fits.

    Args:
        q: BF16 prefill queries in original row order.
        k_cache: Physical E4M3FN keys at unit scale.
        v_cache: Values in the same layout as the keys.
        metadata: Logical selection and host/device cumulative query lengths.
        max_seq_len: Maximum visible KV length from the host forward metadata.
        scale: Softmax scale.
        out: Contiguous BF16 destination matching q. Packed row-tile attention
            requires disjoint storage from Q/K/V.
        host_seq_lens: Visible KV lengths in request order, mirroring
            ``metadata.seq_lens``. Optional for kernels reading the cache
            directly. Packed row-tile attention requires exact lengths.

    Returns:
        The filled destination, or None when grouped prefill is unavailable.
    """
    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_qsa_byte_union,
        cute_dsl_qsa_byte_union_prefill,
    )

    if (
        not qsa_prefill_reads_fp8_cache(q.shape[1], k_cache.shape[1])
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != k_cache.dtype
    ):
        return None
    kernel = select_kernel(
        "attention",
        "qsa_block_prefill",
        attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache),
    )
    offsets = metadata.query_start_loc
    pages = -(-max_seq_len // metadata.page_size)
    args = (
        q,
        k_cache,
        v_cache,
        metadata.selected_blocks,
        metadata.query_positions,
        metadata.block_table[: len(offsets) - 1, :pages],
        metadata.cu_query_lens,
    )
    kwargs = {
        "extend_lens": tuple(end - begin for begin, end in pairwise(offsets)),
        "page_size": metadata.page_size,
        "scale": scale,
        "out": out,
    }
    spec = KernelRegistry.get().get_by_name(kernel.name)
    if "qsa_host_kv_lengths" in spec.features:
        if metadata.block_size == 4 and host_seq_lens is not None:
            if (
                len(host_seq_lens) + 1 != len(offsets)
                or max(host_seq_lens, default=0) != max_seq_len
            ):
                raise ValueError(
                    "QSA host KV lengths must match the request count and maximum"
                )
            result = kernel(
                *args, seq_lens=metadata.seq_lens, host_seq_lens=host_seq_lens, **kwargs
            )
            if result is not None:
                return result
        # This batch cannot be packed. The direct-cache provider needs no host lengths.
        kernel = cute_dsl_qsa_byte_union_prefill
    if not can_use_cute_dsl_qsa_byte_union(q, k_cache, v_cache, metadata, pages):
        return None
    return kernel(*args, enable_pdl=pdl_enabled(), **kwargs)


def qsa_bf16_scratch_pages(seq_lens: Iterable[int], page_size: int) -> int:
    """Scratch pages one ``qsa_bf16_kv_scratch`` call needs.

    Args:
        seq_lens: Host lengths (cached prefix plus new tokens) of the call's
            requests, in page-table row order.
        page_size: Tokens per page-table entry.

    Returns:
        ``1 + sum(ceil(seq_len / page_size))``: the reserved page 0 and every
        page of every request.
    """
    if page_size <= 0:
        raise ValueError("QSA BF16 scratch page size must be positive")
    return 1 + sum(-(-int(length) // page_size) for length in seq_lens)


def qsa_bf16_kv_scratch(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_requests: int,
    page_size: int,
    scratch_pages: int,
    k_scratch: torch.Tensor,
    v_scratch: torch.Tensor,
    page_map: torch.Tensor,
    out_slots: torch.Tensor,
    enable_pdl: bool,
    override: str | None,
    solution: str | None,
) -> torch.Tensor:
    """Copy one call's FP8 KV pages into a BF16 scratch and remap its slots.

    Request ``r`` owns scratch pages ``[first_r, first_r + n_r)``, with
    ``n_r = ceil(seq_lens[r] / page_size)`` and ``first_r = 1 + sum_{s < r}
    n_s``: its page-table columns ``[0, n_r)`` are copied there in order,
    converted exactly from E4M3 to BF16, the values an FP8 kernel reading the
    cache at unit scale computes. Scratch page 0 is never written; padded
    slots keep their ids and attention kernels read slot 1 for them, so the
    caller keeps page 0 finite.

    Args:
        k_cache: FP8 E4M3FN keys ``[cache_slots, kv_heads, head_dim]``, heads
            contiguous within a slot.
        v_cache: Values with the keys' shape, dtype and slot stride.
        selected_slots: Int32 physical slots ``[rows, width]`` with contiguous
            columns; non-positive entries are padding. Every positive slot
            must lie in its request's first ``n_r`` pages; one that does not
            reads a stale ``page_map`` entry and becomes padding or another
            page of this call, never an address past the copied pages.
        page_table: Physical page ids ``[>= num_requests, pages]`` with
            contiguous columns.
        seq_lens: Device lengths ``[>= num_requests]``, equal to the host
            lengths ``scratch_pages`` was computed from.
        num_requests: Leading page-table rows to copy.
        page_size: Tokens per page-table entry.
        scratch_pages: ``qsa_bf16_scratch_pages`` of the host lengths; the
            copy launch covers scratch pages ``[1, scratch_pages)``.
        k_scratch: Contiguous BF16 keys ``[scratch_slots, kv_heads,
            head_dim]`` holding at least ``scratch_pages`` whole pages.
        v_scratch: BF16 values with the scratch keys' shape.
        page_map: Contiguous int32 workspace with at least one entry per
            cache page. For valid slots and lengths its prior contents are
            never read: the copy writes every entry the remap reads, so it may
            alias memory that is free until the remap finishes.
        out_slots: Int32 output ``[rows, width]`` with contiguous columns.
        enable_pdl: Use programmatic dependent launch where supported.
        override: Optional registered kernel name or solution override.
        solution: Optional kernel solution.

    Returns:
        ``out_slots``: each positive slot ``p * page_size + o`` rewritten to
        ``page_map[p] * page_size + o``; padding unchanged.
    """
    kernel = select_kernel(
        "attention",
        "qsa_bf16_kv_scratch",
        format_signature(
            k_cache=dense_tensor_format(k_cache.dtype),
            k_scratch=dense_tensor_format(k_scratch.dtype),
        ),
        solution=solution,
        override=override,
    )
    return kernel(
        k_cache,
        v_cache,
        selected_slots,
        page_table,
        seq_lens,
        num_requests=num_requests,
        page_size=page_size,
        scratch_pages=scratch_pages,
        k_scratch=k_scratch,
        v_scratch=v_scratch,
        page_map=page_map,
        out_slots=out_slots,
        enable_pdl=enable_pdl,
    )


# ===-----------------------------------------------------------------------===#
# QSA Indexer Block Selection
# ===-----------------------------------------------------------------------===#


def qsa_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int | None,
    enable_pdl: bool,
    override: str | None,
    solution: str | None,
) -> torch.Tensor:
    """Score each query row's complete compressed QSA blocks.

    Args:
        query: Index queries shaped ``[rows, heads, head_dim]`` with a
            contiguous last dimension.
        key_cache: Compressed keys shaped ``[slots, 1, head_dim]``.
        page_table: Compressed-cache page ids shaped ``[requests, pages]``.
        request_indices: Owning request per query row.
        complete_blocks: Fully compressed block count per row.
        page_size: Compressed rows per page.
        queries_per_request: Uniform consecutive rows per request, or None
            for ragged layouts; implementations may share key tiles within
            these runs.
        enable_pdl: Use programmatic dependent launch where supported.
        override: Optional registered kernel name.
        solution: Optional kernel solution.

    Returns:
        FP32 scores shaped ``[rows, pages * page_size]``: the summed ReLU of
        the head dot products below each row's ``complete_blocks``. Later
        columns are unspecified; selectors must receive ``complete_blocks``.
    """

    traits = {"num_heads": query.shape[1], "head_dim": query.shape[2]}
    if current_platform().is_ppu and query.dtype == torch.float8_e4m3fn:
        from tokenspeed_kernel.ops.attention.qsa.ppu import can_use_ppu_grouped_scores

        traits["ppu_grouped_scores"] = (
            solution in (None, "ppu")
            and resolve_kernel_override("attention", "qsa_block_scores", override)
            in (None, "ppu", "ppu_qsa_block_scores")
            and can_use_ppu_grouped_scores(
                query,
                key_cache,
                page_table,
                request_indices,
                complete_blocks,
                page_size=page_size,
                queries_per_request=queries_per_request,
            )
        )
    kernel = select_kernel(
        "attention",
        "qsa_block_scores",
        format_signature(
            query=dense_tensor_format(query.dtype),
            key_cache=dense_tensor_format(key_cache.dtype),
        ),
        traits=traits,
        solution=solution,
        override=override,
        features=frozenset({"logits"}),
    )
    return kernel(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        queries_per_request=queries_per_request,
        enable_pdl=enable_pdl,
    )


def qsa_block_topk_select(
    logits: torch.Tensor,
    topk: int,
    *,
    lengths: torch.Tensor,
    enable_pdl: bool,
    override: str | None,
    solution: str | None,
) -> torch.Tensor:
    """Select each row's ``topk`` highest QSA block scores.

    Args:
        logits: FP32 scores shaped ``[rows, cols]`` from ``qsa_block_scores``.
            Scored prefixes must be finite; later columns are ignored.
        topk: Blocks selected per row.
        lengths: Per-row count of scored columns in ``[0, cols]``.
            Later columns may be uninitialized.
        enable_pdl: Use programmatic dependent launch where supported.
        override: Optional registered kernel name.
        solution: Optional kernel solution.

    Returns:
        Int32 column ids shaped ``[rows, topk]`` in no particular order,
        padded with ``-1`` when a row has fewer scored columns. Equal scores
        at the threshold may select different column ids across solutions.
    """

    from tokenspeed_kernel.ops.attention.qsa.cuda import (
        warn_if_cuda_topk_unavailable,
    )

    warn_if_cuda_topk_unavailable(
        logits.dtype,
        topk,
        solution=solution,
        override=override,
    )
    kernel = select_kernel(
        "attention",
        "qsa_block_topk_select",
        format_signature(logits=dense_tensor_format(logits.dtype)),
        traits={"topk": topk},
        solution=solution,
        override=override,
        features=frozenset({"logits"}),
    )
    return kernel(
        logits,
        topk,
        lengths=lengths,
        enable_pdl=enable_pdl,
    )


def qsa_block_topk_stream(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    enable_pdl: bool,
    override: str | None,
    solution: str | None,
    _allow_native_prefill: bool = True,
) -> torch.Tensor:
    """Score and select each row's top-k QSA blocks within the scratch budget.

    Args:
        query: Index queries shaped ``[rows, heads, head_dim]``.
        key_cache: Compressed keys shaped ``[slots, 1, head_dim]``.
        page_table: Compressed-cache page ids shaped ``[requests, pages]``.
        request_indices: Owning request per query row.
        complete_blocks: Fully compressed block count per row.
        page_size: Compressed rows per page.
        block_topk: Blocks selected per row.
        queries_per_request: Uniform request-run width or None for ragged rows.
        max_partial_bytes: Memory budget for score tiles or partial top-k buffers.
        enable_pdl: Use programmatic dependent launch where supported.
        override: Optional registered kernel name.
        solution: Optional kernel solution.

    Returns:
        Int32 block ids shaped ``[rows, block_topk]`` in no particular order;
        invalid entries are ``-1``.
    """

    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_qwen4_exp_qsa_block_topk,
    )

    supported_layout = can_use_cute_dsl_qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
    )
    if is_warming_up() and _warmup_uses_cute_dsl(
        "qsa_block_topk_stream",
        "cute_dsl_qwen4_exp_qsa_block_topk",
        override=override,
        solution=solution,
    ):
        from tokenspeed_kernel.ops.attention.qsa.cute_dsl import _warmup_qsa_stream_topk

        _warmup_qsa_stream_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            max_partial_bytes=max_partial_bytes,
            enable_pdl=enable_pdl,
        )
    score_row_bytes = page_table.shape[1] * page_size * 4
    ppu_stream_fits = 0 < score_row_bytes <= max_partial_bytes
    if not ppu_stream_fits and _allow_native_prefill and current_platform().is_ppu:
        from tokenspeed_kernel.ops.attention.qsa.ppu import can_use_ppu_prefill_topk

        ppu_stream_fits = can_use_ppu_prefill_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            max_partial_bytes=max_partial_bytes,
        )
    kernel = select_kernel(
        "attention",
        "qsa_block_topk_stream",
        format_signature(
            query=dense_tensor_format(query.dtype),
            key_cache=dense_tensor_format(key_cache.dtype),
        ),
        traits={
            "num_q_heads": query.shape[1],
            "head_dim": query.shape[2],
            "page_size": page_size,
            "block_topk": block_topk,
            "supported_layout": supported_layout,
            "ppu_stream_fits": ppu_stream_fits,
        },
        solution=solution,
        override=override,
        features=frozenset({"stream"}),
    )
    if not _allow_native_prefill and kernel.name == "ppu_qsa_block_topk_stream":
        kernel = partial(kernel, use_native_prefill=False)
    return kernel(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
        enable_pdl=enable_pdl,
    )


def _qsa_four_query_live_path(
    *,
    num_requests: int,
    num_blocks: int,
    page_size: int,
    supported_layout: bool,
    fits_logits: bool,
    live_page_counts: Sequence[int],
    sm_count: int,
    is_sm107: bool,
) -> str:
    if len(live_page_counts) != num_requests:
        raise ValueError("QSA live page counts must have one entry per query run")
    if any(
        type(page_count) is not int
        or page_count < 0
        or page_count * page_size > num_blocks
        for page_count in live_page_counts
    ):
        raise ValueError("QSA live page counts must fit the compressed-cache table")
    # Four-query SM107 measurements favor materialized scores when a long
    # table's live history is short or sparsely occupies the streaming grid.
    maximum = max(live_page_counts)
    total = sum(live_page_counts)
    sparse = maximum > 2 and 3 * total <= sm_count * (maximum - 2)
    short = maximum * page_size <= 8256 and total * page_size <= 4096 * sm_count
    if (
        fits_logits
        and supported_layout
        and is_sm107
        and num_blocks >= 32768
        and num_requests <= sm_count
        and (sparse or short)
    ):
        return "logits"
    return "stream"


@dataclass(frozen=True)
class QSATopKAutoPlan:
    """The automatic path policy for one fixed query/table geometry."""

    rows: int
    num_blocks: int
    page_size: int
    queries_per_request: int | None
    supported_layout: bool
    fits_logits: bool
    sm_count: int
    is_sm107: bool

    def path(self, live_page_counts: Sequence[int] | None) -> str:
        min_stream_rows = 512 if self.num_blocks >= 16384 else 8192
        # Odd request widths cannot share K in the power-of-two logits tile:
        # gcd(width, tile width) is one. Streaming shares K across queries.
        if (
            self.queries_per_request is not None
            and self.queries_per_request > 1
            and self.queries_per_request % 2
            and self.num_blocks >= 8192
        ):
            min_stream_rows = 192 if self.queries_per_request == 3 else 384
        elif self.queries_per_request == 4 and self.num_blocks >= 32768:
            min_stream_rows = 384
        prefer_stream = self.supported_layout and self.rows >= min_stream_rows
        shape_path = "stream" if prefer_stream or not self.fits_logits else "logits"
        if (
            shape_path != "stream"
            or self.queries_per_request != 4
            or not live_page_counts
        ):
            return shape_path
        return _qsa_four_query_live_path(
            num_requests=len(live_page_counts),
            num_blocks=self.num_blocks,
            page_size=self.page_size,
            supported_layout=self.supported_layout,
            fits_logits=self.fits_logits,
            live_page_counts=live_page_counts,
            sm_count=self.sm_count,
            is_sm107=self.is_sm107,
        )

    def needs_dual_decode_graph(self) -> bool:
        """Whether live page counts can choose either path at this graph width."""
        if self.queries_per_request != 4 or not self.fits_logits:
            return False
        return (
            self.path(None) == "stream"
            and self.path((0,) * (self.rows // 4)) == "logits"
        )


def qwen4_exp_qsa_block_topk_auto_plan(
    *,
    rows: int,
    num_q_heads: int,
    head_dim: int,
    key_slots: int,
    num_blocks: int,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    max_logits_bytes: int,
) -> QSATopKAutoPlan:
    """Plan automatic routing from the fixed graph geometry, without tensors.

    Args:
        rows: Physical query rows, including graph padding.
        num_q_heads: Query heads per row.
        head_dim: Width of each query and key head.
        key_slots: Allocated compressed-cache slots.
        num_blocks: Logical compressed-block capacity of the page table.
        page_size: Compressed blocks per cache page.
        block_topk: Blocks selected per row.
        queries_per_request: Uniform query-run width, or None for ragged rows.
        max_partial_bytes: Global scratch budget for streaming selection.
        max_logits_bytes: Score-matrix budget for automatic routing.

    Returns:
        The path policy and second-graph requirement for this geometry.
    """
    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_qwen4_exp_qsa_block_topk_geometry,
    )

    supported_layout = can_use_cute_dsl_qwen4_exp_qsa_block_topk_geometry(
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        key_slots=key_slots,
        num_blocks=num_blocks,
        page_size=page_size,
        block_topk=block_topk,
        rows=rows,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
    )
    platform = current_platform()
    return QSATopKAutoPlan(
        rows=rows,
        num_blocks=num_blocks,
        page_size=page_size,
        queries_per_request=queries_per_request,
        supported_layout=supported_layout,
        fits_logits=rows * num_blocks * 4 <= max_logits_bytes,
        sm_count=platform.sm_count,
        is_sm107=platform.is_nvidia and platform.arch_version == ArchVersion(10, 7),
    )


def qwen4_exp_qsa_block_topk_check_plan(
    plan: QSATopKAutoPlan,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
) -> None:
    """Check that actual tensors still satisfy a static capture plan's layout.

    Args:
        plan: Automatic-routing plan made before the tensors were available.
        query: Queries shaped ``[rows, heads, head_dim]``.
        key_cache: Compressed keys shaped ``[slots, 1, head_dim]``.
        page_table: Physical compressed-cache page ids.
        request_indices: Owning request per query row.
        complete_blocks: Fully compressed block count per row.
        page_size: Compressed blocks per cache page.
        block_topk: Blocks selected per row.
        queries_per_request: Uniform query-run width, or None for ragged rows.
        max_partial_bytes: Global scratch budget for streaming selection.

    Raises:
        RuntimeError: The tensor layout differs from the planned layout.
    """
    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_qwen4_exp_qsa_block_topk,
    )

    supported_layout = can_use_cute_dsl_qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
    )
    if supported_layout != plan.supported_layout:
        raise RuntimeError("QSA tensor layout differs from its automatic-routing plan")


def qwen4_exp_qsa_block_topk(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    max_logits_bytes: int,
    path: str,
    enable_pdl: bool,
    solution: str | None,
    override: str | None,
    live_page_counts: Sequence[int] | None = None,
) -> torch.Tensor:
    """Select the highest-scoring compressed blocks through kernel selection.

    Args:
        query: Query tensor shaped ``[rows, heads, head_dim]``.
        key_cache: Flattened compressed keys shaped ``[slots, 1, head_dim]``.
        page_table: Physical compressed-cache pages shaped ``[requests, pages]``
            with contiguous columns; holes and padding are zero.
        request_indices: Contiguous owning request id per query row.
        complete_blocks: Contiguous fully compressed block counts shaped
            ``[rows]``, between zero and the page-table capacity.
        page_size: Compressed-cache rows covered by one logical page.
        block_topk: Power-of-two blocks selected per row, at least 64.
        queries_per_request: Uniform consecutive query rows per request, or
            ``None`` for ragged/mixed runs. A positive width must divide rows;
            callers guarantee one owner per run. Each row keeps its frontier.
        max_partial_bytes: Global scratch budget for streaming selection,
            excluding the output. A streaming provider may hold a tile of
            FP32 scores. Grouped CuTe streaming needs no scratch.
        max_logits_bytes: Score-matrix budget for ``auto``. Exceeding it
            selects streaming regardless of query size.
        live_page_counts: Optional compressed-cache page count per live request,
            excluding graph padding. Complete four-query SM107 verification can
            use these for selector policy; other layouts retain shape routing.
        path: ``"logits"`` materializes FP32 scores then radix-selects;
            ``"stream"`` scores and selects within the scratch budget. ``"auto"`` uses the
            query-row count, table capacity and supported layout, independently
            of prefill/decode. Explicit paths bypass the logits budget.
        enable_pdl: Explicit programmatic dependent launch ordering.
        solution: Optional registered backend, such as ``"cute_dsl"`` or
            ``"triton"``, filtered within the selected path.
        override: Optional registered kernel name or backend override.

    Returns:
        Int32 logical block ids shaped ``[rows, block_topk]``, padded with
        ``-1``. Output order and boundary tie ids are unspecified.
    """
    from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
        can_use_cute_dsl_qwen4_exp_qsa_block_topk,
    )

    if query.ndim != 3 or key_cache.ndim != 3 or page_table.ndim != 2:
        raise ValueError("QSA block top-k expects rank-three Q/K and a rank-two table")
    if block_topk < 64 or block_topk & (block_topk - 1):
        raise ValueError("QSA block top-k needs a power-of-two topk >= 64")
    if path not in ("auto", "stream", "logits"):
        raise ValueError(
            f"QSA top-k path must be 'auto', 'stream' or 'logits', got {path!r}"
        )
    rows = query.shape[0]
    if key_cache.shape[1:] != (1, query.shape[2]):
        raise ValueError("QSA keys must have one head with the query head dimension")
    if request_indices.shape != (rows,) or complete_blocks.shape != (rows,):
        raise ValueError("QSA block top-k metadata must have one entry per query row")
    if (
        page_table.stride(1) != 1
        or not request_indices.is_contiguous()
        or not complete_blocks.is_contiguous()
    ):
        raise ValueError(
            "QSA block top-k requires contiguous table columns and row metadata"
        )
    if queries_per_request is not None and (
        queries_per_request < 1 or rows % queries_per_request
    ):
        raise ValueError("QSA queries_per_request must be positive and divide rows")
    num_blocks = page_table.shape[1] * page_size
    if rows == 0 or num_blocks == 0:
        return torch.full(
            (rows, block_topk), -1, dtype=torch.int32, device=query.device
        )

    allow_native_prefill = True
    if path == "auto":
        plan = qwen4_exp_qsa_block_topk_auto_plan(
            rows=rows,
            num_q_heads=query.shape[1],
            head_dim=query.shape[2],
            key_slots=key_cache.shape[0],
            num_blocks=num_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=max_partial_bytes,
            max_logits_bytes=max_logits_bytes,
        )
        # Ordinary auto follows actual tensor support; capture checks its
        # static plan separately.
        supported_layout = can_use_cute_dsl_qwen4_exp_qsa_block_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=max_partial_bytes,
        )
        plan = replace(plan, supported_layout=supported_layout)
        # Host spans complement shape routing without reading device frontiers.
        path = plan.path(live_page_counts)
        if current_platform().is_ppu:
            from tokenspeed_kernel.ops.attention.qsa.ppu import auto_ppu_prefill_topk

            stream_override = resolve_kernel_override(
                "attention", "qsa_block_topk_stream", override
            )
            stream_allowed = (
                stream_override in ("ppu", "ppu_qsa_block_topk_stream")
                if stream_override is not None
                else solution in (None, "ppu")
            )
            allow_native_prefill = False
            if stream_allowed:
                # Let an explicit scorer or selector see logits whenever they fit.
                allow_native_prefill = all(
                    resolve_kernel_override("attention", mode, None) is None
                    for mode in ("qsa_block_scores", "qsa_block_topk_select")
                ) and auto_ppu_prefill_topk(
                    query,
                    key_cache,
                    page_table,
                    request_indices,
                    complete_blocks,
                    page_size=page_size,
                    block_topk=block_topk,
                    queries_per_request=queries_per_request,
                    max_partial_bytes=max_partial_bytes,
                    fits_logits=plan.fits_logits,
                )
                if allow_native_prefill:
                    path = "stream"
        # A logits startup must still prepare later stream calls. Stream calls
        # share the warmup in qsa_block_topk_stream below.
        if (
            path == "logits"
            and is_warming_up()
            and _warmup_uses_cute_dsl(
                "qsa_block_topk_stream",
                "cute_dsl_qwen4_exp_qsa_block_topk",
                override=override,
                solution=solution,
            )
        ):
            from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
                _warmup_qsa_stream_topk,
            )

            _warmup_qsa_stream_topk(
                query,
                key_cache,
                page_table,
                request_indices,
                complete_blocks,
                page_size=page_size,
                block_topk=block_topk,
                max_partial_bytes=max_partial_bytes,
                enable_pdl=enable_pdl,
            )

    if path == "logits":
        scores = qsa_block_scores(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            queries_per_request=queries_per_request,
            enable_pdl=enable_pdl,
            solution=solution,
            override=override,
        )
        return qsa_block_topk_select(
            scores,
            block_topk,
            lengths=complete_blocks,
            enable_pdl=enable_pdl,
            solution=solution,
            override=override,
        )
    return qsa_block_topk_stream(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
        enable_pdl=enable_pdl,
        solution=solution,
        override=override,
        _allow_native_prefill=allow_native_prefill,
    )


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.qsa.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.flashinfer  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.flashinfer_prims  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.flashinfer_sparse  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.qsa.ppu  # noqa: E402,F401

# isort: on


__all__ = [
    "qsa_bf16_kv_scratch",
    "qsa_bf16_scratch_pages",
    "qsa_block_prefill_if_supported",
    "qsa_block_scores",
    "qsa_block_topk_select",
    "qsa_block_topk_stream",
    "qsa_query_dtype",
    "qsa_prefill_reads_fp8_cache",
    "qsa_sparse_attention",
    "resolve_ppu_qsa_backend",
    "QSASparseMetadata",
    "QSATopKAutoPlan",
    "QSAWorkspace",
    "qwen4_exp_qsa_block_topk",
    "qwen4_exp_qsa_block_topk_auto_plan",
    "qwen4_exp_qsa_block_topk_check_plan",
]
