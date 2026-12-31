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

"""Fuse QSA query preparation with per-branch compression on PPU."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _compress_tree_keys(
    token_k,
    query,
    query_norm_weight,
    query_output,
    logical_positions,
    request_indices,
    recent_locs,
    raw_cache,
    position_values,
    position_cache,
    norm_weight,
    cos_sin_cache,
    qsa_locs,
    staged_k,
    staged_positions,
    staged_logical,
    staged_recent,
    head_dim,
    rotary_dim,
    norm_epsilon,
    query_norm_epsilon,
    stage_verify_start,
    tree_path,
    tree_prefix,
    tree_self,
    tree_raw,
    tree_rope,
    tree_compressed,
    tree_raw_row,
    tree_raw_dim,
    tree_rope_row,
    tree_rope_axis,
    recent_page_size,
    section0,
    section1,
    section2,
    stride_k_n,
    stride_k_d,
    stride_q_n,
    stride_q_d,
    stride_qo_n,
    stride_qo_h,
    stride_raw_p,
    stride_raw_s,
    stride_raw_d,
    stride_pv_n,
    stride_pv_a,
    stride_pc_p,
    stride_cs_n,
    TREE_WIDTH: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    STAGE_VERIFY: tl.constexpr,
    HAS_SECTIONS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    half = rotary_dim // 2
    half_offsets = tl.arange(0, BLOCK_HALF)
    half_mask = half_offsets < half
    second_offsets = half + half_offsets
    dim_offsets = tl.arange(0, BLOCK_D)
    pass_mask = (dim_offsets >= rotary_dim) & (dim_offsets < head_dim)

    # The second program normalizes and rotates Q independently of the key path.
    if NUM_QUERY_HEADS > 0 and tl.program_id(1) == 1:
        query_axes = tl.arange(0, 4)
        query_axis_mask = query_axes < 3
        query_positions = tl.load(
            position_values + row * stride_pv_n + query_axes * stride_pv_a,
            mask=query_axis_mask,
            other=0,
        )
        query_p0 = tl.sum(tl.where(query_axes == 0, query_positions, 0))
        query_p1 = tl.sum(tl.where(query_axes == 1, query_positions, 0))
        query_p2 = tl.sum(tl.where(query_axes == 2, query_positions, 0))
        if HAS_SECTIONS:
            if INTERLEAVED:
                query_axis = tl.where(
                    (half_offsets % 3 == 1) & (half_offsets < 3 * section1),
                    1,
                    tl.where(
                        (half_offsets % 3 == 2) & (half_offsets < 3 * section2),
                        2,
                        0,
                    ),
                )
            else:
                query_axis = tl.where(
                    half_offsets < section0,
                    0,
                    tl.where(half_offsets < section0 + section1, 1, 2),
                )
            query_selected_positions = tl.where(
                query_axis == 0,
                query_p0,
                tl.where(query_axis == 1, query_p1, query_p2),
            )
        else:
            query_selected_positions = tl.where(half_mask, query_p0, 0)
        query_cos = tl.load(
            cos_sin_cache + query_selected_positions * stride_cs_n + half_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)
        query_sin = tl.load(
            cos_sin_cache
            + query_selected_positions * stride_cs_n
            + half
            + half_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)
        query_weight_first = tl.load(
            query_norm_weight + half_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)
        query_weight_second = tl.load(
            query_norm_weight + second_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)
        query_weight_pass = tl.load(
            query_norm_weight + dim_offsets,
            mask=pass_mask,
            other=0.0,
        ).to(tl.float32)
        for head in tl.static_range(NUM_QUERY_HEADS):
            query_head = query + row * stride_q_n + head * head_dim * stride_q_d
            query_first = tl.load(
                query_head + half_offsets * stride_q_d,
                mask=half_mask,
                other=0.0,
            ).to(tl.float32)
            query_second = tl.load(
                query_head + second_offsets * stride_q_d,
                mask=half_mask,
                other=0.0,
            ).to(tl.float32)
            query_pass = tl.load(
                query_head + dim_offsets * stride_q_d,
                mask=pass_mask,
                other=0.0,
            ).to(tl.float32)
            query_squares = (
                tl.sum(query_first * query_first, axis=0)
                + tl.sum(query_second * query_second, axis=0)
                + tl.sum(query_pass * query_pass, axis=0)
            )
            query_scale = 1.0 / tl.sqrt(query_squares / head_dim + query_norm_epsilon)
            query_norm_first = query_first * query_scale * query_weight_first
            query_norm_second = query_second * query_scale * query_weight_second
            query_rotated_first = (
                query_norm_first * query_cos - query_norm_second * query_sin
            )
            query_rotated_second = (
                query_norm_second * query_cos + query_norm_first * query_sin
            )
            query_out = query_output + row * stride_qo_n + head * stride_qo_h
            query_out_dtype = query_output.dtype.element_ty
            tl.store(
                query_out + half_offsets,
                query_rotated_first.to(query_out_dtype),
                mask=half_mask,
            )
            tl.store(
                query_out + second_offsets,
                query_rotated_second.to(query_out_dtype),
                mask=half_mask,
            )
            tl.store(
                query_out + dim_offsets,
                (query_pass * query_scale * query_weight_pass).to(query_out_dtype),
                mask=pass_mask,
            )

        return

    position = tl.load(logical_positions + row).to(tl.int64)
    request = tl.load(request_indices + row).to(tl.int64)
    recent_loc = tl.load(recent_locs + row).to(tl.int64)
    axes = tl.arange(0, 4)
    axis_mask = axes < 3
    if STAGE_VERIFY and row >= stage_verify_start:
        staged_row = row - stage_verify_start
        values = tl.load(
            token_k + row * stride_k_n + dim_offsets * stride_k_d,
            mask=dim_offsets < head_dim,
            other=0.0,
        )
        positions = tl.load(
            position_values + row * stride_pv_n + axes * stride_pv_a,
            mask=axis_mask,
            other=0,
        )
        tl.store(
            staged_k + staged_row * head_dim + dim_offsets,
            values,
            mask=dim_offsets < head_dim,
        )
        tl.store(staged_positions + staged_row * 3 + axes, positions, mask=axis_mask)
        tl.store(staged_logical + staged_row, position)
        tl.store(staged_recent + staged_row, recent_loc)

    qsa_loc = tl.load(qsa_locs + row).to(tl.int64)
    boundary = ((position + 1) % COMPRESS_RATIO == 0) & (qsa_loc > 0) & (recent_loc > 0)
    # Inactive lanes have no ancestry. Only completed groups own a boundary key.
    if not boundary:
        return

    page = recent_loc // recent_page_size
    prefix = tl.load(tree_prefix + request)
    acc_first = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    acc_second = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    acc_pass = tl.zeros((BLOCK_D,), dtype=tl.float32)
    # Read the committed prefix from the raw ring and the suffix from this path.
    # Physical sibling rows are not consecutive logical tokens.
    for member in tl.static_range(COMPRESS_RATIO):
        expected = position - (COMPRESS_RATIO - 1 - member)
        depth = expected - prefix
        from_tree = depth >= 0
        node = tl.load(tree_path + row * TREE_WIDTH + depth, mask=from_tree, other=0)
        branch = tree_raw + (request * TREE_WIDTH + node) * tree_raw_row
        cached = (
            raw_cache + page * stride_raw_p + (expected % COMPRESS_RATIO) * stride_raw_s
        )
        acc_first += tl.load(
            branch + half_offsets * tree_raw_dim, mask=half_mask & from_tree, other=0.0
        ).to(tl.float32)
        acc_first += tl.load(
            cached + half_offsets * stride_raw_d,
            mask=half_mask & (not from_tree),
            other=0.0,
        ).to(tl.float32)
        acc_second += tl.load(
            branch + second_offsets * tree_raw_dim,
            mask=half_mask & from_tree,
            other=0.0,
        ).to(tl.float32)
        acc_second += tl.load(
            cached + second_offsets * stride_raw_d,
            mask=half_mask & (not from_tree),
            other=0.0,
        ).to(tl.float32)
        acc_pass += tl.load(
            branch + dim_offsets * tree_raw_dim, mask=pass_mask & from_tree, other=0.0
        ).to(tl.float32)
        acc_pass += tl.load(
            cached + dim_offsets * stride_raw_d,
            mask=pass_mask & (not from_tree),
            other=0.0,
        ).to(tl.float32)
    pooled_first = acc_first / COMPRESS_RATIO
    pooled_second = acc_second / COMPRESS_RATIO
    pooled_pass = acc_pass / COMPRESS_RATIO

    # Gemma RMSNorm on the pooled key (weight already holds 1 + gamma).
    squares = (
        tl.sum(pooled_first * pooled_first, axis=0)
        + tl.sum(pooled_second * pooled_second, axis=0)
        + tl.sum(pooled_pass * pooled_pass, axis=0)
    )
    scale = 1.0 / tl.sqrt(squares / head_dim + norm_epsilon)
    weight_first = tl.load(norm_weight + half_offsets, mask=half_mask, other=0.0).to(
        tl.float32
    )
    weight_second = tl.load(norm_weight + second_offsets, mask=half_mask, other=0.0).to(
        tl.float32
    )
    weight_pass = tl.load(norm_weight + dim_offsets, mask=pass_mask, other=0.0).to(
        tl.float32
    )
    norm_first = pooled_first * scale * weight_first
    norm_second = pooled_second * scale * weight_second
    norm_pass = pooled_pass * scale * weight_pass

    # RoPE uses the group's first token, which may precede the tree frontier.
    head_depth = position - (COMPRESS_RATIO - 1) - prefix
    from_tree_head = head_depth >= 0
    head_node = tl.load(
        tree_path + row * TREE_WIDTH + head_depth, mask=from_tree_head, other=0
    )
    head_rope = tree_rope + (request * TREE_WIDTH + head_node) * tree_rope_row
    first_positions = tl.load(
        head_rope + axes * tree_rope_axis, mask=axis_mask & from_tree_head, other=0
    ) + tl.load(
        position_cache + page * stride_pc_p + axes,
        mask=axis_mask & (not from_tree_head),
        other=0,
    )
    p0 = tl.sum(tl.where(axes == 0, first_positions, 0))
    p1 = tl.sum(tl.where(axes == 1, first_positions, 0))
    p2 = tl.sum(tl.where(axes == 2, first_positions, 0))

    # Neox-style rotation with optional multimodal section selection.
    if HAS_SECTIONS:
        if INTERLEAVED:
            axis = tl.where(
                (half_offsets % 3 == 1) & (half_offsets < 3 * section1),
                1,
                tl.where((half_offsets % 3 == 2) & (half_offsets < 3 * section2), 2, 0),
            )
        else:
            axis = tl.where(
                half_offsets < section0,
                0,
                tl.where(half_offsets < section0 + section1, 1, 2),
            )
        selected_positions = tl.where(axis == 0, p0, tl.where(axis == 1, p1, p2))
    else:
        selected_positions = tl.where(half_mask, p0, 0)
    cos = tl.load(
        cos_sin_cache + selected_positions * stride_cs_n + half_offsets,
        mask=half_mask,
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache + selected_positions * stride_cs_n + half + half_offsets,
        mask=half_mask,
        other=0.0,
    ).to(tl.float32)
    rotated_first = norm_first * cos - norm_second * sin
    rotated_second = norm_second * cos + norm_first * sin

    target = (
        tree_compressed + (request * TREE_WIDTH + tl.load(tree_self + row)) * head_dim
    )
    dtype = tree_compressed.dtype.element_ty
    tl.store(target + half_offsets, rotated_first.to(dtype), mask=half_mask)
    tl.store(target + second_offsets, rotated_second.to(dtype), mask=half_mask)
    tl.store(target + dim_offsets, norm_pass.to(dtype), mask=pass_mask)


def compress_tree_keys(
    token_k,
    logical_positions,
    request_indices,
    recent_locs,
    raw_cache,
    position_values,
    position_cache,
    norm_weight,
    norm_epsilon,
    cos_sin_cache,
    qsa_locs,
    recent_page_size,
    compress_ratio,
    *,
    tree,
    tree_raw,
    tree_rope,
    boundary_keys,
    stage_verify_buffers,
    query=None,
    query_norm_weight=None,
    query_norm_epsilon=None,
    num_query_heads=0,
    sections=None,
    interleaved=False,
):
    """Write branch-local keys only. Accepted rows are committed after verification."""
    rows = logical_positions.numel()
    head_dim = token_k.shape[-1]
    rotary_dim = cos_sin_cache.shape[-1]
    if rotary_dim % 2 or rotary_dim > head_dim:
        raise ValueError("Invalid QSA rotary dimension")
    if query is not None:
        if query.shape != (
            rows,
            num_query_heads * head_dim,
        ) or query_norm_weight.shape != (head_dim,):
            raise ValueError("QSA tree query has invalid shapes")
        query_output = torch.empty(
            (rows, num_query_heads, head_dim),
            dtype=(
                boundary_keys.dtype
                if boundary_keys.dtype == torch.float8_e4m3fn
                else query.dtype
            ),
            device=query.device,
        )
    else:
        query = query_output = token_k
        query_norm_weight = norm_weight
        query_norm_epsilon = 0.0
        num_query_heads = 0
    if not rows:
        return query_output if num_query_heads else None
    staged_rows = 0
    if stage_verify_buffers is not None:
        staged_k, staged_positions, staged_logical, staged_recent = stage_verify_buffers
        staged_rows = staged_logical.numel()
        if staged_rows > rows:
            raise ValueError("QSA verify staging has more rows than its sources")
        for staged, source, width in zip(
            stage_verify_buffers,
            (token_k, position_values, logical_positions, recent_locs),
            (head_dim, 3, 1, 1),
            strict=True,
        ):
            if (
                staged.numel() != staged_rows * width
                or not staged.is_contiguous()
                or staged.dtype != source.dtype
            ):
                raise ValueError("QSA tree verify staging has invalid layout or dtype")
    else:
        staged_k, staged_positions, staged_logical, staged_recent = (
            token_k,
            position_values,
            logical_positions,
            recent_locs,
        )
    _compress_tree_keys[(rows, 2 if num_query_heads else 1)](
        token_k,
        query,
        query_norm_weight,
        query_output,
        logical_positions,
        request_indices,
        recent_locs,
        raw_cache,
        position_values,
        position_cache,
        norm_weight,
        cos_sin_cache,
        qsa_locs,
        staged_k,
        staged_positions,
        staged_logical,
        staged_recent,
        head_dim,
        rotary_dim,
        float(norm_epsilon),
        float(query_norm_epsilon),
        rows - staged_rows,
        tree.path,
        tree.prefix,
        tree.self_slots,
        tree_raw,
        tree_rope,
        boundary_keys,
        tree_raw.stride(0),
        tree_raw.stride(-1),
        tree_rope.stride(0),
        tree_rope.stride(-1),
        recent_page_size,
        *(sections if sections is not None else (0, 0, 0)),
        token_k.stride(0),
        token_k.stride(-1),
        query.stride(0),
        query.stride(-1),
        query_output.stride(0),
        query_output.stride(1),
        raw_cache.stride(0),
        raw_cache.stride(1),
        raw_cache.stride(-1),
        position_values.stride(0),
        position_values.stride(1),
        position_cache.stride(0),
        cos_sin_cache.stride(0),
        TREE_WIDTH=tree.width,
        COMPRESS_RATIO=compress_ratio,
        NUM_QUERY_HEADS=num_query_heads,
        STAGE_VERIFY=stage_verify_buffers is not None,
        HAS_SECTIONS=sections is not None,
        INTERLEAVED=interleaved,
        BLOCK_HALF=triton.next_power_of_2(max(rotary_dim // 2, 1)),
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return query_output if num_query_heads else None
