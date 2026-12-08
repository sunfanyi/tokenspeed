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


"""Unit-scale FP8 Q from the production PPU attention prologue."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    HeadNorm,
    QueryRounding,
    RopeStyle,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_query_dtype,
    qsa_sparse_attention,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu, reason="T-HEAD PPU required"
)


@pytest.mark.parametrize("rotary_dim", [0, 64, 256])
def test_fp8_query_matches_separate_cast(rotary_dim):
    torch.manual_seed(2917)
    rows, dim = 67, 256
    q, k, v = (
        torch.randn(rows, h * dim, device="cuda", dtype=torch.bfloat16)
        for h in (4, 2, 2)
    )
    slots = torch.randperm(rows, device=q.device)
    # Cover exact E4M3 halfway cases, signed zero, underflow and overflow too.
    values = torch.tensor(
        [0.0, -0.0, 1.0625, 1.1875, 0.0009765625, 448.0, 464.0, 480.0, -480.0],
        device=q.device,
        dtype=q.dtype,
    )
    q[0, : values.numel()] = values
    weights = torch.randn(dim, device=q.device, dtype=q.dtype)
    norm = HeadNorm(weights, weights, 0.0, 1e-6, False) if rotary_dim else None
    rotary = None
    if rotary_dim:
        angles = torch.randn(rows, rotary_dim // 2, device=q.device)
        rotary = Rotary(
            torch.cat((angles.cos(), angles.sin()), dim=1), slots, RopeStyle.NEOX, None
        )

    def produce(query_format, row_ids=None):
        cache = [
            torch.empty(rows, 2, dim, device=q.device, dtype=torch.float8_e4m3fn)
            for _ in range(2)
        ]
        out = gqa_prologue(
            q if row_ids is None else q.index_select(0, row_ids),
            k,
            v,
            norm=norm,
            rotary=rotary,
            cache=HeadKVCache(*cache, None, slots),
            query_dtype=query_format,
            query_row_ids=row_ids,
            return_kv=True,
            solution=None,
            override=None,
        )
        return (out.q, out.k, out.v, *(x.view(torch.uint8) for x in cache))

    control, fused = produce(q.dtype), produce(QueryRounding.BF16_THEN_E4M3)
    assert fused[0].dtype is torch.float8_e4m3fn
    assert torch.equal(
        fused[0].view(torch.uint8), control[0].to(fused[0].dtype).view(torch.uint8)
    )
    for a, b in zip(fused[1:], control[1:], strict=True):
        assert torch.equal(a, b)

    # A shard can own disjoint rows or no queries, but still writes every KV slot.
    for owned in ([0, 2, 41, 65, 66], []):
        ids = torch.tensor(owned, device=q.device, dtype=torch.int64)
        local = produce(QueryRounding.BF16_THEN_E4M3, ids)
        assert torch.equal(local[0].view(torch.uint8), fused[0].view(torch.uint8)[ids])
        for a, b in zip(local[1:], fused[1:], strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("rows,width", [(0, 8), (2, 0), (3, 19)])
def test_sail_accepts_prequantized_q(rows, width):
    torch.manual_seed(997)
    q = torch.randn((rows, 4, 256), device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.randn((64, 2, 256), device="cuda").to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    slots = torch.randint(1, 64, (rows, width), device=q.device, dtype=torch.int32)

    def attention(query):
        return qsa_sparse_attention(
            query,
            k,
            v,
            slots,
            scale=256**-0.5,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            q_scale=1.0 if query.dtype == torch.float8_e4m3fn else None,
            k_scale=1.0,
            v_scale=1.0,
            override="ppu_flash_attention_qsa_fp8",
            solution=None,
            sparse_metadata=None,
        )

    output = attention(q.to(k.dtype))
    assert output.dtype is torch.bfloat16
    assert torch.equal(output, attention(q))


@pytest.mark.parametrize("warming", [False, True])
@pytest.mark.parametrize(
    "query_width,narrow", [(None, False), (1, False), (4, False), (1, True)]
)
@pytest.mark.parametrize(
    "dim,solution,override,producer,stored",
    [
        (256, None, None, None, torch.float8_e4m3fn),
        (64, None, None, None, torch.bfloat16),
        (256, "triton", None, None, torch.bfloat16),
        (256, None, "triton_qsa_sparse_attention", None, torch.bfloat16),
        (256, None, None, "triton", torch.float8_e4m3fn),
    ],
)
def test_producer_preserves_the_selected_readers_input(
    dim, solution, override, producer, stored, warming, query_width, narrow
):
    rows, heads, kv_heads = 8, 4, 2
    torch.manual_seed(1127)
    q, k, v = [
        torch.randn(rows, num_heads * dim, device="cuda", dtype=torch.bfloat16)
        for num_heads in (heads, kv_heads, kv_heads)
    ]
    keys, values = [
        torch.randn(64, kv_heads, dim, device=q.device).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    target = HeadKVCache(keys, values, None, torch.arange(2, 2 + rows, device=q.device))
    slots = torch.randint(1, 64, (rows, 11), device=q.device, dtype=torch.int32)
    # The first draft step writes the full verify span, then gathers accepted rows.
    gather = torch.tensor([3, 7], device=q.device) if narrow else None
    with kernel_warmup(enabled=warming):
        wanted = qsa_query_dtype(
            q.dtype,
            heads,
            dim,
            keys,
            values,
            is_decode=query_width is not None,
            solution=solution,
            override=override,
        )

        def attend(query_dtype):
            result = gqa_prologue(
                q,
                k,
                v,
                norm=None,
                rotary=None,
                cache=target,
                query_dtype=query_dtype,
                return_kv=query_width is None,
                solution=producer,
                override=None,
            )
            query = result.q.reshape(rows, heads, dim)
            selected = slots
            if gather is not None:
                query = query.index_select(0, gather)
                selected = slots.index_select(0, gather)
            return query.dtype, qsa_sparse_attention(
                query,
                keys,
                values,
                selected,
                scale=dim**-0.5,
                max_seqlen_q=query_width,
                metadata_capacity_rows=None,
                q_scale=1.0 if query.dtype == torch.float8_e4m3fn else None,
                k_scale=1.0,
                v_scale=1.0,
                override=override,
                solution=solution,
                sparse_metadata=None,
            )

        query_dtype, actual = attend(wanted)
        _, expected = attend(torch.bfloat16)
        if query_width is not None and not warming:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                query_dtype, actual = attend(wanted)
            q.mul_(0.5)
            if gather is not None:
                gather.copy_(torch.tensor([1, 4], device=q.device))
            graph.replay()
            _, expected = attend(torch.bfloat16)
    assert query_dtype is stored
    assert actual.dtype is expected.dtype is torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_ppu_prefill_preserves_explicit_producer_and_reader_errors():
    q = torch.zeros(2, 256, device="cuda", dtype=torch.bfloat16)
    fp8 = q.to(torch.float8_e4m3fn)[:, None]
    target = HeadKVCache(
        fp8.clone(), fp8.clone(), None, torch.arange(2, device=q.device)
    )
    for dtype in (q.dtype, QueryRounding.PREFER_BF16_THEN_E4M3):
        with pytest.raises(NoKernelFoundError, match="solution 'composite'"):
            gqa_prologue(
                q,
                q,
                q,
                norm=None,
                rotary=None,
                cache=target,
                query_dtype=dtype,
                return_kv=True,
                solution="composite",
                override=None,
            )
    with pytest.raises(NoKernelFoundError, match="q_scale"):
        qsa_sparse_attention(
            fp8,
            target.k_cache,
            target.v_cache,
            torch.ones((2, 1), dtype=torch.int32, device=q.device),
            scale=256**-0.5,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            q_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
            solution=None,
            override="triton_qsa_sparse_attention",
            sparse_metadata=None,
        )


def test_prefill_misaligned_cache_preserves_bf16_query():
    # Slice within the last axis so the first head starts on an unaligned byte.
    cache = torch.empty((3, 2, 257), dtype=torch.float8_e4m3fn, device="cuda")[:, :, 1:]
    wanted = qsa_query_dtype(
        torch.bfloat16,
        4,
        256,
        cache,
        cache,
        is_decode=False,
        solution=None,
        override=None,
    )
    assert wanted is torch.bfloat16
