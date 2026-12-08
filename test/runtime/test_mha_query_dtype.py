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

"""The attention backend names the query format the GQA prologue produces."""

import os
import sys
from contextlib import nullcontext

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import HeadKVCache, QueryRounding
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import kernel_override

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.backends.paged.qsa import QSAAttnBackend
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.paged_attention import PagedAttention

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


def _backend(
    backend_type: type[MHAAttnBackend], kv_cache_dtype: torch.dtype, *, is_draft=False
):
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cpu",
        dtype=BF16,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_method="none",
        context_len=256,
        max_bs=4,
        max_resident_requests=4,
        speculative_num_draft_tokens=1,
        is_draft=is_draft,
        draft_block_decode=False,
        components=(spec,),
    )
    backend = backend_type(config, spec, kernel_page_size=16)
    if isinstance(backend, QSAAttnBackend):
        return Qwen4ExpBackend(config, backend, None, None)
    return backend


@pytest.mark.parametrize(
    "kv_cache_dtype,mode,expected",
    [
        # Decode reads the FP8 cache with FP8 queries.
        (FP8, ForwardMode.DECODE, FP8),
        # A fresh prefill attends the activation-dtype K/V rows.
        (FP8, ForwardMode.EXTEND, BF16),
        (FP8, ForwardMode.MIXED, BF16),
        (BF16, ForwardMode.DECODE, BF16),
    ],
)
def test_decode_over_an_fp8_cache_reads_fp8_queries(kv_cache_dtype, mode, expected):
    layer = PagedAttention(8, 64, 0.125, 2, 0, rotary_emb=None, qk_norm=None)
    assert (
        _backend(MHAAttnBackend, kv_cache_dtype).query_dtype(layer, mode, BF16)
        is expected
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize(
    "dim,reader",
    [(64, None), (256, None), (256, "triton"), (256, "triton_qsa_sparse_attention")],
)
def test_only_the_sail_sparse_reader_requests_fp8(dim, reader, is_draft):
    layer = PagedAttention(8, dim, dim**-0.5, 2, 0, rotary_emb=None, qk_norm=None)
    backend = _backend(QSAAttnBackend, FP8, is_draft=is_draft)
    cache = torch.empty(8, 2, dim, device="cuda", dtype=FP8)
    target = HeadKVCache(cache, cache, None, torch.arange(2, device=cache.device))
    override = (
        kernel_override("attention", "qsa_sparse_attention", reader)
        if reader is not None
        else nullcontext()
    )
    with override:
        expected = (
            QueryRounding.PREFER_BF16_THEN_E4M3
            if current_platform().is_ppu and dim == 256 and reader is None
            else BF16
        )
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED):
            assert (
                backend.query_dtype(layer, mode, BF16, sparse_cache=target) is expected
            )
            assert backend.query_dtype(layer, mode, BF16) is BF16
