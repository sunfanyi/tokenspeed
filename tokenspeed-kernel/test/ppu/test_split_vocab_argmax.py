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

import sys
from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.sampling import argmax, try_project_bf16_max
from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (
    vocab_parallel_argmax_keys,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_no_triton_compile

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.sampling.argmax import (
        _argmax_merge_kernel,
        _argmax_tiles_kernel,
        _merge_head_keys,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize("width", [37, 8192, 8193, 4096 * 256 + 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_split_argmax_strides_ties_and_invalid_rows(device, width, dtype):
    storage = torch.full((4, 2 * width), -torch.inf, device=device, dtype=dtype)
    logits = storage[:, ::2]
    logits[0].fill_(torch.nan)
    logits[1, 0] = torch.nan
    logits[2, 1] = logits[2, -1] = torch.inf
    logits[3, -1] = 2
    indices = torch.full((8,), 99, device=device, dtype=torch.int32)
    result = argmax(logits, out=indices[::2], solution="triton")
    expected = torch.tensor([-1, 1, 1, width - 1], device=device, dtype=torch.int32)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(indices[1::2], torch.full_like(expected, 99))


def test_split_argmax_large_row_offset_and_reused_launch(device):
    width = 8193
    logits = torch.empty_strided(
        (4, width), ((1 << 30) + 16, 1), dtype=torch.float16, device=device
    )
    logits.fill_(0)
    logits[:, -1] = 1
    expected = torch.full((4,), width - 1, device=device, dtype=torch.int64)
    torch.testing.assert_close(argmax(logits[:3], solution="triton"), expected[:3])
    with assert_no_triton_compile(_argmax_tiles_kernel, _argmax_merge_kernel):
        torch.testing.assert_close(argmax(logits, solution="triton"), expected)


@pytest.mark.parametrize(
    "m,n,k", [(1, 64, 64), (3, 320, 128), (257, 512, 256), (9, 258, 128)]
)
def test_project_ties_and_dp_ownership(device, m, n, k):
    x = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
    weight = x.new_zeros((n, k))
    x[:, :2] = 1
    x[1::3, 0] = -1
    x[2::3].zero_()
    weight[:, 0] = -1
    weight[1, 0] = weight[-1, 0] = 1
    # Distinct FP32 values that round to the same maximum in BF16.
    weight[-1, 1] = 1 / 1024
    offset = n * 3
    for sample in ("tie", "one_nan", "all_nan"):
        if sample == "one_nan":
            weight[0, 0] = torch.nan
        if sample == "all_nan":
            weight[:, 0] = torch.nan
        logits = x @ weight.T
        expected = x.new_empty((m,), dtype=torch.int64)
        vocab_parallel_argmax_keys(logits, vocab_offset=offset, out=expected)
        for first, count in [(0, m), (1, m - 1), (m, 0)]:
            result = try_project_bf16_max(
                x, weight, vocab_offset=offset, first=first, rows=count
            )
            assert result is not None
            local, keys = result
            torch.testing.assert_close(
                local, logits[first : first + count], rtol=0, atol=0, equal_nan=True
            )
            assert torch.equal(keys, expected)
            if sample == "tie":
                assert 0xFFFFFFFF - (keys[0].item() & 0xFFFFFFFF) == offset + 1
            if sample == "all_nan":
                assert (keys == -(2**63)).all().item()


@pytest.mark.parametrize("width", [30, 96, 258, 15520])
def test_project_negative_tail_winner(device, width):
    # A zero from an out-of-bounds column would beat every valid logit.
    x = torch.ones((3, 64), dtype=torch.bfloat16, device=device)
    weight = x.new_full((width, 64), -2)
    weight[-1].fill_(-1)
    offset = width * 3
    local, keys = try_project_bf16_max(x, weight, vocab_offset=offset, first=1, rows=2)
    ref = x @ weight.T
    expected = torch.empty_like(keys)
    vocab_parallel_argmax_keys(ref, vocab_offset=offset, out=expected)
    assert torch.equal(local, ref[1:])
    assert torch.equal(keys, expected)


@pytest.mark.parametrize(
    "m,n,k", [(127, 258, 128), (128, 124160, 2048), (129, 318, 128)]
)
def test_project_graph_replay_at_tile_boundary(device, m, n, k):
    # Keep all FP32 partial sums exact regardless of GEMM reduction order.
    def matrix(rows):
        return torch.randint(
            -3, 4, (rows, k), dtype=torch.int32, device=device
        ).bfloat16()

    x, weight = matrix(m), matrix(n)
    weight[-1].fill_(4)
    offset = n * 3
    first, count = m - 16, 16

    def run():
        return try_project_bf16_max(
            x, weight, vocab_offset=offset, first=first, rows=count
        )

    assert run() is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        local, keys = run()
    for _ in range(2):
        x.copy_(matrix(m))
        # Force a last-column win on a remote row and the last local row.
        x[0].fill_(1)
        x[-1].fill_(1)
        graph.replay()
        logits = x @ weight.T
        expected = torch.empty(m, dtype=torch.int64, device=device)
        vocab_parallel_argmax_keys(logits, vocab_offset=offset, out=expected)
        assert local.dtype == torch.bfloat16 and keys.dtype == torch.int64
        assert torch.equal(
            local.cpu().view(torch.int16), logits[first:].cpu().view(torch.int16)
        )
        assert torch.equal(keys, expected)
        for row in (0, m - 1):
            assert 0xFFFFFFFF - (keys[row].item() & 0xFFFFFFFF) == offset + n - 1


def test_project_launch_reuse_and_alignment(device):
    x = torch.randn((258, 128), device=device, dtype=torch.bfloat16)
    w = torch.randn((318, 128), device=device, dtype=torch.bfloat16)

    def run(t, weight):
        return try_project_bf16_max(t, weight, vocab_offset=0, first=1, rows=len(t) - 1)

    assert run(x[:127], w) is not None
    with assert_no_triton_compile(_merge_head_keys):
        assert run(x, w) is not None
    assert run(x, w[:-1]) is None
    assert run(x[:, :-1].contiguous(), w[:, :-1].contiguous()) is None


def test_merge_greedy_keys_large_tile_offset(device):
    # Launch a single row. The third tile starts beyond 2**31 int32 elements.
    rows = (1 << 30) + 16
    partial = torch.empty(2 * rows + 1, device=device, dtype=torch.int32)
    partial[0] = 0x3F80FFFF
    partial[rows] = 0x4000FFFF
    partial[2 * rows] = 0x4040FFFA
    output = partial.new_empty(1, dtype=torch.int64)
    offset = 320
    _merge_head_keys[(1,)](partial, output, rows, 3, offset, 4, num_warps=1)
    token = offset + 2 * 64 + 5
    assert output.item() == (0x40400000 << 32) | (0xFFFFFFFF - token)


@pytest.mark.parametrize("missing", ["arch", "hgcc", "bf16", "actlize"])
def test_projection_requires_native_support(device, tmp_path, monkeypatch, missing):
    from tokenspeed_kernel._optional import has_hgcc
    from tokenspeed_kernel_ppu.ops.sampling.argmax import _head_library

    x = torch.ones((64, 64), dtype=torch.bfloat16, device=device)
    if missing == "arch":
        older = replace(current_platform(), arch_version=ArchVersion(1, 4))
        monkeypatch.setattr(
            "tokenspeed_kernel.ops.sampling.current_platform", lambda: older
        )
    elif missing == "hgcc":
        monkeypatch.setenv("PATH", str(tmp_path))
    else:
        # An importable package can ship the runtime without the BF16 SDK.
        package = tmp_path / "deep_gemm"
        other = (
            "actlize_v1.0.0/cutlass/bfloat16.h"
            if missing == "bf16"
            else "deep_gemm/impls/bf16_gemm_cute_free.cuh"
        )
        header = package / "include" / other
        header.parent.mkdir(parents=True)
        header.touch()
        (package / "__init__.py").touch()
        monkeypatch.delitem(sys.modules, "deep_gemm", raising=False)
        monkeypatch.syspath_prepend(str(tmp_path))
    has_hgcc.cache_clear()
    _head_library.cache_clear()
    try:
        assert try_project_bf16_max(x, x, vocab_offset=0, first=0, rows=64) is None
    finally:
        has_hgcc.cache_clear()
        _head_library.cache_clear()
