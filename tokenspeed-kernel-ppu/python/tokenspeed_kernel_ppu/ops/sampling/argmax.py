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

"""Greedy sampling from split logits or a sharded BF16 projection on PPU."""

import ctypes
import importlib.metadata
import importlib.util
from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel_ppu._native import compile_hgcc
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _argmax_tiles_kernel(
    logits,
    tile_values,
    indices,
    columns,
    row_stride,
    col_stride,
    splits,
    index_stride,
    BLOCK: tl.constexpr,
    PARTIAL: tl.constexpr,
    REPEAT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    base = logits + row * row_stride
    lane = tl.arange(0, BLOCK)
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    picked = tl.full((BLOCK,), columns, index_type)
    # Capping the number of splits bounds the temporary storage for large vocabularies.
    passes = tl.cdiv(tl.cdiv(columns, BLOCK) - split, splits) if REPEAT else 1
    for turn in range(passes):
        tile = split + turn * splits
        column = tile.to(index_type) * BLOCK + lane
        value = tl.load(
            base + column.to(tl.int64) * col_stride,
            mask=column < columns,
            other=-float("inf"),
        ).to(tl.float32)
        valid = (column < columns) & (value == value)
        take = valid & ((value > best) | ((value == best) & (column < picked)))
        picked = tl.where(take, column, picked)
        best = tl.where(take, value, best)
    maximum = tl.max(best, axis=0)
    token = tl.min(tl.where(best == maximum, picked, columns), axis=0)
    if PARTIAL:
        offset = row * splits + split
        tl.store(tile_values + offset, maximum)
        tl.store(indices + offset, token)
    else:
        tl.store(indices + row * index_stride, tl.where(token == columns, -1, token))


@triton.jit
def _argmax_merge_kernel(
    tile_values, tile_indices, out, splits, columns, out_stride, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offset = row * splits + lane
    values = tl.load(tile_values + offset, mask=lane < splits, other=-float("inf"))
    indices = tl.load(tile_indices + offset, mask=lane < splits, other=columns)
    maximum = tl.max(values, axis=0)
    token = tl.min(tl.where(values == maximum, indices, columns), axis=0)
    tl.store(out + row * out_stride, tl.where(token == columns, -1, token))


def split_vocab_argmax(
    logits: torch.Tensor, *, out: torch.Tensor | None
) -> torch.Tensor:
    """Return the first maximum index per logits row, or -1 for all-NaN rows."""
    rows, columns = logits.shape
    if out is not None and rows > 1 and out.stride(0) == 0:
        raise ValueError("out must store an independent index for each row")
    if columns == 0:
        raise IndexError("argmax requires a nonempty vocabulary")
    if out is None:
        out = logits.new_empty(rows, dtype=torch.int64)
    wide_index = columns > torch.iinfo(torch.int32).max
    if wide_index and out.dtype == torch.int32:
        raise ValueError("this vocabulary requires int64 output indices")
    # A single row tile avoids scratch for narrow vocabularies. Wider rows share
    # their bandwidth across CTAs, including single-request graph replay.
    block = triton.next_power_of_2(columns) if columns <= 8192 else 4096
    tiles = triton.cdiv(columns, block)
    splits = min(tiles, 256)
    partial = splits > 1
    if partial:
        values = logits.new_empty((rows, splits), dtype=torch.float32)
        indices = logits.new_empty(
            (rows, splits), dtype=torch.int64 if wide_index else torch.int32
        )
    else:
        values = indices = out
    _argmax_tiles_kernel[(rows, splits)](
        logits,
        values,
        indices,
        columns,
        logits.stride(0),
        logits.stride(1),
        splits,
        out.stride(0),
        block,
        partial,
        tiles > splits,
        wide_index,
        num_warps=4,
    )
    if partial:
        _argmax_merge_kernel[(rows,)](
            values,
            indices,
            out,
            splits,
            columns,
            out.stride(0),
            triton.next_power_of_2(splits),
            num_warps=1,
        )
    return out


@triton.jit(do_not_specialize=["rows"])
def _merge_head_keys(partials, keys, rows, tiles, vocab_offset, PAD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, PAD)
    code = tl.load(
        partials + tile.to(tl.int64) * rows + row, mask=tile < tiles, other=-2147483648
    )
    # Convert signed BF16 magnitudes to the FP32 argmax key. For negative
    # values the key uses the bitwise complement instead of negation.
    ordered = (code & -65536) - tl.where((code < 0) & (code != -2147483648), 1, 0)
    index = tile.to(tl.int64) * 64 + (65535 - (code & 65535)) + vocab_offset
    key = (ordered.to(tl.int64) << 32) | (0xFFFFFFFF - index)
    key = tl.where(code == -2147483648, -0x7FFFFFFFFFFFFFFF - 1, key)
    tl.store(keys + row, tl.max(key, axis=0))


@cache
def _head_library():
    """Cache the native head or return None for runtime-only installations."""
    source = Path(__file__).with_name("head_max.cu")
    package = importlib.util.find_spec("deep_gemm")
    if package is None or package.origin is None:
        return None
    include = Path(package.origin).parent / "include"
    actlize = include / "actlize_v1.0.0"
    impls = include / "deep_gemm/impls"
    gemm = impls / "ppu0015_bf16_gemm_cute_free.cuh"
    if not gemm.is_file():
        gemm = impls / "bf16_gemm_cute_free.cuh"
    headers = (gemm, actlize / "cutlass/bfloat16.h")
    if not all(header.is_file() for header in headers):
        return None
    try:
        version = importlib.metadata.version("deep_gemm")
    except importlib.metadata.PackageNotFoundError:
        return None
    flags = [
        "-x",
        "hg",
        "-O3",
        "-std=c++17",
        "-arch=ppu_15",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-DNDEBUG",
        "-DUSE_CLANG",
        "-Xllvm",
        "-ppu-patch-fence-ppu=false",
        "-Xllvm",
        "-ppu-cg-to-kp1=true",
        "-Xllvm",
        "-ppu-fix-uninit=true",
        "-Xllvm",
        "-ppu-simt-branch=false",
        f"-I{include}",
        f"-I{actlize}",
        "-include",
        str(gemm),
        str(source),
    ]
    binary = compile_hgcc(
        source,
        "ppu_head_max_",
        flags=flags,
        headers=headers,
        version=version,
    )
    lib = ctypes.CDLL(str(binary))
    lib.run_head_max.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    )
    lib.run_head_max.restype = ctypes.c_int
    return lib


def try_project_bf16_max(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_offset: int,
    first: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return local logits and packed MAX keys for supported BF16 matrix layouts."""
    if x.ndim != 2 or weight.ndim != 2:
        return None
    m, k = x.shape
    n = weight.shape[0]
    # Each warp reduces 64 columns. Only its local index is packed in 16 bits.
    tiles = triton.cdiv(n, 64)
    if (
        not 0 < tiles <= tl.core.TRITON_MAX_TENSOR_NUMEL
        or n % 2
        or k < 64
        or k % 64
        or any(
            t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16
            for t in (x, weight)
        )
    ):
        return None
    if not x.is_cuda or x.device != weight.device or weight.shape[1] != k:
        raise ValueError("Expected compatible matrices on the same PPU")
    if not (
        0 <= first <= first + rows <= m
        and 0 <= vocab_offset < vocab_offset + n <= 0xFFFFFFFF
    ):
        raise ValueError("Invalid DP or vocabulary range")
    if max(m, k) > 2**31 - 512 or triton.cdiv(m, 256) * triton.cdiv(n, 256) >= 2**31:
        raise ValueError("Unsupported BF16 head dimensions")
    library = _head_library()
    if library is None:
        return None
    out = x.new_empty((rows, n))
    keys = x.new_empty((m,), dtype=torch.int64)
    if m:
        partial = x.new_empty((tiles, m), dtype=torch.int32)
        with torch.cuda.device(x.device):
            sms = torch.cuda.get_device_properties(x.device).multi_processor_count
            rc = library.run_head_max(
                x.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                partial.data_ptr(),
                m,
                n,
                k,
                first,
                rows,
                sms,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"BF16 head projection failed with HGGC code {rc}")
            _merge_head_keys[(m,)](
                partial,
                keys,
                m,
                tiles,
                vocab_offset,
                triton.next_power_of_2(tiles),
                num_warps=1,
            )
    return out, keys
