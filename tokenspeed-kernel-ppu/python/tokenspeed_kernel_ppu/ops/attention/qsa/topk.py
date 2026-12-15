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

"""PPU block scoring and top-k selection for query-sparse attention."""

from __future__ import annotations

import logging
import subprocess
from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel_ppu._native import load_hgcc


@cache
def _load_fused_qsa_topk():
    source = Path(__file__).with_name("native") / "fused_qsa_topk.cu"
    return load_hgcc(source, "tokenspeed_qsa_topk_")


def select_blocks_into(
    logits: torch.Tensor, lengths: torch.Tensor, output: torch.Tensor
) -> None:
    """Write the top 512 block IDs per row, excluding blocks beyond each length."""
    rows, cols = logits.shape
    if lengths.shape != (rows,) or lengths.device != logits.device:
        raise ValueError(
            "QSA lengths must have one element per row on the score device"
        )
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA lengths must be int32 or int64")
    if cols > torch.iinfo(torch.int32).max:
        raise ValueError("QSA block IDs must fit in int32")
    if rows == 0 or cols == 0:
        output.fill_(-1)
        return
    with torch.cuda.device(logits.device):
        _load_fused_qsa_topk().fused_qsa_topk(logits, lengths, output)


# Each 256-key span contributes 16 samples. The fused scoring pass keeps
# complete FP32 candidates and logical IDs. The exact repair reuses those slots.
CANDIDATES = 4096


_prefill_modules = {}


def _build_prefill_topk(dtype):
    directory = Path(__file__).with_name("native")
    headers = tuple(sorted(directory.glob("qsa_*.cuh")))
    try:
        return load_hgcc(
            directory / "fused_qsa_prefill.cu",
            "tokenspeed_qsa_",
            headers,
            defines=("QSA_INDEX_FP8",) if dtype is torch.float8_e4m3fn else (),
        )
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        logging.getLogger(__name__).warning(
            "PPU QSA prefill build/load failed: %s", exc
        )
        return exc.with_traceback(None)


def load_prefill_topk(device, dtype, *, required: bool = True):
    """Load the dtype-specific scorer and selector before graph capture."""
    if dtype not in _prefill_modules:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                if required:
                    raise RuntimeError("Warm up PPU QSA prefill before graph capture")
                return None
        _prefill_modules[dtype] = _build_prefill_topk(dtype)
    module = _prefill_modules[dtype]
    if isinstance(module, Exception):
        if required:
            raise RuntimeError("Could not load PPU QSA prefill") from module
        return None
    return module


def _prefill_sample_count(cols: int) -> int:
    return ((cols + 255) // 256) * 16


def prefill_row_bytes(cols: int, capacity: int = CANDIDATES) -> int:
    """Return sampling and candidate scratch bytes per query row."""
    return _prefill_sample_count(cols) * 4 + capacity * 8 + 8


def fused_prefill_into(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    page_size: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
) -> None:
    """Score paged keys and write block IDs within the scratch budget."""
    rows = query.shape[0]
    # A single page-table row guarantees one owner. Each query keeps its frontier.
    if queries_per_request is None and table.shape[0] == 1:
        queries_per_request = rows
    cols = table.shape[1] * page_size
    # Use spare workspace to absorb heavier score tails without an extra row tile.
    capacity = (
        6144
        if rows * prefill_row_bytes(cols, 6144) <= max_partial_bytes
        else min(CANDIDATES, (max_partial_bytes - prefill_row_bytes(cols, 0)) // 8)
    )
    tile_rows = min(rows, max_partial_bytes // prefill_row_bytes(cols, capacity))
    # Each native CTA must stay inside one request. If the budget cuts a
    # request, process aligned subruns and never cross its last row.
    if queries_per_request is not None and tile_rows >= queries_per_request:
        tile_rows -= tile_rows % queries_per_request
    samples = query.new_empty(
        (tile_rows, _prefill_sample_count(cols)), dtype=torch.float32
    )
    thresholds = query.new_empty((tile_rows,), dtype=torch.float32)
    counts = query.new_empty((tile_rows,), dtype=torch.int32)
    values = query.new_empty((tile_rows, capacity), dtype=torch.float32)
    ids = query.new_empty((tile_rows, capacity), dtype=torch.int32)
    with torch.cuda.device(query.device):
        op = load_prefill_topk(query.device, query.dtype).fused_prefill_topk
        start = 0
        while start < rows:
            count = min(rows - start, tile_rows)
            if queries_per_request is not None and tile_rows < queries_per_request:
                count = min(count, queries_per_request - start % queries_per_request)
            end = start + count
            op(
                query[start:end],
                keys,
                table,
                owners[start:end],
                lengths[start:end],
                page_size,
                (
                    min(count, queries_per_request)
                    if queries_per_request is not None
                    else 0
                ),
                samples[:count],
                thresholds[:count],
                counts[:count],
                values[:count],
                ids[:count],
                output[start:end],
            )
            start = end
