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

"""QSA tree adapter. Imported only for PPU tree verification and draft lanes."""

from dataclasses import dataclass
from functools import partial

import torch
from tokenspeed_kernel.ops.attention.qsa import qsa_block_scores, qsa_block_topk_select
from tokenspeed_kernel.ops.attention.qsa.metadata import PackedQSASlots
from tokenspeed_kernel_ppu.ops.attention.qsa import tree as ppu_tree
from tokenspeed_kernel_ppu.ops.attention.qsa.tree import (
    commit_tree_keys,
    score_tree_boundaries,
    stage_lanes,
)
from tokenspeed_kernel_ppu.ops.attention.qsa.tree_compression import compress_tree_keys

__all__ = [
    "QSATreeRows",
    "commit_tree_keys",
    "compress_tree_keys",
    "score_tree_boundaries",
    "select_tree_blocks",
    "stage_lanes",
    "tree_metadata",
    "tree_slots",
]


@dataclass
class QSATreeRows:
    # Path entries are request-local physical window offsets in logical depth order.
    path: torch.Tensor
    prefix: torch.Tensor
    self_slots: torch.Tensor
    prefix_blocks: torch.Tensor
    score_lengths: torch.Tensor
    width: int
    packed_slots: PackedQSASlots | None = None


# Keep score and top-k dispatch in the public package.
select_tree_blocks = partial(
    ppu_tree.select_tree_blocks,
    qsa_block_scores=qsa_block_scores,
    qsa_block_topk_select=qsa_block_topk_select,
)


def tree_metadata(
    mask,
    prefix,
    rows_per_request,
    width,
    qtable,
    rtable,
    qpage,
    rpage,
    ratio,
    block_topk=0,
):
    fields, columns = ppu_tree.tree_metadata(
        mask,
        prefix,
        rows_per_request,
        width,
        qtable,
        rtable,
        qpage,
        rpage,
        ratio,
        block_topk,
    )
    return QSATreeRows(*fields), columns


def tree_slots(
    blocks,
    requests,
    positions,
    complete,
    tree,
    pages,
    page_size,
    ratio,
    *,
    block_topk=None,
    pack=False,
):
    slots = ppu_tree.tree_slots(
        blocks,
        requests,
        positions,
        complete,
        tree,
        pages,
        page_size,
        ratio,
        block_topk=block_topk,
        pack=pack,
    )
    return PackedQSASlots(*slots) if pack else slots
