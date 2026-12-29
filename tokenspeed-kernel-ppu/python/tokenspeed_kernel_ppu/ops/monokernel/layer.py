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

"""TP8 layer state, HC handoff checks and verification collectives."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
from tokenspeed_kernel_ppu.ops.monokernel import packing
from tokenspeed_kernel_ppu.ops.monokernel.chain_block import launch_block
from tokenspeed_kernel_ppu.ops.monokernel.draft import (
    ActiveProposal,
    _merge_table,
    _normalize_table,
    _project_table,
    _tree_head,
    _tree_int8_head,
    _tree_int8_input,
    draft_tp8,
    pack_proposal,
    project_proposal,
)
from tokenspeed_kernel_ppu.ops.monokernel.draft_window import _draft_chain_window
from tokenspeed_kernel_ppu.ops.monokernel.exchange import (
    qwen4_embedding_tp8,
    qwen4_verify_argmax_tp8,
    qwen38_embedding_tp8,
    qwen38_verify_argmax_tp8,
)
from tokenspeed_kernel_ppu.ops.monokernel.experts import (
    TP8Experts2048,
    TP8Experts2560,
    TP8Workspace2048,
    TP8Workspace2560,
    pack_draft_experts_2048,
    pack_draft_experts_2560,
)
from tokenspeed_kernel_ppu.ops.monokernel.gdn import qwen4_gdn_tp8, qwen38_gdn_tp8
from tokenspeed_kernel_ppu.ops.monokernel.layout import (
    QWEN4,
    QWEN38,
    VERIFY_SYNC_WORDS,
    QwenLayout,
)
from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
from tokenspeed_kernel_ppu.ops.monokernel.peer import connect, verify_broadcast_tp8
from tokenspeed_kernel_ppu.ops.monokernel.qsa import qwen4_qsa_tp8, qwen38_qsa_tp8
from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS
from tokenspeed_kernel_ppu.ops.monokernel.top4 import tree_top4_merge, tree_top4_split


class Int8DraftHead(NamedTuple):
    """Lossy proposal weights, never shared with the verifying LM head."""

    codes: torch.Tensor
    scale: torch.Tensor


class DraftEmbedding(NamedTuple):
    """Projected token rows for one rank and one fixed set of MTP weights."""

    weight: torch.Tensor
    norm: torch.Tensor
    projection: torch.Tensor


class MoEScratch(NamedTuple):
    ids: torch.Tensor
    probs: torch.Tensor
    packed: torch.Tensor
    scales: torch.Tensor
    parts: torch.Tensor
    proj: torch.Tensor
    x8: torch.Tensor
    xscale: torch.Tensor
    mid: torch.Tensor
    midscale: torch.Tensor
    gate: torch.Tensor


class LayerScratch(NamedTuple):
    normal: torch.Tensor
    low: torch.Tensor
    inject: torch.Tensor
    mixed: torch.Tensor
    partial: torch.Tensor
    local: torch.Tensor
    reduced: torch.Tensor
    residual: torch.Tensor
    qkv: torch.Tensor
    ba: torch.Tensor
    recurrent: torch.Tensor
    scale: torch.Tensor
    fp8: torch.Tensor
    queries: torch.Tensor
    gated: torch.Tensor
    slots: torch.Tensor
    indices: torch.Tensor
    draft: torch.Tensor
    hidden: torch.Tensor

    @classmethod
    def allocate(cls, device, rows, layout: QwenLayout):
        def buf(*s, dtype=torch.bfloat16):
            return torch.empty(s, dtype=dtype, device=device)

        width = layout.hidden
        return cls(
            normal=buf(rows, 4 * width),
            low=buf(rows, layout.hc_rank),
            inject=buf(rows, 4, dtype=torch.float32),
            mixed=buf(rows, width),
            partial=buf(20 * rows * width, dtype=torch.float32),
            local=buf(rows, width, dtype=torch.float32),
            reduced=buf(rows, width),
            residual=buf(rows, 4 * width),
            qkv=buf(rows, layout.qkv_width),
            ba=buf(rows, 640),
            recurrent=buf(rows, layout.value_channels),
            scale=buf(rows, dtype=torch.float32),
            fp8=buf(rows, width, dtype=torch.uint8),
            queries=buf(rows, layout.value_channels),
            gated=buf(rows, layout.value_channels),
            slots=buf(rows, 2080, dtype=torch.int64),
            indices=buf(2048 * rows, dtype=torch.int32),
            draft=buf(rows, 4 * width),
            hidden=buf(rows, 4 * width),
        )


class LayerDeltaState(NamedTuple):
    """Read one state page and stage uncommitted verifier updates.

    The caller commits the accepted window and replays the matching prefix
    of the K, V, A and B payload before the next verification.
    """

    conv: torch.Tensor
    state: torch.Tensor
    page: torch.Tensor
    windows: torch.Tensor
    destinations: torch.Tensor
    replay: torch.Tensor
    tree: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def allocate(cls, device, *, state_dtype):
        layout = cls.layout
        return cls(
            torch.zeros(
                (1, layout.conv_channels, 3), device=device, dtype=torch.bfloat16
            ),
            torch.zeros(
                (1, layout.value_heads, 128, 128), device=device, dtype=state_dtype
            ),
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.empty(
                (4, layout.conv_channels, 3), device=device, dtype=torch.bfloat16
            ),
            torch.arange(4, device=device, dtype=torch.int32),
            torch.empty((4, layout.replay_width), device=device, dtype=torch.bfloat16),
        )

    def kernel_args(self, chain_rows=4):
        """Bind the per-layer views of the paged state and verifier scratch."""
        layout = self.layout
        conv, state, page, windows, dest, replay, tree = self
        rows = 16 if tree is not None else chain_rows
        if tree is not None:
            parent, mask = tree
            if (
                parent.dtype != torch.int32
                or mask.dtype != torch.int64
                or any(
                    t.numel() < rows or not t.is_contiguous() or t.device != conv.device
                    for t in tree
                )
            ):
                raise ValueError("Invalid Qwen TP8 tree metadata")
        if (
            conv.ndim != 3
            or conv.shape[1:] != (layout.conv_channels, 3)
            or windows.shape[1:] != conv.shape[1:]
            or windows.shape[0] < rows
            or conv.shape[0] == 0
            or state.ndim != 4
            or state.shape[0] == 0
            or windows.stride()[1:] != conv.stride()[1:]
            or conv.dtype != torch.bfloat16
            or windows.dtype != conv.dtype
            or state.shape[1:] != (layout.value_heads, 128, 128)
            or state.stride()[1:] != (16384, 128, 1)
            or state.dtype not in (torch.bfloat16, torch.float32)
            or page.numel() != 1
            or page.dtype not in (torch.int32, torch.int64)
            or dest.numel() != rows
            or not dest.is_contiguous()
            or dest.dtype not in (torch.int32, torch.int64)
            or replay.shape != (rows, layout.replay_width)
            or replay.dtype != torch.bfloat16
            or replay.stride(1) != 1
            or replay.stride(0) < layout.replay_width
            or any(t.device != conv.device for t in self[:6])
        ):
            raise ValueError("Invalid Qwen TP8 ReplaySSM state layout")
        strides = (*conv.stride(), windows.stride(0), replay.stride(0), state.stride(0))
        return (*self[:6], strides, *(tree or ()))


class PagedCache(NamedTuple):
    """Borrow the full KV, recent key and compressed index pages for one request.

    seq_lens includes the last query. Page zero is reserved for padding.
    The recent cache has 64 tokens per page and the compressed cache has
    64 groups of four tokens per page. Both can differ from the KV page size.
    Target staging holds raw keys, positions, logical indices and recent
    locations. Draft staging holds a four-key ring, its three start positions,
    four logical tags and the physical KV write slots for this step.
    strides holds the KV page size, logical capacity, MRoPE axis stride
    and page strides of raw keys, compressed keys and saved positions.
    pitch is the score row length, rounded up to a whole compressed page.
    """

    seq_lens: torch.Tensor
    table: torch.Tensor
    ring: torch.Tensor
    blocks: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    pos: torch.Tensor
    rope: torch.Tensor
    staging: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    strides: tuple[int, int, int, int, int, int]
    scores: torch.Tensor
    pitch: int
    # Path, accepted prefix, logical positions, private boundary keys,
    # per-query staging slots and width for a target tree or draft lanes.
    tree: tuple | None = None

    def check(self, device, rows, *, draft):
        page_size, capacity, pos_stride, *field_strides = self.strides
        keys, positions, logical, locations = self.staging
        if self.tree is not None:
            path, prefix, logical_rows, boundary, own, width = self.tree
            if (
                rows != (4 if draft else 16)
                or width != 16
                or keys.numel() < width * 128
                or positions.numel() < width * 3
                or logical.numel() < rows
                or boundary.dtype != torch.bfloat16
                or path.dtype != torch.int32
                or own.dtype != torch.int32
                or logical_rows.dtype != torch.int64
                or path.shape != (rows, width)
                or prefix.numel() != 1
                or logical_rows.numel() != rows
                or own.numel() != rows
                or boundary.numel() < width * 128
                or any(
                    t.device != device or not t.is_contiguous() for t in self.tree[:-1]
                )
            ):
                raise ValueError("Invalid TP8 QSA tree path or staging buffers")
        tables = (self.seq_lens, self.table, self.ring, self.blocks)
        dense = (*tables, self.k, self.v, self.rope, *self.staging, self.scores)
        if any(t.device != device for t in (*dense, self.pos, *self.fields)):
            raise ValueError("QSA cache and activations must share a device")
        if any(not t.is_contiguous() for t in dense):
            raise ValueError("Expected contiguous QSA tables, KV, RoPE and scratch")
        if (
            self.seq_lens.numel() != 1
            or any(t.dtype not in (torch.int32, torch.int64) for t in tables)
            or page_size <= 0
            or not rows <= capacity < 2**31
            or self.table.numel() * page_size < capacity
            or self.ring.numel() * 64 < capacity
            or self.blocks.numel() * 256 < capacity
            or self.k.dtype != torch.uint8
            or self.v.dtype != torch.uint8
            or self.k.shape != self.v.shape
            or self.k.stride(0) != 256
            or self.v.stride(0) != 256
        ):
            raise ValueError("Invalid Qwen TP8 page tables or FP8 KV layout")
        if (
            self.pos.shape != (3, rows)
            or self.pos.dtype != torch.int64
            or self.pos.stride(0) != pos_stride
            or (rows > 1 and self.pos.stride(1) != 1)
            or self.rope.ndim != 2
            or self.rope.shape[1] != 64
        ):
            raise ValueError("Expected three position axes and 64 RoPE channels")
        for field, stride, width, dtype in zip(
            self.fields,
            field_strides,
            (512, 8192, 3),
            (torch.bfloat16, torch.bfloat16, torch.int64),
            strict=True,
        ):
            if (
                field.dtype != dtype
                or field.stride(0) != stride
                or stride < width
                or field.shape[0] == 0
                or field[0].numel() != width
                or not field[0].is_contiguous()
            ):
                raise ValueError("Invalid QSA index cache page layout")
        if (
            keys.numel() < 4 * 128
            or keys.dtype != torch.bfloat16
            or positions.numel() < (3 if draft else 12)
            or positions.dtype != torch.int64
            or logical.numel() < 4
            or logical.dtype != torch.int64
            or locations.numel() < rows
            or locations.dtype not in (torch.int32, torch.int64)
            or self.pitch < ((capacity + 255) // 256) * 64
            or max(4, rows) * self.pitch > 2**31
            or self.scores.shape != (max(4, rows), self.pitch)
            or self.scores.dtype != torch.float32
        ):
            raise ValueError("Invalid QSA staging or score buffer layout")


class TP8Layer:
    """Launch one layer at a time on a single stream per rank.

    All eight local ranks must issue the same sequence of launches. Keep the
    IPC buffers, packed tensors and per-layer caches alive until replay ends.
    The caller publishes the accepted prefix and updates the per-step length,
    positions and write locations before each launch. The optional next_hc
    argument takes the following layer's packed input mixer for prefetching.

    Pass next_layer from pack_target to compute its input HC at the end of
    this launch. Immediately consume y with prepared=True on the same object
    and stream. Keep the boundary separate if PLE or another operation
    modifies the residual streams between layers.
    """

    layout: QwenLayout
    verify_capacity = VERIFY_SYNC_WORDS

    def __init__(self, group, device, max_rows, workspace_type):
        self.rank = dist.get_rank(group)
        if torch.device(device).type != "cuda":
            raise ValueError("Qwen TP8 requires a PPU device")
        with torch.cuda.device(device):
            self.peers = connect(group, device, self.layout.peer_words)
        # Gluon preserves field names only for a direct NamedTuple type.
        self.scratch = LayerScratch.allocate(device, max_rows, self.layout)
        s = workspace_type(device, max_rows=max_rows)
        self.counter = s.counter
        # Tags must live as long as the peer slots, including across graph captures.
        sizes = (self.layout.hidden // 16, 1, self.layout.ple_epochs, 4, 1)
        epochs = torch.zeros(sum(sizes), dtype=torch.int32, device=device)
        (
            self.embedding_epochs,
            self.verify_epoch,
            self._ple_epochs,
            self._tree_epochs,
            self.sample_epoch,
        ) = epochs.split(sizes)
        self.moe = MoEScratch(
            s.ids,
            s.probs,
            s.packed,
            s.scales,
            s.parts,
            s.proj,
            s.x8,
            s.xscale,
            s.mid,
            s.midscale,
            s.gate,
        )
        self.blocks = s.blocks
        self._prepared = None
        # The 485-tile draft head uses a wider grid if all CTAs can
        # reside together at four CTAs per SM.
        props = torch.cuda.get_device_properties(device)
        sms = props.multi_processor_count
        self.draft_blocks = 144 if 4 * sms >= 144 else self.blocks
        # Every CTA in the cooperative grid must fit, including the CTAs
        # that only produce gates. FP32 snapshots store 16 nodes x 128 keys.
        snapshot_bytes = 16 * 8 * 128 * 4
        self.wide_tree_state = (
            props.shared_memory_per_block_optin >= snapshot_bytes
            and props.shared_memory_per_multiprocessor // snapshot_bytes * sms
            >= self.blocks
        )

    def _check(self, tensor, shape, dtype):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != self.counter.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous {dtype} {shape} on {self.counter.device}"
            )

    def _check_mixer(self, hc):
        norm, down, up = hc
        hidden, rank = self.layout.hidden, self.layout.hc_rank
        self._check(norm, (4 * hidden,), torch.bfloat16)
        self._check(down, (4 * (rank // 16 + 1), hidden // 64, 4, 256), torch.bfloat16)
        self._check(up, (hidden // 16, rank // 16, 4, 8, 4, 2, 2, 2), torch.bfloat16)

    def _next_mixer(self, x, packed, prepared, next_hc, next_layer):
        # The handoff lives for exactly one target launch. Never reuse gates
        # produced from another activation or another layer's weights.
        pending = self._prepared
        self._prepared = None
        if prepared and (
            pending is None or pending[0] is not x or pending[1] is not packed
        ):
            raise ValueError("No prepared HC for this input and layer")
        if next_layer is not None:
            if next_hc is not None:
                raise ValueError("Pass either next_hc or next_layer")
            next_hc = next_layer[0][0]
        if next_hc is None:
            return None, None
        self._check_mixer(next_hc)
        _, down, up = next_hc
        if next_layer is None:
            return (down, up), None
        projection = next_layer[1][0]
        qkvz = self.layout.conv_channels + self.layout.value_channels
        self._check(
            projection,
            (qkvz // 64, self.layout.hidden // 32, 4, 8, 4, 2, 2, 4),
            torch.uint8,
        )
        return (down, None), (next_hc, projection)

    def block(
        self, x, y, packed, states, cache, *, prepared, next_layer=None, final_hc=None
    ):
        """Verify a post-PLE chain block in one cooperative launch."""
        return launch_block(
            self,
            x,
            y,
            packed,
            states,
            cache,
            rows=self.layout.chain_block_rows,
            prepared=prepared,
            next_layer=next_layer,
            final_hc=final_hc,
        )

    def broadcast_verify(self, packed):
        """Broadcast packed int32 sampler outputs from TP rank zero."""
        n = packed.numel()
        if n < 1 or n > self.verify_capacity:
            raise ValueError("Unsupported TP8 verification buffer size")
        self._check(packed, (n,), torch.int32)
        return verify_broadcast_tp8[(1,)](
            self.verify_epoch,
            self.peers,
            self.rank,
            packed,
            n,
            self.layout.verify_sync,
            num_warps=4,
            extern_libs=SYNC_LIBS,
        )

    def tree_top4(self, logits):
        """Collectively score the 1- or 4-row MTP head across all eight ranks."""
        rows = logits.shape[0]
        if rows not in (1, 4):
            raise ValueError("Expected one catch-up row or four MTP lanes")
        self._check(logits, (rows, 31040), torch.bfloat16)
        block = 4096 if rows == 4 else 8192
        splits = (31040 + block - 1) // block
        scores = logits.new_empty((rows, 4), dtype=torch.float32)
        ids = logits.new_empty((rows, 4), dtype=torch.int64)
        tree_top4_split[(rows, splits)](
            logits,
            self.peers,
            self.rank,
            self._tree_epochs,
            logits.stride(0),
            31040,
            splits,
            block,
            self.layout.tree_top4,
            num_warps=8,
        )
        tree_top4_merge[(rows,)](
            self.peers,
            self.rank,
            self._tree_epochs,
            scores,
            ids,
            splits,
            block,
            self.layout.tree_top4,
            num_warps=1,
            extern_libs=SYNC_LIBS,
        )
        return scores, ids

    def _verify_rows(self, x, tree):
        if tree is not None:
            return 16
        if x.shape[0] not in (4, self.layout.chain_block_rows):
            raise ValueError("Unexpected chain verification width")
        return x.shape[0]

    def gdn(
        self,
        x,
        y,
        packed,
        state,
        *,
        next_hc=None,
        prepared=False,
        next_layer=None,
        ple=None,
        first_block=False,
    ):
        """Only the 2048-wide four-row first layer overlaps the PLE projection."""
        width = self.layout.hidden
        rows = self._verify_rows(x, state.tree)
        if rows > self.scratch.mixed.shape[0] or x.shape not in (
            (rows, width),
            (rows, 4 * width),
        ):
            raise ValueError("Unexpected GDN verification shape")
        self._check(x, x.shape, torch.bfloat16)
        self._check(y, (rows, 4 * width), torch.bfloat16)
        if state.conv.device != x.device:
            raise ValueError("ReplaySSM state must be on the activation device")
        if prepared and x.shape[1] != 4 * width:
            raise ValueError("Prepared HC requires four input streams")
        if first_block and (
            rows != 6 or prepared or next_layer is not None or x.shape[1] != width
        ):
            raise ValueError("Expected six unprepared rows before PLE")
        hints, continuation = self._next_mixer(x, packed, prepared, next_hc, next_layer)
        if ple is not None:
            if self.layout is QWEN38:
                raise ValueError("Qwen3.8 TP8 requires separate PLE")
            if (
                self.draft_blocks < 142
                or self.blocks != 132
                or rows != 4
                or prepared
                or next_layer is not None
                or x.shape[1] != 2048
            ):
                raise ValueError(
                    "Overlapped PLE requires the first GDN layer and 142 resident CTAs"
                )
            inputs, weight, output, tmp = ple
            ple = (self._ple_epochs, inputs, weight, output, tmp)
            self._check(inputs, (4, 2048), torch.bfloat16)
            self._check(weight, (20, 128, 4, 8, 4, 2, 2, 2), torch.bfloat16)
            self._check(output, (4, 10240), torch.bfloat16)
            self._check(tmp, (4, 2048), torch.bfloat16)
        if self.layout is QWEN38:
            launch = qwen38_gdn_tp8
            blocks = self.draft_blocks if rows != 16 else self.blocks
            options = dict(ROWS=rows, block_hc=first_block)
        else:
            launch = qwen4_gdn_tp8
            blocks = 142 if ple is not None else self.blocks
            options = {}
        kernel = launch[(blocks,)](
            self.counter,
            self.peers,
            self.rank,
            x,
            y,
            *packed,
            state.kernel_args(rows),
            self.scratch,
            self.moe,
            hints,
            x.shape[1],
            continuation,
            prepared,
            ple,
            wide_tree=rows == 16 and self.wide_tree_state,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
            **options,
        )
        if next_layer is not None:
            self._prepared = (y, next_layer)
        return kernel

    def qsa(
        self,
        x,
        y,
        packed,
        cache: PagedCache,
        *,
        final_hc=None,
        next_hc=None,
        prepared=False,
        next_layer=None,
    ):
        """Verify chain or tree rows against the target layer's paged KV and index cache.

        On the last layer, pass the output mixer packed with inject=False.
        The LM head reads scratch.mixed before the next launch reuses it.
        The draft still receives all four residual streams in y.
        """
        rows = self._verify_rows(x, cache.tree)
        if rows == 6:
            keys, positions, tags, _ = cache.staging
            if keys.numel() < 768 or positions.numel() < 18 or tags.numel() < 6:
                raise ValueError("Incomplete six-row QSA verification staging")
        if rows > self.scratch.mixed.shape[0]:
            raise ValueError("Insufficient TP8 tree workspace")
        self._check(x, (rows, 4 * self.layout.hidden), torch.bfloat16)
        self._check(y, (rows, 4 * self.layout.hidden), torch.bfloat16)
        cache.check(x.device, rows, draft=False)
        if final_hc is not None:
            if next_layer is not None:
                raise ValueError("The final mixer cannot prepare another layer")
            self._check_mixer(final_hc)
        hints, continuation = self._next_mixer(x, packed, prepared, next_hc, next_layer)
        flash_next = self.layout is QWEN38
        blocks = self.draft_blocks if flash_next or rows == 16 else self.blocks
        launch = qwen38_qsa_tp8 if flash_next else qwen4_qsa_tp8
        options = dict(R=rows) if flash_next else {}
        kernel = launch[(blocks,)](
            self.counter,
            self.peers,
            self.rank,
            x,
            y,
            *packed,
            cache,
            self.scratch,
            self.moe,
            final_hc,
            hints,
            continuation,
            prepared,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
            **options,
        )
        if next_layer is not None:
            self._prepared = (y, next_layer)
        return kernel

    def reduce_embedding(self, x):
        """Combine sharded vocabulary or PLE rows with one owner per element."""
        self._check(x, (x.shape[0], self.layout.hidden), torch.bfloat16)
        output = torch.empty_like(x)
        if self.layout is QWEN38:
            launch = qwen38_embedding_tp8
            blocks = 120 if x.shape[0] == 6 else 80
        else:
            launch = qwen4_embedding_tp8
            blocks = 128
        launch[(blocks,)](
            self.embedding_epochs,
            self.peers,
            self.rank,
            x,
            output,
            32,
            x.shape[0],
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        return output

    def verify_argmax(self, logits, tokens):
        """Select greedy IDs from BF16 rows sharded in TP rank order.

        Each rank owns 31,040 contiguous vocabulary entries. Equal scores
        favor the lowest global ID. Rows containing only NaNs return -1.
        Write the int64 IDs to tokens and return the launched kernel.
        """
        self._check(logits, (logits.shape[0], 31040), torch.bfloat16)
        self._check(tokens, (logits.shape[0],), torch.int64)
        self._prepared = None
        launch = (
            qwen38_verify_argmax_tp8
            if self.layout is QWEN38
            else qwen4_verify_argmax_tp8
        )
        return launch[(128,)](
            self.counter,
            self.peers,
            self.rank,
            logits,
            self.scratch.partial.view(torch.int32),
            tokens,
            logits.shape[0],
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )

    def prepare_draft_embedding(self, embedding, packed) -> DraftEmbedding:
        """Project the local BF16 vocabulary shard once, outside graph capture.

        Only the draft model uses the returned table. Regenerate it if the
        embedding, normalization or embedding-projection weights change.
        """
        width = self.layout.hidden
        self._check(embedding, (31040, width), torch.bfloat16)
        norm, _, weight, _, _ = packed[3]
        self._check(norm, (width,), torch.bfloat16)
        self._check(
            weight, (width // 64, width // 16, 4, 8, 4, 2, 2, 2), torch.bfloat16
        )
        projected = torch.empty_like(embedding)
        # Bound split-K scratch to 32 or 40 MiB. The final chunk is a multiple of 16.
        chunk = 1024
        normal = embedding.new_empty((chunk, width))
        partial = embedding.new_empty((chunk, 4, width), dtype=torch.float32)
        for first in range(0, len(embedding), chunk):
            batch = embedding[first : first + chunk]
            _normalize_table[(len(batch),)](batch, norm, normal, width, num_warps=4)
            _project_table[(width // 16, len(batch) // 16)](
                normal, weight, partial, width, num_warps=4
            )
            _merge_table[(len(batch),)](partial, projected[first:], width, num_warps=4)
        return DraftEmbedding(projected, norm, weight)

    def draft(
        self,
        ids,
        h,
        selected,
        y,
        packed,
        cache,
        embedding,
        head,
        out,
        token,
        *,
        direct=False,
    ):
        """Score the accepted verifier row or four live tree lanes."""
        live = 4 if cache.tree is not None else 1
        self._check(out, (live * 31040,), torch.bfloat16)
        return self._draft_step(
            ids,
            h,
            selected,
            y,
            packed,
            cache,
            embedding,
            head,
            out,
            token,
            None,
            None,
            direct=direct,
        )

    def _draft_step(
        self,
        ids,
        h,
        selected,
        y,
        packed,
        cache,
        embedding,
        head,
        out,
        token,
        incoming,
        outgoing,
        direct=False,
    ):
        projected = isinstance(embedding, DraftEmbedding)
        if projected:
            if (
                embedding.norm is not packed[3][0]
                or embedding.projection is not packed[3][2]
            ):
                raise ValueError("Draft embedding was projected with different weights")
            embedding = embedding.weight
        rows = ids.numel()
        width = self.layout.hidden
        flash_next = self.layout is QWEN38
        tree = rows == 16 or cache.tree is not None
        external_head = flash_next or tree
        if external_head and (token is not None or out is None):
            raise ValueError("Expected sharded draft logits")
        if direct and (not flash_next or tree or rows not in (1, 6)):
            raise ValueError("Direct draft exchange requires the six-row chain")
        if (
            rows not in (1, 4, self.layout.chain_block_rows, 16)
            or (cache.tree is not None and rows != 4)
            or (external_head and self.scratch.mixed.shape[0] < 16)
        ):
            raise ValueError(
                "Unexpected draft width or insufficient TP8 tree workspace"
            )
        cache.check(h.device, rows, draft=True)
        if ids.dtype not in (torch.int32, torch.int64) or selected.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Draft token IDs and selected row must be int32 or int64")
        self._check(ids, (rows,), ids.dtype)
        self._check(h, (rows, 4 * width), torch.bfloat16)
        self._check(y, (4 if cache.tree is not None else 1, 4 * width), torch.bfloat16)
        self._check(selected, (1,), selected.dtype)
        self._check(embedding, (31040, width), torch.bfloat16)
        proposal = head if isinstance(head, ActiveProposal) else None
        if proposal is not None:
            if not flash_next or rows not in (1, 6) or tree:
                raise ValueError("Quantized proposals require a sampled 5/1/6 chain")
            head = proposal.head.bf16
        head_scale = None
        if isinstance(head, Int8DraftHead):
            if not tree or flash_next:
                raise ValueError("Qwen4 INT8 proposals require tree decoding")
            head, head_scale = head
            self._check(head, (485, 64, 4, 8, 4, 2, 2, 4), torch.uint8)
            self._check(head_scale, (31040,), torch.float32)
        else:
            self._check(head, (485, width // 16, 4, 8, 4, 2, 2, 2), torch.bfloat16)
        if token is not None:
            if token.dtype not in (torch.int32, torch.int64):
                raise ValueError("Draft output token must be int32 or int64")
            self._check(token, (1,), token.dtype)
        self._prepared = None
        kernel = draft_tp8[(self.draft_blocks,)](
            self.counter,
            self.peers,
            self.rank,
            ids,
            h,
            selected,
            y,
            *packed,
            cache,
            self.scratch,
            self.moe,
            embedding,
            None if external_head else head,
            out,
            token,
            rows,
            projected,
            incoming,
            outgoing,
            width,
            DIRECT=direct,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        if external_head:
            live = 4 if cache.tree is not None else 1
            t = self.scratch
            if proposal is not None:
                project_proposal(t.mixed, proposal, t, out, unroll=8)
            elif head_scale is not None:
                _tree_int8_input[(live,)](t.mixed, t.fp8, t.scale, live, num_warps=4)
                _tree_int8_head[(243,)](
                    t.fp8, head, t.scale, head_scale, out, live, num_warps=4
                )
            else:
                _tree_head[(243,)](t.mixed, head, out, live, True, width, num_warps=4)
        return kernel

    def draft_chain(
        self,
        ids: torch.Tensor,
        hidden: torch.Tensor,
        packed,
        cache: "PagedCache",
        embedding: torch.Tensor | DraftEmbedding,
        head: torch.Tensor | ActiveProposal,
        *,
        accepted: torch.Tensor,
        pool_index: torch.Tensor,
        valid_lengths: torch.Tensor,
        on_prefix: Callable[[], None] | None = None,
        on_window: Callable[[], None] | None = None,
        sample: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Advance a chain while retaining the real residual and accepted KV prefix.

        Only the greedy four-row path may release input buffers before
        catch-up. Sampled steps reuse their vocabulary shard after sampling.
        """
        rows = ids.numel()
        flash_next = self.layout is QWEN38
        if rows not in (4, self.layout.chain_block_rows) or cache.tree is not None:
            raise ValueError("Invalid draft chain width or tree staging")
        if flash_next and (sample is None or on_prefix is None):
            raise ValueError("Flash Next requires sampling and a prefix callback")
        for tensor, size in (
            (ids, rows),
            (accepted, 1),
            (pool_index, 1),
            (valid_lengths, valid_lengths.numel()),
        ):
            if size == 0 or tensor.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected nonempty integer draft inputs")
            self._check(tensor, (size,), tensor.dtype)
        self._check(hidden, (rows, 4 * self.layout.hidden), torch.bfloat16)
        cache.check(self.counter.device, rows, draft=True)
        window = ids.new_empty((1, rows), dtype=torch.int32)
        selected = ids.new_empty(1, dtype=torch.int32)
        lengths = ids.new_empty(rows - 1, dtype=torch.int32)
        positions = ids.new_empty(rows - 2, dtype=torch.int64)
        slots = torch.empty_like(positions)
        self._prepared = None
        saved_ids = saved_pos = None
        if on_window is not None:
            if sample is not None:
                raise ValueError("Early draft release requires greedy proposals")
            saved_ids = torch.empty_like(ids)
            axes = 1 if cache.strides[2] == 0 else 3
            saved_pos = cache.pos.new_empty((axes, 4)).expand(3, 4)
        _draft_chain_window[(1,)](
            ids,
            accepted,
            pool_index,
            valid_lengths,
            cache.table,
            window,
            selected,
            lengths,
            positions,
            slots,
            valid_lengths.numel(),
            cache.strides[1],
            cache.strides[0],
            ROWS=rows,
            first_pos=cache.pos if on_window is not None else None,
            saved_ids=saved_ids,
            saved_pos=saved_pos,
            POS_STRIDE=cache.strides[2] if on_window is not None else 0,
            num_warps=1,
        )
        if on_window is not None:
            ids = saved_ids
            cache = cache._replace(
                pos=saved_pos,
                strides=(*cache.strides[:2], saved_pos.stride(0), *cache.strides[3:]),
            )
            on_window()
        # The 2048-wide chain overlaps the next hidden projection with
        # vocabulary scoring. Flash Next instead alternates residual buffers.
        if flash_next:
            outputs = hidden.new_empty((2, 4 * self.layout.hidden))
        else:
            pending = hidden.new_empty((4, 4, self.layout.hidden), dtype=torch.float32)
        logits = hidden.new_empty((1, 31040)) if sample is not None else None
        for step in range(rows - 1):
            if step == 0:
                current = cache._replace(seq_lens=lengths[:1])
            else:
                ids = window[0, step : step + 1]
                current = cache._replace(
                    seq_lens=lengths[step : step + 1],
                    pos=positions[step - 1 : step].view(1, 1).expand(3, 1),
                    staging=(*cache.staging[:3], slots[step - 1 : step]),
                    scores=cache.scores[:4],
                    strides=(*cache.strides[:2], 0, *cache.strides[3:]),
                )
            token = window[0, step + 1 : step + 2]
            if flash_next:
                output = outputs[step % 2 : step % 2 + 1]
                self.draft(
                    ids,
                    hidden,
                    selected,
                    output,
                    packed,
                    current,
                    embedding,
                    head,
                    logits.view(-1),
                    None,
                    direct=rows == 6,
                )
                if step == 0:
                    on_prefix()
            else:
                output = hidden.new_empty((1, 4 * self.layout.hidden))
                self._draft_step(
                    ids,
                    hidden,
                    selected,
                    output,
                    packed,
                    current,
                    embedding,
                    head,
                    None if logits is None else logits.view(-1),
                    token if sample is None else None,
                    pending if step > 0 else None,
                    pending if step < rows - 2 else None,
                )
            if sample is not None:
                token.copy_(sample(logits, step))
            if not flash_next and step == 0 and on_prefix is not None:
                on_prefix()
            hidden = output
        return window


class Qwen4Decode(TP8Layer):
    layout = QWEN4

    def __init__(self, group, device, *, max_rows=4):
        if max_rows not in (4, 16):
            raise ValueError("Expected a four-row chain or a 16-node tree")
        super().__init__(group, device, max_rows, TP8Workspace2048)

    def verify_greedy(self, logits, candidates, predict, length, path):
        """Fuse the four-row target argmax and rank-zero chain decision."""
        self._check(logits, (4, 31040), torch.bfloat16)
        self._check(candidates, (1, 4), torch.int32)
        self._check(predict, (4,), torch.int32)
        self._check(length, (1,), torch.int32)
        self._check(path, (4,), torch.int32)
        self._prepared = None
        return qwen4_verify_argmax_tp8[(128,)](
            self.counter,
            self.peers,
            self.rank,
            logits,
            self.scratch.partial.view(torch.int32),
            predict,
            4,
            candidates,
            length,
            path,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )

    def prepare_int8_tree_head(self, weight: torch.Tensor) -> Int8DraftHead:
        """Quantize the proposal shard while retaining all tree scores."""
        self._check(weight, (31040, 2048), torch.bfloat16)
        codes = torch.empty_like(weight, dtype=torch.int8)
        scales = weight.new_empty(31040, dtype=torch.float32)
        for first in range(0, 31040, 1024):
            rows = slice(first, first + 1024)
            w = weight[rows].float()
            scale = w.abs().amax(1).clamp_min_(1.0e-12) / 127.0
            scales[rows] = scale
            codes[rows] = (w / scale[:, None]).round_().clamp_(-127, 127)
        return Int8DraftHead(pack_matrix(codes.view(torch.uint8)), scales)


class FlashNextDecode(TP8Layer):
    layout = QWEN38
    prepare_q38_proposal = staticmethod(pack_proposal)
    bind_q38_proposal = ActiveProposal

    def __init__(self, group, device, *, max_rows=16):
        if max_rows != 16:
            raise ValueError("Qwen3.8 TP8 uses a shared 16-row workspace")
        super().__init__(group, device, max_rows, TP8Workspace2560)


class _TP8Plan:
    """Bind the decoder and checkpoint sharding to the same TP8 layout."""

    LAYOUT: QwenLayout
    experts_type: type
    pack_experts: Callable

    @classmethod
    def allocate_scratch(cls, device, rows=4):
        return LayerScratch.allocate(device, rows, cls.LAYOUT)

    @classmethod
    def pack_hc(cls, weights, prefix, device, inject):
        return packing.pack_hc(weights, prefix, device, inject, cls.LAYOUT)

    @classmethod
    def pack_target(cls, w, rank, device):
        return packing.pack_target(w, rank, device, cls.LAYOUT, cls.experts_type)

    @classmethod
    def pack_draft(cls, tensors, rank, device):
        return packing.pack_draft(tensors, rank, device, cls.LAYOUT, cls.pack_experts)


class Qwen4(_TP8Plan):
    LAYOUT = QWEN4
    TP8Decode = Qwen4Decode
    experts_type = TP8Experts2048
    pack_experts = staticmethod(pack_draft_experts_2048)

    class DeltaState(LayerDeltaState):
        __slots__ = ()
        layout = QWEN4


class FlashNext(_TP8Plan):
    LAYOUT = QWEN38
    TP8Decode = FlashNextDecode
    experts_type = TP8Experts2560
    pack_experts = staticmethod(pack_draft_experts_2560)

    class DeltaState(LayerDeltaState):
        __slots__ = ()
        layout = QWEN38
