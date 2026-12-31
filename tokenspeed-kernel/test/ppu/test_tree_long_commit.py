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

"""Commit the live path after replaying a fixed-width tree on one PPU."""

from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    gdn_l2norm,
    torch_gdn_recurrence,
)
from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp, gdn_replay_commit
from tokenspeed_kernel.ops.kvcache.triton import (
    compact_window_rows,
    copy_state_rows,
    state_verify_commit_rows,
)
from tokenspeed_kernel.ops.sampling.triton.draft_tree import load_tree_ancestry
from tokenspeed_kernel.ops.sampling.triton.tree_verify import verify_tree
from tokenspeed_kernel.platform import current_platform

if current_platform().is_ppu:
    from tokenspeed_kernel.ops.attention.qsa.tree import (
        commit_tree_keys,
        compress_tree_keys,
        tree_metadata,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")

_LONG = list(range(11))
_FORK = [0, 1, 2, 11, 12, 13]
_SPARSE = [0, 1, 3, 5, 7, 9, 11, 13, 15]
_CASES = pytest.mark.parametrize(
    ("start", "paths"),
    [
        pytest.param(52, [_LONG, _FORK], id="11-6-recent-page"),
        pytest.param(244, [_FORK, _LONG], id="6-11-compressed-page"),
        pytest.param(248, [_SPARSE, [0], list(range(16))], id="9-1-16"),
    ],
)


def _ints(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype, device="cuda")


def _address(tensor):
    return _ints([tensor.data_ptr()], torch.uint64)


def _replays(start, paths, stage):
    """Capture verification once. The runtime commits after the graph returns."""
    prefix = _ints([start])
    slots = _ints([0])
    ids = _ints([list(range(1, 17))])
    edges = ids - 2
    target = torch.zeros_like(ids)
    parent, depth, path, output = (torch.empty_like(ids) for _ in range(4))
    mask = torch.empty_like(ids, dtype=torch.int64)
    length = torch.empty_like(prefix)

    def verify():
        positions = prefix + ids.long().flatten() - 1
        load_tree_ancestry(edges, slots, parent, depth, mask, positions)
        stage(prefix, mask, positions)
        verify_tree(output.flatten(), length, path, ids, parent, target.flatten())

    verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verify()
    for expected in paths:
        # Leave real competitors at every skipped node. Token zero is the
        # target's bonus, absent from the candidate set.
        parents = list(range(-1, 15))
        picks = [0] * 16
        for src, dst in pairwise(expected):
            parents[dst] = src
            picks[src] = dst + 1
        edges.copy_(_ints([parents]))
        target.copy_(_ints([picks]))
        graph.replay()
        assert length.item() == len(expected)
        assert path[0].tolist() == expected + [-1] * (16 - len(expected))
        yield expected, path, length
        prefix.add_(length)


@_CASES
def test_tree_gdn_commit(start, paths):
    rng = torch.Generator(device="cuda").manual_seed(735)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng, device="cuda") * 0.125).bfloat16()

    q, k = rand(1, 16, 2, 128), rand(1, 16, 2, 128)
    v, a, b = rand(1, 16, 4, 128), rand(1, 16, 4), rand(1, 16, 4)
    params = rand(1, 2, 4).float()
    log_a, bias = params[0]
    pool, read = rand(3, 4, 128, 128), _ints([1])
    payload = q.new_empty((16, 776))
    payload_addresses = _ints([payload.data_ptr()], torch.int64)
    payload_rows = torch.arange(16, dtype=torch.int32, device=q.device)
    # Scratch row zero is reserved for the initial state.
    windows, conv = rand(17, 1024, 3), rand(3, 1024, 3)
    src, dst = torch.empty_like(read), torch.empty_like(read)

    def stage(prefix, mask, positions):
        gdn_decode_mtp(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=log_a,
            dt_bias=bias,
            initial_state=pool,
            initial_state_indices=read,
            num_householder=1,
            decay_lower_bound=None,
            tree_ancestors=mask,
            pending_replay=None,
            replay_payload=payload,
            solution="triton",
        )

    before = pool.clone()
    for nodes, path, length in _replays(start, paths, stage):
        assert torch.equal(pool, before)
        old = read.item()
        new = 3 - old
        expected_conv = conv.clone()
        expected_conv[new] = windows[nodes[-1] + 1]
        # The convolution selects the last node. Replay consumes every
        # node in order, including those in the second eight-token chunk.
        step = path.gather(1, (length - 1).long()[:, None]).flatten() + 1
        state_verify_commit_rows(
            step,
            _ints([new]),
            src,
            dst,
            verify_width=16,
            num_layers=1,
            group_indices=None,
        )
        row_bytes = conv[0].numel() * conv.element_size()
        strides = _ints([row_bytes // 4], torch.int64)
        copy_state_rows(
            _address(windows),
            _address(conv),
            src,
            dst,
            row_bytes=row_bytes,
            src_row_strides=strides,
            dst_row_strides=strides,
        )
        compact_window_rows(
            payload_addresses,
            payload_rows,
            path,
            row_bytes=payload.shape[-1] * payload.element_size(),
        )
        gdn_replay_commit(
            payload[None],
            params,
            state_addresses=_address(pool),
            state_row_strides=_ints([pool.stride(0)], torch.int64),
            read_indices=read[None],
            write_indices=dst[None],
            accepted_length=length,
            draft_token_num=16,
            geometry=(2, 4, 128, 128),
            num_householder=1,
            decay_lower_bound=None,
            request_mask=None,
            selected_requests=None,
            state_dtype=pool.dtype,
            rows_aligned=True,
            solution="triton",
        )
        key = gdn_l2norm(k[:, nodes].float(), 1e-6)
        _, states = torch_gdn_recurrence(
            key,
            key,
            v[:, nodes],
            gdn_gate(a[:, nodes].float(), bias, log_a),
            b[:, nodes].float().sigmoid(),
            before[old : old + 1],
            scale=1.0,
            parents=None,
            compute_dtype=torch.float32,
        )
        assert torch.equal(conv, expected_conv)
        assert torch.equal(pool[[0, old]], before[[0, old]])
        torch.testing.assert_close(
            pool[new].float(), states[0, -1].bfloat16().float(), rtol=0.02, atol=1e-3
        )
        before.copy_(pool)
        read.fill_(new)
        for tensor in (k, v, a, b, windows):
            tensor.normal_(std=0.125, generator=rng)


class _QsaWorkspace:
    """Single-layer verify staging and page tables without the runtime allocator."""

    def __init__(self, keys):
        self.raw_cache = keys.new_zeros(6, 4, 1, 128)
        self.position_cache = torch.zeros((6, 3), dtype=torch.int64, device=keys.device)
        self.tree = SimpleNamespace()
        self.tree.compressed_cache = keys.new_full((3, 64, 1, 128), -8)
        self.raw_addresses = _address(self.raw_cache)
        self.position_addresses = _address(self.position_cache)
        self.tree.compressed_addresses = _address(self.tree.compressed_cache)
        self.token_k = keys.new_empty(1, 1, 16, 1, 128)
        self.tree.boundary_keys = keys.new_empty(1, 1, 16, 128)
        self.position_values = self.position_cache.new_empty(1, 16, 3)
        self.logical_positions = self.position_cache.new_empty(1, 16)
        self.recent_locs = torch.empty_like(self.logical_positions)
        self.tree.qsa_locs = torch.empty_like(self.logical_positions)


@_CASES
def test_tree_qsa_commit(start, paths):
    rng = torch.Generator(device="cuda").manual_seed(948)
    keys = torch.randn(16, 1, 128, device="cuda", generator=rng).bfloat16()
    w = _QsaWorkspace(keys)
    ring, blocks = [3, 1, 5, 2, 4], [2, 1]
    rtable, qtable = _ints([ring]), _ints([blocks])
    angle = torch.arange(320, device="cuda")[:, None] * torch.linspace(
        0.2, 1.1, 32, device="cuda"
    )
    rope = torch.cat([angle.cos(), angle.sin()], dim=1)
    weight = keys.new_ones(128)

    def stage(prefix, mask, positions):
        tree, (logical, req, qloc, rloc, _) = tree_metadata(
            mask, prefix, 16, 16, qtable, rtable, 256, 64, 4, 512
        )
        pos = positions[:, None].expand(-1, 3)
        w.tree.qsa_locs[0].copy_(qloc)
        compress_tree_keys(
            keys,
            logical,
            req,
            rloc,
            w.raw_cache,
            pos,
            w.position_cache,
            weight,
            1e-6,
            rope,
            qloc,
            64,
            4,
            stage_verify_buffers=(
                w.token_k[0],
                w.position_values,
                w.logical_positions,
                w.recent_locs,
            ),
            tree=tree,
            tree_raw=keys,
            tree_rope=pos,
            boundary_keys=w.tree.boundary_keys[0, 0],
        )

    raw, headers = w.raw_cache.clone(), w.position_cache.clone()
    compressed = w.tree.compressed_cache.clone()
    before = compressed.clone()
    # Start on a quartet boundary. A partial quartet left at the end of
    # one replay must be completed from committed raw keys on the next.
    history = []
    for nodes, path, length in _replays(start, paths, stage):
        assert torch.equal(w.raw_cache, raw)
        assert torch.equal(w.position_cache, headers)
        assert torch.equal(w.tree.compressed_cache, before)
        commit_tree_keys(w, path, length, 64)
        for depth, node in enumerate(nodes):
            pos = start + len(history)
            history.append(keys[node, 0].float())
            if depth >= len(nodes) - 4:
                page = ring[pos // 64]
                raw[page, pos % 4] = keys[node]
                if pos % 4 == 0:
                    headers[page].fill_(pos)
            if pos % 4 == 3:
                x = torch.stack(history[-4:]).mean(0)
                x *= torch.rsqrt(x.square().mean() + 1e-6)
                a, b = x[:32], x[32:64]
                c, s = rope[pos - 3].chunk(2)
                y = torch.cat([a * c - b * s, a * s + b * c, x[64:]])
                compressed[blocks[pos // 256], pos % 256 // 4, 0] = y
        assert torch.equal(w.raw_cache, raw)
        assert torch.equal(w.position_cache, headers)
        torch.testing.assert_close(
            w.tree.compressed_cache.float(), compressed.float(), rtol=0.008, atol=1e-5
        )
        before.copy_(w.tree.compressed_cache)
        keys.normal_(generator=rng)
