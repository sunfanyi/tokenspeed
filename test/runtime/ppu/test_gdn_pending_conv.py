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

"""Exercise deferred GDN convolution windows through the real PPU commit path."""

import pytest
import torch
from tokenspeed_kernel.ops.conv import (
    BankedConvReplayPayload,
    causal_conv1d_raw_windows_supported,
    causal_conv1d_update,
    commit_tree_conv_windows,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
    GdnPendingState,
)


def _addresses(tensor):
    return torch.tensor(
        [layer.data_ptr() for layer in tensor], device="cuda", dtype=torch.uint64
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_ppu),
    reason="requires PPU GDN replay",
)
@pytest.mark.parametrize("capture,taps", [(False, 2), (True, 3)])
def test_pending_conv_windows(capture, taps):
    layers, capacity, batch, tokens, pages = 2, 3, 2, 4, 8
    h, hv, dim = 2, 4, 128
    channels = (2 * h + hv) * dim
    dtype = torch.bfloat16

    def zeros(*shape, dt=dtype):
        return torch.zeros(shape, dtype=dt, device="cuda")

    # Interleave layers in the committed pool, with dense per-layer scratch.
    state = zeros(layers, pages, hv, dim, dim)
    conv = zeros(pages, layers, channels, taps).transpose(0, 1)
    assert causal_conv1d_raw_windows_supported(conv[0], dtype, tree=False)
    assert not causal_conv1d_raw_windows_supported(conv[0], torch.float32, tree=False)
    conv[:, 1:].random_(0, 5)
    logical = conv.clone()
    initial = conv.clone()
    scratch = zeros(layers, capacity * (tokens + 1), channels, taps)
    pending = GdnPendingState(
        zeros(layers, capacity * tokens, (h + hv) * dim + 2 * hv),
        zeros(layers, 2, hv, dt=torch.float32),
        request_slot_count=pages,
        verify_width=tokens,
        state_dtype=dtype,
        geometry=(h, hv, dim, dim),
        state_addresses=_addresses(state),
        state_row_strides=torch.full((layers,), state.stride(1), device="cuda"),
        rows_aligned=True,
        group_indices=zeros(layers, dt=torch.long),
        conv_tables=(
            _addresses(scratch),
            _addresses(conv),
            torch.full((layers,), conv.stride(1) // 2, device="cuda"),
            taps,
        ),
    )
    pending.warmup()
    slots = zeros(batch, dt=torch.long)
    lengths = zeros(pages, dt=torch.int32)
    stopped = zeros(pages, dt=torch.bool)
    counts = zeros(batch, dt=torch.int32)
    reads, writes = zeros(2, layers, batch, dt=torch.int32)
    x = zeros(layers, batch, tokens, channels)
    out = torch.empty_like(x)
    weight = torch.tensor([0.5, -0.25, 1.0, 0.125], device="cuda", dtype=dtype)
    weight = weight[: taps + 1].repeat(channels, 1)
    gates = zeros(batch * tokens, hv)

    def step():
        pending.prepare(slots, lengths, enabled=True, reads=reads[:1])
        for i in range(layers):
            causal_conv1d_update(
                x[i].transpose(1, 2),
                conv[i],
                weight,
                activation="silu",
                conv_state_indices=reads[i],
                output_state_indices=None,
                parent_indices=None,
                ready_history_row_step=None,
                out=out[i].transpose(1, 2),
                replay_payload=BankedConvReplayPayload(
                    pending.payload[0, i, : batch * tokens],
                    gates,
                    gates,
                    pending.bank,
                    pending.payload.stride(0),
                    windows=(scratch[i], pending.rows[:batch], pending.current_steps),
                ),
            )
        pending.prepare_acceptance(stopped, lengths)
        pending.accept(counts, read_indices=reads, write_indices=writes)

    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            step()
            with torch.cuda.graph(graph, stream=stream):
                step()
        torch.cuda.current_stream().wait_stream(stream)

    def run(ids, src, dst, accepted, stop=None):
        slots.copy_(torch.tensor(ids))
        reads.copy_(torch.tensor(src))
        writes.copy_(torch.tensor(dst))
        counts.copy_(torch.tensor(accepted))
        stopped.zero_()
        if stop is not None:
            stopped[stop] = True
        x.random_(0, 9).sub_(4)
        if capture:
            graph.replay()
        else:
            step()

        # Compare every verify token with convolution over the *logical* prefix.
        raw = torch.cat((logical[:, src].transpose(2, 3), x), dim=2)
        y = (raw.unfold(2, taps + 1, 1).float() * weight.float()).sum(-1)
        torch.testing.assert_close(out, torch.nn.functional.silu(y).to(dtype))
        for row, (page, n) in enumerate(zip(dst, accepted)):
            logical[:, page] = raw[:, row, n : n + taps].transpose(1, 2)
        lengths.index_add_(0, slots, counts)

    run([1, 2], [1, 2], [1, 2], [1, 4])
    run([2, 1], [2, 1], [2, 1], [2, 3])
    assert torch.equal(conv, initial)
    run([1, 3], [1, 3], [1, 3], [1, 3])  # Replacing slot 2 flushes only its page.
    assert torch.equal(conv[:, 2], logical[:, 2])
    assert torch.equal(conv[:, [1, 3]], initial[:, [1, 3]])
    pending.materialize(slots[1:])
    assert torch.equal(conv[:, 3], logical[:, 3])
    assert torch.equal(conv[:, 1], initial[:, 1])
    # A page change and an early stop must both commit immediately.
    run([3, 1], [3, 1], [5, 1], [1, 2], stop=1)
    assert torch.equal(conv, logical)
    run([2, 3], [2, 5], [2, 5], [3, 4])
    # A changed frontier or a different source page invalidates prior ownership.
    previous = logical.clone()
    lengths[3] += 1
    run([3, 2], [5, 6], [5, 6], [2, 1])
    assert torch.equal(conv, previous)
    pending.prepare(slots, lengths, enabled=False, reads=None)
    assert torch.equal(conv, logical)


@pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU tree verify")
@pytest.mark.parametrize("nodes,taps", [(7, 2), (16, 3)])
def test_tree_conv_reconstructs_only_accepted_ancestors(nodes, taps):
    channels = 1024
    device = "cuda"
    parents = [-1] + [(i - 1) // 2 for i in range(1, nodes)]
    paths = [[0], [0, 2], [0, 2, 6]]
    if nodes == 16:
        paths.append([0, 2, 6, 14])
    batch = len(paths)
    path = torch.tensor(
        [p + [-1] * (nodes - len(p)) for p in paths], device=device, dtype=torch.int32
    )
    steps = (path >= 0).sum(1, dtype=torch.int32)
    parent = torch.tensor([parents] * batch, device=device, dtype=torch.int32)
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    dst = read + batch
    pool = torch.randn(
        1, 2 * batch + 1, channels, taps, device=device, dtype=torch.bfloat16
    )
    assert causal_conv1d_raw_windows_supported(pool[0], pool.dtype, tree=True)
    before = pool.clone()
    x = torch.randn(batch, nodes, channels, device=device, dtype=pool.dtype)
    weights = torch.randn(channels, taps + 1, device=device, dtype=pool.dtype)
    scratch = pool.new_empty(1, batch * (nodes + 1), channels, taps)
    grid = torch.arange(batch * (nodes + 1), device=device, dtype=torch.int32).view(
        batch, -1
    )
    y = causal_conv1d_update(
        x.transpose(1, 2),
        pool[0],
        weights,
        activation="silu",
        conv_state_indices=read,
        output_state_indices=grid[:, 1:],
        parent_indices=parent,
        ready_history_row_step=None,
        tree_scratch=scratch[0],
    )
    assert torch.equal(pool, before)
    reference = torch.empty_like(scratch[0])
    reference[:: nodes + 1] = before[0, 1 : batch + 1]
    expected = causal_conv1d_update(
        x.transpose(1, 2),
        reference,
        weights,
        activation="silu",
        conv_state_indices=grid[:, 0].contiguous(),
        output_state_indices=grid[:, 1:],
        parent_indices=parent,
        ready_history_row_step=None,
    )
    assert torch.equal(y, expected)
    commit_tree_conv_windows(
        _addresses(scratch),
        _addresses(pool),
        torch.tensor([pool.stride(1) // 2], device=device),
        dst,
        steps,
        path,
        channels=channels,
        taps=taps,
    )
    for i, accepted in enumerate(paths):
        history = before[0, i + 1].T
        before[0, i + 1 + batch] = torch.cat((history, x[i, accepted]))[-taps:].T
    assert torch.equal(pool, before)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_ppu),
    reason="requires PPU GDN replay",
)
@pytest.mark.parametrize("monokernel", [True, False])
def test_tree_commit_matches_verify_writer(monokernel):
    """Commit the three history taps at the final accepted node."""
    from dataclasses import replace
    from test.runtime.test_gdn_state_paging import _ContractPool, _mamba_config_pair
    from test.runtime.test_qwen35_gdn_replay import _tree_verify_inputs

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.registry import _gdn_linear_attn_backend
    from tokenspeed.runtime.utils.server_args import ServerArgs

    nodes, channels, device = 16, 1024, "cuda"
    config, spec = _mamba_config_pair(
        torch,
        heads=2,
        head_dim=128,
        spec_tokens=nodes,
        max_bs=1,
        device=device,
        replay_ssm=True,
        draft_tree=True,
    )
    linear = replace(config.component(LinearAttnConfig), num_v_heads=4)
    args = ServerArgs(model="unused", decode_monokernel=monokernel)
    backend = _gdn_linear_attn_backend(args, replace(config, components=(spec, linear)))
    conv = torch.zeros(3, channels, 3, device=device, dtype=torch.bfloat16)
    recurrent = conv.new_zeros((3, 4, 128, 128))
    backend.set_kv_pool(_ContractPool({0: ("linear_attention", conv, recurrent)}))
    backend.init_cuda_graph_state(1)
    tree = _tree_verify_inputs([[-1] + [(i - 1) // 2 for i in range(1, nodes)]])
    backend.bind_tree_verify(tree)
    backend.preallocate_verify_workspace(1, nodes)
    table = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    backend.refresh_decode_metadata(
        1,
        1,
        table[0, :1],
        torch.tensor([nodes + 4], dtype=torch.int32, device=device),
        forward_mode=ForwardMode.DECODE,
        block_tables={"linear_attention": table},
    )
    gates = torch.zeros(4, device=device, dtype=torch.float32)
    windows, dest, replay = backend.fused_verify_operands(0, gates, gates)
    replay.zero_()
    x = torch.randn(1, nodes, channels, device=device, dtype=conv.dtype)
    accepted = [0, 2, 6, 14]
    expected = x[0, accepted[-3:]].T
    if monokernel:
        # The fused verifier writes three history taps per node.
        windows.fill_(-9)
        windows[dest[accepted[-1]].long()] = expected
    else:
        # The unfused verifier stores raw inputs in the same allocation.
        causal_conv1d_update(
            x.transpose(1, 2),
            conv,
            conv.new_ones((channels, 4)),
            activation="silu",
            conv_state_indices=table[0, :1],
            output_state_indices=dest.view(1, nodes),
            ready_history_row_step=None,
            parent_indices=tree.parent,
            tree_scratch=windows,
        )
    path = torch.tensor(
        [accepted + [-1] * (nodes - len(accepted))], dtype=torch.int32, device=device
    )
    steps = torch.tensor([len(accepted)], dtype=torch.int32, device=device)
    backend.commit_verified_state(steps, accepted_path=path)
    assert torch.equal(conv[2], expected)
    assert torch.count_nonzero(conv[:2]).item() == 0
