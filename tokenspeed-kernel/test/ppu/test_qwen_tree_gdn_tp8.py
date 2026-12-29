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


"""Check both Qwen TP8 GDN layouts against independent parent updates."""

import pytest
import torch

_ON_PPU = torch.cuda.is_available() and torch.cuda.get_device_name().startswith("ZW")
pytestmark = pytest.mark.skipif(not _ON_PPU, reason="Requires PPU Gluon and FP8 MMA")

if _ON_PPU:
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.gdn import delta_2048, delta_2560
    from tokenspeed_kernel_ppu.ops.monokernel.primitives import (
        _gdn_head_channels,
        _gdn_head_sum_squares,
    )

    @gluon.jit
    def verify(
        c,
        w,
        state,
        scratch,
        down,
        hidden: gl.constexpr,
        rows: gl.constexpr,
        block_norm: gl.constexpr,
        wide_tree: gl.constexpr,
    ):
        if hidden == 2048:
            delta_2048(
                c, w, state, scratch, down, block_norm=block_norm, wide_tree=wide_tree
            )
        else:
            delta_2560(c, w, state, scratch, down, ROWS=rows, wide_tree=wide_tree)

    @gluon.jit
    def _check_sum_squares(values, reference, result, HEADS: gl.constexpr):
        row = gl.program_id(0) * HEADS
        original: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
        h = row + gl.arange(0, HEADS, layout=gl.SliceLayout(1, original))
        d = gl.arange(0, 128, layout=gl.SliceLayout(0, original))
        z = gl.load(values + h[:, None] * 128 + d[None, :]).to(gl.float32)
        gl.store(reference + h, gl.sum(z * z, 1))

        warp: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        head = row + gl.arange(0, HEADS, layout=gl.SliceLayout(1, warp))
        ch = _gdn_head_channels(gl.arange(0, 128, layout=gl.SliceLayout(0, warp)))
        data = gl.load(values + head[:, None] * 128 + ch[None, :]).to(gl.float32)
        gl.store(result + head, _gdn_head_sum_squares(data))


@pytest.mark.parametrize("heads", [4, 8])
def test_gdn_normalization_order(heads):
    # Rounding a normalized result to BF16 can hide an FP32 reduction drift.
    gen = torch.Generator(device="cuda").manual_seed(75)
    x = torch.randn((8192, 128), device="cuda", generator=gen).bfloat16()
    reference = torch.empty(x.shape[0], device=x.device)
    actual = torch.full_like(reference, float("nan"))
    _check_sum_squares[(x.shape[0] // heads,)](x, reference, actual, heads, num_warps=4)
    assert torch.equal(actual, reference)


def _reference(x, weights, history, initial, parents):
    heads = initial.shape[0]
    windows, states, outputs, records = [], [], [], []
    for t, p in enumerate(parents):
        past = windows[p] if p >= 0 else history
        inputs = torch.cat((past, x[t, : history.shape[0], None]), dim=1)
        windows.append(inputs[:, 1:])
        product = (inputs.float() * weights[5]).bfloat16().float()
        z = torch.nn.functional.silu(product.sum(1)).bfloat16()
        b, a = x[t, : 2 * heads].chunk(2)
        records.append(torch.cat((z[256:], a, b)))

        q, k, v = z.float().split((256, 256, heads * 128))
        q, k = [
            vec * torch.rsqrt(vec.square().sum(1, keepdim=True) + 1e-6)
            for vec in (q.view(2, 128), k.view(2, 128))
        ]
        q = q.repeat_interleave(heads // 2, dim=0) / 128**0.5
        k = k.repeat_interleave(heads // 2, dim=0)
        decay = torch.exp(
            -weights[7].exp() * torch.nn.functional.softplus(a.float() + weights[8])
        )
        s = (states[p] if p >= 0 else initial.float()) * decay[:, None, None]
        error = v.view(heads, 128) - (s * k[:, None]).sum(-1)
        delta = error * b.float().sigmoid()[:, None]
        states.append(s + delta[:, :, None] * k[:, None])
        outputs.append((states[-1] * q[:, None]).sum(-1).flatten())
    return torch.stack(windows), torch.stack(records), torch.stack(outputs).bfloat16()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("hidden", "rows", "block_norm", "wide"),
    [
        (2048, 4, False, False),
        (2048, 4, True, False),
        (2048, 16, False, False),
        (2048, 16, False, True),
        (2560, 4, False, False),
        (2560, 6, False, False),
        (2560, 16, False, False),
        (2560, 16, False, True),
    ],
)
def test_gdn_tree_replay_and_history(dtype, hidden, rows, block_norm, wide):
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import tp8
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    # Identity projections and an exact unit quantizer scale isolate the
    # state updates from rounding differences in the GEMM reference.
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(97)
    plan = tp8.for_hidden_size(hidden)
    layout = plan.LAYOUT
    channels = layout.conv_channels
    heads = layout.value_heads
    qkvz = channels + layout.value_channels
    t = plan.allocate_scratch(dev, rows)
    x = t.mixed
    x.copy_(torch.randint(-8, 9, x.shape, device=dev, generator=rng).float() / 8)
    x[:, -1] = 448
    # Distinct coefficients expose any permutation of taps or channels
    # in the vectorized filter load. Keep each coefficient exact in BF16.
    filters = torch.randint(-8, 9, (channels, 4), device=dev, generator=rng)
    projection = torch.eye(qkvz, hidden, device=dev).to(torch.float8_e4m3fn)
    w = (
        tp8.pack_matrix(projection.view(torch.uint8)),
        torch.ones(qkvz, device=dev),
        tp8.pack_matrix(
            torch.zeros((hidden, layout.value_channels), dtype=torch.uint8, device=dev)
        ),
        torch.ones(hidden, device=dev),
        torch.eye(2 * heads, hidden, device=dev).bfloat16(),
        filters.float() / 8,
        torch.ones(128, dtype=torch.bfloat16, device=dev),
        torch.linspace(-3, 0, heads, device=dev),
        torch.linspace(-1, 1, heads, device=dev),
    )
    c = torch.zeros(64, dtype=torch.int32, device=dev)
    down = torch.empty(
        (4 * hidden, layout.hc_rank + 16), dtype=torch.bfloat16, device=dev
    )
    parents = torch.arange(-1, rows - 1, device=dev, dtype=torch.int32)
    masks = (2 << torch.arange(rows, device=dev, dtype=torch.int64)) - 1
    # A padded row stride catches stores that assume compact replay rows.
    stride = (layout.replay_width + 15) // 16 * 16
    replay = torch.zeros((rows, stride), dtype=torch.bfloat16, device=dev)
    state = plan.DeltaState(
        torch.randn((4, channels, 3), device=dev, generator=rng).bfloat16()[::2],
        torch.randn((4, heads, 128, 128), device=dev, generator=rng).to(dtype)[::2],
        torch.ones(1, dtype=torch.int32, device=dev),
        torch.zeros((34, channels, 3), dtype=torch.bfloat16, device=dev)[::2],
        torch.arange(rows, 0, -1, device=dev, dtype=torch.int32),
        replay[:, : layout.replay_width],
        (parents, masks) if rows == 16 else None,
    )
    history, initial = state.conv[1].clone(), state.state[1].clone()

    def run():
        verify[(132,)](
            c,
            w,
            state.kernel_args(chain_rows=rows),
            t,
            down,
            hidden=hidden,
            rows=rows,
            block_norm=block_norm,
            wide_tree=wide,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    trees = (
        list(range(-1, 15)),
        [-1] + [0] * 15,
        [-1, 0, 0, 0, 0, 1, 3, 4, 5, 5, 6, 9, 9, 10, 11, 13],
        [-1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 12, 14],
    )
    for tree in trees if rows == 16 else (list(range(-1, rows - 1)),):
        ancestors = []
        for i, p in enumerate(tree):
            ancestors.append((1 << i) | (ancestors[p] if p >= 0 else 0))
        parents.copy_(torch.tensor(tree, device=dev, dtype=parents.dtype))
        masks.copy_(torch.tensor(ancestors, device=dev, dtype=masks.dtype))
        state.replay.fill_(float("nan"))
        t.recurrent.fill_(float("nan"))
        graph.replay()
        windows, records, outputs = _reference(x, w, history, initial, tree)
        torch.testing.assert_close(
            state.windows[state.destinations], windows, atol=0, rtol=0
        )
        torch.testing.assert_close(state.replay, records, atol=0, rtol=0.008)
        torch.testing.assert_close(t.recurrent, outputs, atol=5e-4, rtol=0.008)
        torch.testing.assert_close(state.conv[1], history, atol=0, rtol=0)
        torch.testing.assert_close(state.state[1], initial, atol=0, rtol=0)

    # A padded verification has no committed state or output windows.
    before = state.windows.clone()
    state.page.fill_(-1)
    state.destinations.fill_(-1)
    state.replay.fill_(float("nan"))
    t.recurrent.fill_(float("nan"))
    graph.replay()
    _, records, outputs = _reference(
        x, w, torch.zeros_like(history), torch.zeros_like(initial), tree
    )
    torch.testing.assert_close(state.windows, before, atol=0, rtol=0)
    torch.testing.assert_close(state.replay, records, atol=0, rtol=0.008)
    torch.testing.assert_close(t.recurrent, outputs, atol=5e-4, rtol=0.008)
