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

"""Numerical and graph parity across PPU chunked tree value tiles."""

import pytest
import torch
from ops.test_attention_gdn import _make_decode_inputs, _tree_ancestors
from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp
from tokenspeed_kernel.ops.attention.gdn.triton import (
    _gdn_tree_verify_chunked_kernel,
    _launch_gdn_tree_verify_chunked,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize(
    "width,heads,linear",
    [
        (8, 2, False),
        (8, 4, True),
        (8, 6, False),
        (12, 6, True),
        (12, 8, False),
        (12, 16, True),
        (16, 4, False),
        (16, 8, True),
        (16, 16, False),
        (16, 32, True),
        (16, 32, False),
    ],
)
def test_shared_draw_ppu_tree_value_tile(width, heads, linear):
    """Check output and replay payload across launch grids and graph replay."""
    h = 2 if heads == 6 else max(2, heads // 2)
    q, k, v, a, b, A, dt, state = _make_decode_inputs(
        device="cuda",
        dtype=torch.bfloat16,
        T=width,
        batch=1,
        num_q_heads=h,
        num_v_heads=heads,
        head_dim=128,
        pool_size=1,
        state_dtype=torch.float32,
    )
    a, b = a.bfloat16(), b.bfloat16()
    saved = state.clone()
    parents = [-1] + [i - 1 if linear else (i - 1) // 2 for i in range(1, width)]

    def inputs(batch):
        return dict(
            q=q.repeat(batch, 1, 1, 1),
            k=k.repeat(batch, 1, 1, 1),
            v=v.repeat(batch, 1, 1, 1),
            a=a.repeat(batch, 1, 1),
            b=b.repeat(batch, 1, 1),
            A_log=A,
            dt_bias=dt,
            initial_state=state,
            initial_state_indices=torch.zeros(batch, device="cuda", dtype=torch.int32),
            scale=128**-0.5,
            decay_lower_bound=None,
            use_qk_l2norm=True,
            tree_ancestors=_tree_ancestors([parents] * batch, "cuda"),
            replay_payload=torch.empty(
                batch * width,
                h * 128 + heads * 130,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            retained=None,
            compile_only=False,
            draft_tree=True,
        )

    sms = current_platform().sm_count
    wide = inputs(1 + sms // (heads * 8))
    single = inputs(1)
    contiguous = _launch_gdn_tree_verify_chunked(**single)
    # Serving splits a packed projection into strided Q/K/V views.
    # Compare that launch against the contiguous, wider reference.
    packed = torch.cat((single["q"], single["k"], single["v"]), dim=2)
    single["q"], single["k"], single["v"] = packed.split((h, h, heads), dim=2)
    expected = _launch_gdn_tree_verify_chunked(**wide)[:1]
    expected_payload = wide["replay_payload"][:width]
    actual = _launch_gdn_tree_verify_chunked(**single)
    torch.testing.assert_close(contiguous, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        single["replay_payload"], expected_payload, rtol=0, atol=0
    )
    # Warm from a single request, then cross the full V tile and
    # multi-wave thresholds without compiling during graph capture.
    _launch_gdn_tree_verify_chunked(**{**inputs(1), "compile_only": True})
    for batch in (1 + sms // heads, 1 + 7 * sms // heads):
        large = inputs(batch)
        with assert_no_triton_compile(_gdn_tree_verify_chunked_kernel):
            output = _launch_gdn_tree_verify_chunked(**large)
        torch.testing.assert_close(output, expected.expand_as(output), rtol=0, atol=0)
        torch.testing.assert_close(
            large["replay_payload"], expected_payload.repeat(batch, 1), rtol=0, atol=0
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = _launch_gdn_tree_verify_chunked(**single)
    for _ in range(2):
        result.fill_(float("nan"))
        single["replay_payload"].fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            single["replay_payload"], expected_payload, rtol=0, atol=0
        )
    torch.testing.assert_close(saved, state, rtol=0, atol=0)


@pytest.mark.parametrize("nodes", [8, 10, 16])
@pytest.mark.parametrize("vheads", [4, 6])
def test_bf16_tree_verify_preserves_rows_across_key_tiles(device, nodes, vheads):
    """Splitting a warm large batch must preserve BF16 results and replay records."""
    heads, dim = 2, 128
    batch = 4 * (current_platform().sm_count // (4 * vheads) + 1)
    rng = torch.Generator(device=device).manual_seed(31)

    def rand(*shape):
        return (torch.randn(*shape, device=device, generator=rng) * 0.125).bfloat16()

    q, k = [rand(batch, nodes, heads, dim) for _ in range(2)]
    v = rand(batch, nodes, vheads, dim)
    a, b = [rand(batch, nodes, vheads) for _ in range(2)]
    log_a, bias = [rand(vheads).float() for _ in range(2)]
    # Leave a gap between pages and mask one request in the last split.
    pool = rand(batch + 1, vheads + 1, dim, dim)[:, :vheads]
    saved = pool.clone()
    pages = torch.arange(batch, 0, -1, dtype=torch.int32, device=device)
    pages[-1] = -1
    masks = [1]
    for i in range(1, nodes):
        masks.append(masks[(i - 1) // 2] | (1 << i))
    ancestors = torch.tensor([masks] * batch, dtype=torch.int64, device=device)

    def run(rows):
        bs = pages[rows].numel()
        replay = q.new_empty(bs * nodes, (heads + vheads) * dim + 2 * vheads)
        out = gdn_decode_mtp(
            q[rows],
            k[rows],
            v[rows],
            a=a[rows],
            b=b[rows],
            A_log=log_a,
            dt_bias=bias,
            initial_state=pool,
            num_householder=1,
            decay_lower_bound=None,
            initial_state_indices=pages[rows],
            tree_ancestors=ancestors[rows],
            pending_replay=None,
            replay_payload=replay,
            solution="triton",
        )
        return out, replay

    with kernel_warmup(enabled=True):
        expected, records = run(slice(None))
    with assert_no_triton_compile(_gdn_tree_verify_chunked_kernel):
        actual, payload = run(slice(1))
        pieces = [run(slice(i, i + 4)) for i in range(0, batch, 4)]
    assert torch.equal(payload, records[:nodes])
    assert torch.equal(actual, expected[:1])
    assert torch.equal(torch.cat([out for out, _ in pieces]), expected)
    assert torch.equal(torch.cat([data for _, data in pieces]), records)
    assert torch.equal(pool, saved)
