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

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import gdn_chain_verify, gdn_decode_mtp
from tokenspeed_kernel.ops.attention.gdn.triton import _gdn_tree_verify_chunked_kernel
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize(
    ("width", "dimension"), [(1, 128), (3, 128), (4, 128), (4, 256)]
)
def test_chain_verify_short_rows_preserve_results_across_value_tiles(
    device, width, dimension
):
    """A whole batch and its two halves read the same pages across the large tier."""
    batch = 16
    heads, value_heads = 8, 24
    generator = torch.Generator(device=device).manual_seed(31)

    def random_tensor(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    q, k = [
        random_tensor((batch, width, heads, dimension), torch.bfloat16)
        for _ in range(2)
    ]
    v = random_tensor((batch, width, value_heads, dimension), torch.bfloat16)
    a, b = [random_tensor((batch, width, value_heads), torch.float32) for _ in range(2)]
    A_log, dt_bias = [random_tensor((value_heads,), torch.float32) for _ in range(2)]
    pool = random_tensor((batch + 1, value_heads, dimension, dimension), torch.bfloat16)
    pages = (
        torch.randperm(batch, device=device, dtype=torch.int32, generator=generator) + 1
    )
    pages[2] = -1

    def run(rows):
        return gdn_chain_verify(
            q[rows],
            k[rows],
            v[rows],
            a=a[rows],
            b=b[rows],
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=pool,
            num_householder=1,
            decay_lower_bound=None,
            initial_state_indices=pages[rows],
            scale=None,
            use_qk_l2norm=True,
            solution="triton",
        )

    halves = torch.cat([run(slice(0, 8)), run(slice(8, 16))])
    assert torch.equal(run(slice(None)), halves)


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
