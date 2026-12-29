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

"""PPU row-count specializations must not compile on the first live request."""

import pytest
import torch
from tokenspeed_kernel.ops.conv import BankedConvReplayPayload
from tokenspeed_kernel.ops.conv.triton import (
    _causal_conv1d_update_kernel,
    triton_causal_conv1d_update,
)
from tokenspeed_kernel.ops.quantization.triton import (
    _fp8_token_quantize_kernel,
    fp8_quantize_per_token,
)
from tokenspeed_kernel.ops.residual.triton import (
    _launch_projection_epilogue,
    _projection_epilogue_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_warmup_covers

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


def _check_boundary(kernel, run, small, large):
    def warm(rows):
        with kernel_warmup(enabled=True):
            run(rows)

    for rows in (small, large):
        assert_warmup_covers((kernel,), lambda n=rows: warm(n), run, (small, large))


def test_projection_and_quantization_warmup():
    x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    projected = x.new_empty((1024, 264)).normal_()

    def quant(n):
        return fp8_quantize_per_token(x[:n])

    def epilogue(n):
        return _launch_projection_epilogue(projected[:n, :260], 256, 4, 0.5)

    for kernel, run, small, large in (
        (_fp8_token_quantize_kernel, quant, 4095, 4096),
        (_projection_epilogue_kernel, epilogue, 1023, 1024),
    ):
        _check_boundary(kernel, run, small, large)
        # Changing the number of warps must preserve every shared row, including
        # the exact FP8 codes and FP32 scales at the dispatch boundary.
        for before, after in zip(run(small), run(large), strict=True):
            assert torch.equal(
                before.view(torch.uint8), after[:small].view(torch.uint8)
            )


def test_unaligned_contiguous_token_quantization():
    storage = torch.randn(4096 * 2048 + 1, device="cuda", dtype=torch.bfloat16)
    x = storage[1:].view(4096, 2048)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    for ref, actual in zip(
        fp8_quantize_per_token(x.clone()), fp8_quantize_per_token(x), strict=True
    ):
        assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))


def test_banked_conv_warmup_and_tap_order():
    channels, steps = 1024, 4
    x = torch.randn(16, steps, channels, device="cuda", dtype=torch.bfloat16)
    taps = x.new_empty((channels, 4)).normal_()
    strided = x.new_zeros((channels, 8))
    strided[:, ::2].copy_(taps)
    state = x.new_empty((16, channels, 3)).normal_()
    ids = torch.arange(16, device=x.device, dtype=torch.int32)
    previous = ids.clone()
    previous[0] = -1
    steps_taken = ids % steps + 1
    bank = ids[1:2]
    scratch = x.new_empty((2, 16, 6, channels)).normal_()
    gate_a = x.new_empty((16 * steps, 4)).normal_()
    gate_b = x.new_empty((16 * steps, 8)).normal_()
    payload = x.new_empty((2, 16 * steps, 768 + 4 + 8))

    def run(n, weight=taps):
        count = n * steps
        y = torch.empty_like(x[:n])
        triton_causal_conv1d_update(
            x[:n].transpose(1, 2),
            state,
            weight,
            activation="silu",
            conv_state_indices=ids[:n],
            parent_indices=None,
            ready_history_row_step=None,
            out=y.transpose(1, 2),
            replay_payload=BankedConvReplayPayload(
                payload[0, :count],
                gate_a[:count],
                gate_b[:count],
                bank,
                payload.stride(0),
                windows=(scratch, previous[:n], steps_taken),
            ),
        )
        return y, payload[1, :count].clone(), scratch[1, :n].clone()

    _check_boundary(_causal_conv1d_update_kernel, run, 15, 16)
    for n in (15, 16):
        expected = run(n, strided[:, ::2])
        scratch[1].fill_(float("nan"))
        payload[1].fill_(float("nan"))
        for ref, actual in zip(expected, run(n), strict=True):
            assert torch.equal(ref, actual)
