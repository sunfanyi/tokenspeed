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


"""Check one TP rank's tree verify against independent parent updates."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW"),
    reason="Requires PPU Gluon and FP8 MMA",
)


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_hc(rows):
    from tokenspeed_kernel_ppu.ops.monokernel.hc import mixer_2560 as mixer
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(340)

    def val(*shape):
        return (torch.randn(shape, device=device, generator=gen) * 0.03).bfloat16()

    x = val(rows, 10240)
    norm, down, up, gate = val(10240), val(320, 10240), val(10240, 320), val(4, 10240)
    weights = FlashNext.pack_hc(
        {
            "hc_norm.weight": norm,
            "input_mix_weight_down.weight": down,
            "input_mix_weight_up.weight": up,
            "block_inject_weight.weight": gate,
        },
        "",
        device,
        True,
    )
    c = torch.zeros(64, device=device, dtype=torch.int32)
    scratch = FlashNext.allocate_scratch(device, rows)
    mixer[(132,)](
        c,
        x,
        weights,
        scratch,
        rows,
        10240,
        0,
        False,
        num_warps=4,
        launch_cooperative_grid=True,
        extern_libs=SYNC_LIBS,
    )
    z = x.float().view(rows, 4, 2560)
    inv = torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
    v = ((z * inv).flatten(1) * (1 + norm.float())).bfloat16().float()
    low = (v @ (down.float().T * 0.25)).bfloat16().float()
    act = torch.nn.functional.silu(low).bfloat16().float()
    scale = (act @ up.float().T).bfloat16().float().sigmoid()
    reference = (v * scale).view(rows, 4, 2560).mean(1)
    inject = (v @ (gate.float().T * 0.25)).bfloat16().float().sigmoid() * 2
    torch.testing.assert_close(scratch.inject, inject, rtol=0.01, atol=0.001)
    diff = (reference - scratch.mixed.float()).norm() / reference.norm()
    assert diff < 0.004
