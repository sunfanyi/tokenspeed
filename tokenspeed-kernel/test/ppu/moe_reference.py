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

"""Numerical references shared by Qwen4 and Flash Next TP8 MoE tests."""

import torch
import torch.nn.functional as F


def routing(x, router, k):
    logits = (x.float()[:, None, :] * router.float()).sum(-1).bfloat16().float()
    values, ids = torch.sort(logits, dim=-1, descending=True, stable=True)
    return ids[:, :k], values[:, :k].softmax(-1)


def _values(device):
    return torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)


def unpack(packed, scales):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    signed = _values(packed.device)[(codes & 7).long()] * torch.where(
        codes < 8, 1.0, -1.0
    )
    return signed * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


def round_mx(x):
    groups = x.float().unflatten(-1, (-1, 32))
    maximum = groups.abs().amax(-1, keepdim=True).clamp_min(1.0e-10)
    scale = torch.exp2(torch.ceil(torch.log2(maximum / 6.0)))
    levels = _values(x.device)
    # The first minimum wins, so list the even mantissas first at exact ties.
    ordered = torch.cat((levels[::2], levels[1::2]))
    idx = ((groups.abs() / scale).unsqueeze(-1) - ordered).abs().argmin(-1)
    return (ordered[idx] * groups.sign() * scale).flatten(-2)


def _quantize_fp8(x):
    peak = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
    q = (x.float() * (448.0 / peak)).to(torch.float8_e4m3fn)
    # Match gl.div_rn. FP32 division by a scalar can multiply by a rounded
    # reciprocal and move the down projection across a BF16 rounding boundary.
    return q, (peak.double() / 448.0).float()


def shared_expert(x, w):
    from tokenspeed_kernel.ops.gemm import mm

    # Flash Next pads both projections to full tiles, but only the down
    # projection consumes the padded activation channels.
    q, scale = _quantize_fp8(x)
    weight = w.shared_up[: w.shared_up_scale.numel()]
    proj = (q.float()[:, None, :] * weight.float()).sum(-1) * scale * w.shared_up_scale
    gate, up = proj.bfloat16().float().chunk(2, dim=-1)
    mid = (F.silu(gate) * up).bfloat16()
    padded = F.pad(mid, (0, w.shared_down.shape[1] - mid.shape[1]))
    q, scale = _quantize_fp8(padded)
    # Use the production down GEMM because scalar FP32 sums round differently.
    shared = mm(
        q,
        w.shared_down.t(),
        A_scales=scale,
        B_scales=w.shared_down_scale[:, None],
        quant="fp8",
        out=torch.empty_like(x),
        solution="ppu",
    )
    factor = (x.float() * w.shared_gate.float()).sum(-1).sigmoid()
    return shared.float(), factor, q, scale
