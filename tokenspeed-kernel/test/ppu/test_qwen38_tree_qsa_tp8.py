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

"""Exercise the three local Q heads and the final wave of Qwen3.8 TP8 O tiles."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW"),
    reason="Requires PPU Gluon and FP8 MMA",
)


@pytest.mark.parametrize(
    "mode", ["verify", "lane", "catchup", "chain", "chain_catchup", "single"]
)
def test_qwen38_qsa(mode):
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext, PagedCache
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.qsa import attention_2560 as attention
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    @gluon.jit
    def run(c, w, cache, t, selected, ROWS: gl.constexpr, DRAFT: gl.constexpr):
        first = gl.load(selected)
        live: gl.constexpr = 1 if DRAFT and cache.tree is None else ROWS
        base = gl.load(cache.seq_lens) - first - live
        attention(c, w, cache, t, base, first, ROWS, DRAFT)

    tree = mode in ("verify", "lane")
    draft = mode not in ("verify", "chain")
    rows = 16 if mode in ("verify", "catchup") else (1 if mode == "single" else 4)
    live = 1 if draft and not tree else rows
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(378)
    capacity = 4608
    t = FlashNext.allocate_scratch(device, max(4, rows))
    c = torch.zeros(64, device=device, dtype=torch.int32)

    def rand(*shape):
        return torch.randn(shape, device=device, generator=rng).bfloat16()

    def pages(width):
        return torch.arange(capacity // width, 0, -1, dtype=torch.int32, device=device)

    def pack(x):
        return pack_matrix(
            x.bfloat16() if draft else x.to(torch.float8_e4m3fn).view(torch.uint8)
        )

    # The projection cycles through all 768 input columns, including the
    # last 512 output columns produced after the first 128 CTA tiles.
    columns = torch.arange(2560, device=device)
    gather = (17 * columns + 113) % 768
    output = torch.zeros(2560, 768, device=device)
    output[columns, gather] = 1
    w = (
        pack(torch.eye(2048, 2560, device=device)),
        None if draft else torch.ones(2048, device=device),
        pack(output),
        None if draft else torch.ones(2560, device=device),
        pack_matrix(torch.eye(640, 2560, device=device).bfloat16()),
        *(
            torch.zeros(n, device=device, dtype=torch.bfloat16)
            for n in (256, 256, 128, 128)
        ),
    )
    table, ring, blocks = pages(64), pages(64), pages(256)
    fields = (
        rand(capacity // 64 + 1, 4, 128),
        rand(capacity // 256 + 1, 64, 128),
        torch.zeros(capacity // 64 + 1, 3, dtype=torch.int64, device=device),
    )
    k, v = (
        rand(capacity + 64, 256).to(torch.float8_e4m3fn).view(torch.uint8)
        for _ in range(2)
    )
    rope = torch.zeros(capacity, 64, device=device)
    rope[:, :32] = 1.0
    own = torch.arange(rows, dtype=torch.int32, device=device)
    paths = [[i] for i in range(rows)]
    if mode == "chain":
        paths = [list(range(i + 1)) for i in range(rows)]
    elif not draft:
        for i in range(1, rows):
            paths[i] = paths[(i - 1) // 2] + [i]
    path = torch.tensor(
        [p + [0] * (16 - len(p)) for p in paths], dtype=torch.int32, device=device
    )
    grid = (
        144
        if draft
        and torch.cuda.get_device_properties(device).multi_processor_count >= 36
        else 132
    )
    cases = [(63, 0), (2050, 0), (4095, 0)]
    if mode == "single":
        cases = [(63, 0), (2051, 0), (4095, 0)]
    if mode == "catchup":
        cases = [(4091, 7)]
    if mode == "chain_catchup":
        cases = [(63, 0), (2050, 1), (4095, 2), (4093, 3)]
    for start, first in cases:
        prefix = c.new_tensor([start])
        logical = (
            start + own.long()
            if not tree
            else torch.tensor([start + len(p) - 1 for p in paths], device=device)
        )
        pos = logical[None].expand(3, -1)
        loc = start + own.long()
        slots = table[loc // 64].long() * 64 + loc % 64
        old = v[slots].clone()
        cache = PagedCache(
            prefix + (16 if tree else first + live),
            table,
            ring,
            blocks,
            k,
            v,
            pos,
            rope,
            (
                rand(16, 128),
                logical.new_zeros((16, 3)),
                logical.new_full((max(4, rows),), -1),
                slots.clone(),
            ),
            fields,
            (64, capacity, pos.stride(0), *(a.stride(0) for a in fields)),
            torch.empty(max(4, rows), capacity // 4, device=device),
            capacity // 4,
            (path, prefix, logical, rand(16, 128), own, 16) if tree else None,
        )
        cache.check(device, rows, draft=draft)
        staged, _, tags, _ = cache.staging
        if mode == "single":
            # The preceding speculative positions occupy the private ring.
            # The compressed key must use them instead of stale page data.
            tags[:3] = torch.arange(start - 3, start, device=device)
        x = t.mixed[:rows]
        x.copy_(torch.randint(-8, 9, x.shape, generator=rng, device=device) / 8)
        x[:, -1] = 448
        t.local.fill_(float("nan"))
        run[(grid,)](
            c,
            w,
            cache,
            t,
            c.new_tensor([first]),
            rows,
            draft,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        written = first + live
        torch.testing.assert_close(
            v[slots[:written]],
            x[:written, 1792:2048].to(torch.float8_e4m3fn).view(torch.uint8),
        )
        torch.testing.assert_close(v[slots[written:]], old[written:])
        if mode == "single":
            torch.testing.assert_close(staged[3], x[0, 512:640])
            assert tags[3].item() == start
            key = staged[:4].float().mean(0)
            key *= torch.rsqrt(key.square().mean() + 1e-6)
            compressed = fields[1][blocks[start // 256], start % 256 // 4]
            torch.testing.assert_close(
                compressed, key.bfloat16(), atol=0.015625, rtol=0.008
            )
        elif mode == "chain_catchup":
            assert (tags < 0).all()
            locs = loc[:written]
            torch.testing.assert_close(
                fields[0][ring[locs // 64], locs % 4], x[:written, 512:640]
            )
        elif mode == "chain":
            torch.testing.assert_close(staged[:4], x[:, 512:640])
            torch.testing.assert_close(tags, logical)
        q = t.queries.flatten()[: live * 768].view(live, 3, 256).float()
        gated = t.gated.flatten()[: live * 768].view(live, 768).float()
        for row in range(live):
            branch = list(range(first + 1)) if first else paths[row]
            visible = torch.cat(
                [
                    torch.arange(start, device=device),
                    start + torch.tensor(branch, device=device),
                ]
            )
            count = visible.numel()
            if (count if tree else start + written) >= 2052:
                offset = (21504 if live == 16 else 6144) + row * 512
                ids = t.indices[offset : offset + 512].long()
                scores = cache.scores[row, : count // 4]
                assert ids.unique().numel() == 512
                torch.testing.assert_close(
                    scores[ids].sort(descending=True).values, scores.topk(512).values
                )
                chosen = ids[:, None] * 4 + torch.arange(4, device=device)
                visible = torch.cat(
                    [visible[chosen].flatten(), visible[count // 4 * 4 :]]
                )
            physical = table[visible // 64].long() * 64 + visible % 64
            torch.testing.assert_close(t.slots[row, : physical.numel()], physical)
            key, value = [a[physical].view(torch.float8_e4m3fn).float() for a in (k, v)]
            prob = (q[row] @ key.T / 16).softmax(-1)
            gate = x[first + row, :1536].view(3, 512)[:, 256:].float().sigmoid()
            expected = ((prob @ value).bfloat16().float() * gate).flatten()
            assert (gated[row] - expected).norm() < 0.007 * expected.norm()
        projected = gated[:, gather].cpu()
        if not draft:
            # Match gl.div_rn with tensor/tensor FP32 division. A reciprocal
            # approximation can move an exact E4M3 midpoint to the next bin.
            peak = gated.cpu().abs().amax(dim=1, keepdim=True)
            limit = torch.full_like(peak, 448.0)
            projected = (projected * (limit / peak)).to(torch.float8_e4m3fn).float() * (
                peak / limit
            )
        torch.testing.assert_close(
            t.local[:live].float().cpu(), projected, rtol=0, atol=0
        )
