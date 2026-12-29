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

"""Compare one rank's fused QSA with independently enumerated tree paths."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW"),
    reason="Requires PPU Gluon and FP8 MMA",
)


@pytest.mark.parametrize("rows", [1, 4])
def test_tree_int8_proposal_head(rows):
    """Compare all logits with independent integer dots, including the tail."""
    from tokenspeed_kernel_ppu.ops.monokernel.draft import (
        _tree_int8_head,
        _tree_int8_input,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(651)
    w = torch.randn((31040, 2048), device=device, generator=rng).bfloat16()
    w[0].zero_()
    w[-1].fill_(1)
    run = Qwen4.TP8Decode.__new__(Qwen4.TP8Decode)
    run.counter = torch.empty(1, device=device)
    head = run.prepare_int8_tree_head(w)
    codes = torch.empty((rows, 4096), dtype=torch.uint8, device=device)
    scales = torch.empty(rows, dtype=torch.float, device=device)
    logits = w.new_empty((rows, 31040))
    x = w.new_empty((rows, 2048))
    weight = (w.float() / head.scale[:, None]).round().cpu()
    assert weight.abs().max() == 127
    for it in range(3):
        x.normal_(generator=rng)
        if it == 1:
            x[0].fill_(1)
        elif it == 2:
            x[-1].zero_()
        logits.fill_(float("nan"))
        _tree_int8_input[(rows,)](x, codes, scales, rows, num_warps=4)
        _tree_int8_head[(243,)](
            codes, head.codes, scales, head.scale, logits, rows, num_warps=4
        )
        z = x.float()
        peak = z.abs().amax(1).clamp_min(1.0e-12)
        level = torch.full_like(peak, 127.0)
        torch.testing.assert_close(scales, peak / level, rtol=0, atol=0)
        z = z * (level / peak)[:, None]
        high = (z.abs() + 0.5).floor() * z.sign()
        residual = (z - high) * 128
        low = (residual.abs() + 0.5).floor() * residual.sign()

        def dot(v):
            # Each 512-wide partial is an exact integer even in FP32.
            parts = v.cpu().split(512, 1)
            return (
                sum((a @ b.T).int() for a, b in zip(parts, weight.split(512, 1)))
                .float()
                .to(device)
            )

        expected = (dot(high) + dot(low) / 128) * scales[:, None] * head.scale
        torch.testing.assert_close(logits, expected.bfloat16(), rtol=0, atol=0)


def test_tree_selector_boundary_and_ties():
    """Check both sides of the 64-candidate cutoff and the overflow tile."""
    from tokenspeed_kernel_ppu.ops.monokernel.indexer import select_2048 as select
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    grid = 144 if sms >= 36 else 132
    limit = grid // 4 * 512
    counter = torch.zeros(64, dtype=torch.int32, device=dev)
    ids = torch.empty((4, 512), dtype=torch.int32, device=dev)
    rng = torch.Generator().manual_seed(503)
    for count in (15500, limit, limit + 1):
        aux = torch.zeros(6144, dtype=torch.int32)
        scores = torch.full((4, count + 1), 4.0)
        scores[:, -1] = 200.0  # Outside the logical row.
        expected = []
        for row, size in enumerate((2, 63, 64, 65)):
            x = scores[row, :count]
            order = torch.randperm(count, generator=rng)
            n = 512 - size // 2
            x[order[:n]] = 110.0
            # All of these scores share their high 16 bits. Duplicate low
            # words and shuffle positions across every contributing CTA.
            x[order[n : n + size]] = 70.0 + (torch.arange(size) % 3) / 16
            digits = ((x.view(torch.int32) >> 16) - 0x4200).clamp(0, 255)
            base = 1024 + row * 256
            aux[base : base + 256] = torch.bincount(digits[digits > 0], minlength=256)
            cutoff = x.topk(512).values[-1]
            above = torch.where(x > cutoff)[0]
            ties = torch.where(x == cutoff)[0]
            expected.append(torch.cat((above, ties[: 512 - len(above)])))
        logical = torch.full((4,), count * 4 - 1, dtype=torch.int32, device=dev)
        select[(grid,)](
            counter,
            scores.to(dev),
            count + 1,
            count * 4,
            aux.to(dev),
            ids,
            4,
            logical,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        torch.testing.assert_close(ids.cpu(), torch.stack(expected).int())


def _paths(draft, alternate):
    # Siblings are deliberately interleaved. The first and last ancestors
    # can straddle a page and need not be adjacent physical slots.
    parents = (
        [-1] * 4 + [3, 1, 3, 2, 5, 5, 4, 7, 8, 11, 10, 8]
        if draft
        else [-1, 0, 0, 0, 0, 2, 1, 4, 5, 6, 5, 9, 10, 7, 11, 12]
    )
    if alternate:
        parents = (
            [-1] * 4 + [1, 3, 0, 2, 6, 4, 7, 7, 11, 9, 9, 10]
            if draft
            else [-1, 0, 0, 0, 0, 1, 3, 4, 5, 5, 6, 9, 9, 10, 11, 13]
        )
    paths = []
    for i, parent in enumerate(parents):
        paths.append((paths[parent] if parent >= 0 else []) + [i])
    return paths


def _rotate(x, angle):
    # Neox applies RoPE only to the first 64 channels. Text positions use
    # the same value on all three MRoPE axes.
    a, b = x[..., :32], x[..., 32:64]
    c, s = angle.chunk(2)
    return torch.cat([a * c - b * s, b * c + a * s, x[..., 64:]], dim=-1)


def _check_row(t, cache, i, path, start, keys):
    table, ring, blocks = cache.table, cache.ring, cache.blocks
    boundary = cache.tree[3]
    device = table.device
    count = start + len(path)
    visible = torch.cat(
        [torch.arange(start, device=device), start + torch.tensor(path, device=device)]
    )
    # The node completing a quartet must have averaged this specific branch,
    # including any raw keys that precede the speculative window.
    if count % 4 == 0:
        quartet = []
        for j in range(count - 4, count):
            if j < start:
                quartet.append(cache.fields[0][ring[j // 64], j % 4])
            else:
                quartet.append(keys[path[j - start]])
        x = torch.stack(quartet).float().mean(0)
        x *= torch.rsqrt(x.square().mean() + 1.0e-6)
        torch.testing.assert_close(
            boundary[path[-1]].float(),
            _rotate(x, cache.rope[count - 4]),
            atol=0.015,
            rtol=0.005,
        )

    if count >= 2052:
        b = torch.arange(start // 4, device=device)
        historical = cache.fields[1][blocks[b // 64].long(), b % 64]
        local = [path[4 * j + 3 - start] for j in range(start // 4, count // 4)]
        compressed = torch.cat([historical, boundary[local]])
        q = t.recurrent[i].view(4, 128).float()
        source = t.mixed[i, :512].view(4, 128).float()
        source *= torch.rsqrt(source.square().mean(-1, keepdim=True) + 1.0e-6)
        torch.testing.assert_close(
            q, _rotate(source, cache.rope[count - 1]), rtol=0.005, atol=0.015
        )
        expected = (q @ compressed.float().T).relu().sum(0)
        actual = cache.scores[i, : count // 4]
        torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.002)
        offset = 21504 if cache.pos.shape[1] == 16 else 6144
        indices = t.indices[offset + i * 512 : offset + (i + 1) * 512].long()
        assert indices.unique().numel() == 512
        torch.testing.assert_close(
            actual[indices].sort(descending=True).values, actual.topk(512).values
        )
        chosen = indices[:, None] * 4 + torch.arange(4, device=device)
        visible = torch.cat([visible[chosen].flatten(), visible[count // 4 * 4 :]])
    physical = table[visible // 64].long() * 64 + visible % 64
    torch.testing.assert_close(t.slots[i, : len(physical)], physical)
    assert (t.slots[i, len(physical) :] == -1).all()
    k, v = [x[physical].view(torch.float8_e4m3fn).float() for x in (cache.k, cache.v)]
    attn = (t.queries[i].view(2, 256).float() @ k.T / 16).softmax(-1)
    gate = t.mixed[i, :1024].view(2, 512)[:, 256:].float().sigmoid()
    expected = (attn @ v).bfloat16().float() * gate
    actual = t.gated[i].view(2, 256).float()
    assert (actual - expected).norm() < 0.006 * expected.norm()


@pytest.mark.parametrize("draft", [False, True])
def test_tree_qsa(draft):
    from tokenspeed_kernel.ops.attention.qsa.tree import tree_metadata
    from tokenspeed_kernel_ppu._triton import gluon
    from tokenspeed_kernel_ppu.ops.monokernel.layer import PagedCache, Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.qsa import attention_2048 as attention
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    @gluon.jit
    def verify(c, w, cache, t):
        attention(c, w, cache, t, 0, 0, 16, False)

    @gluon.jit
    def lane(c, w, cache, t):
        attention(c, w, cache, t, 0, 0, 4, True)

    d = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=d).manual_seed(8754)
    capacity = 131328
    rows = 4 if draft else 16
    pitch = capacity // 4
    t = Qwen4.allocate_scratch(d, rows)
    c = torch.zeros(64, device=d, dtype=torch.int32)

    def rand(*shape):
        return torch.randn(shape, device=d, generator=rng).bfloat16()

    def pages(size):
        return (
            torch.randperm(capacity // size, generator=rng, device=d, dtype=torch.int32)
            + 1
        )

    def matrix(n, k, fp8):
        x = torch.eye(n, k, device=d)
        return pack_matrix(
            x.to(torch.float8_e4m3fn).view(torch.uint8) if fp8 else x.bfloat16()
        )

    # Identity projections and a peak of 448 give exactly representable
    # FP8 inputs. Use nontrivial RoPE to catch wrong quartet origins.
    w = (
        matrix(1536, 2048, not draft),
        None if draft else torch.ones(1536, device=d),
        matrix(2048, 512, not draft),
        None if draft else torch.ones(2048, device=d),
        matrix(640, 2048, False),
        *(torch.zeros(n, device=d, dtype=torch.bfloat16) for n in (256, 256, 128, 128)),
    )
    table, ring, blocks = pages(64), pages(64), pages(256)
    fields = (
        rand(2 * (capacity // 64 + 1), 4, 128)[::2],
        rand(2 * (capacity // 256 + 1), 64, 128)[::2],
        torch.zeros(capacity // 64 + 1, 3, dtype=torch.int64, device=d),
    )
    k, v = (
        rand(capacity + 64, 256).to(torch.float8_e4m3fn).view(torch.uint8)
        for _ in range(2)
    )
    angle = torch.arange(capacity, device=d)[:, None] * torch.linspace(
        0.2, 1.1, 32, device=d
    )
    rope = torch.cat([angle.cos(), angle.sin()], dim=1)
    raw = rand(16, 128)
    positions = torch.zeros(16, 3, device=d, dtype=torch.int64)
    boundary = rand(16, 128)
    mask = torch.ones(rows, device=d, dtype=torch.int64)
    prefix = torch.zeros(1, device=d, dtype=torch.int32)
    slots = torch.zeros(rows, device=d, dtype=torch.int64)
    # Match Qwen4.TP8Decode.draft_blocks on the 36-SM PPU.
    grid = (
        144 if torch.cuda.get_device_properties(d).multi_processor_count >= 36 else 132
    )

    def run():
        nodes, (logical, _, _, rlocs, _) = tree_metadata(
            mask, prefix, rows, 16, blocks[None], ring[None], 256, 64, 4, 512
        )
        pos = logical.unsqueeze(0).expand(3, -1)
        staged = (
            raw,
            positions,
            torch.empty_like(logical),
            slots if draft else torch.empty_like(rlocs),
        )
        cache = PagedCache(
            prefix + 16,
            table,
            ring,
            blocks,
            k,
            v,
            pos,
            rope,
            staged,
            fields,
            (64, capacity, pos.stride(0), *(z.stride(0) for z in fields)),
            torch.empty(rows, pitch, device=d),
            pitch,
            (nodes.path, prefix, logical, boundary, nodes.self_slots, 16),
        )
        cache.check(d, rows, draft=draft)
        kernel = lane if draft else verify
        kernel[(grid,)](
            c,
            w,
            cache,
            t,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        return cache

    # Capture both mask decoding and attention. The same graph must handle
    # distinct parents at a fixed prefix, the dense/sparse boundary and 128K.
    t.mixed.zero_()
    mask.copy_(1 << torch.arange(rows, device=d))
    slots.copy_(table[0].long() * 64 + torch.arange(rows, device=d))
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cache = run()
    # A graph capture can supply an all-zero page table. A wholly
    # masked row must produce a finite zero rather than polluting PV.
    saved = table.clone()
    table.zero_()
    slots.zero_()
    t.mixed.fill_(1.0)
    graph.replay()
    assert (t.slots == -1).all()
    torch.testing.assert_close(t.gated, torch.zeros_like(t.gated), rtol=0, atol=0)
    table.copy_(saved)
    for start, alternate in (
        (63, False),
        (2047, True),
        (2050, False),
        (2050, True),
        (2052, False),
        (50001, True),
        (62003, False),
        (66002, True),
        (131071, True),
    ):
        prefix.fill_(start)
        paths = _paths(draft, alternate)
        fields[2][ring[start // 64]] = start // 4 * 4
        originals = tuple(field.clone() for field in fields)
        # Invalidate prior-round private state, but preserve it between
        # successive lane steps in this round.
        boundary.fill_(float("nan"))
        raw.fill_(float("nan"))
        positions.zero_()
        x = torch.randint(-8, 9, (16, 2048), device=d, generator=rng).bfloat16() / 8
        x[:, -1] = 448
        for off in range(0, 16, rows):
            current = paths[off : off + rows]
            mask.copy_(
                torch.tensor(
                    [sum(1 << i for i in p) for p in current],
                    device=d,
                    dtype=torch.int64,
                )
            )
            logical = torch.tensor([start + len(p) - 1 for p in current], device=d)
            pos = logical.unsqueeze(0).expand(3, -1)
            loc = start + off + torch.arange(rows, device=d)
            slots.copy_(table[loc // 64].long() * 64 + loc % 64)
            t.mixed.copy_(x[off : off + rows])
            graph.replay()
            torch.testing.assert_close(cache.pos, pos)
            torch.testing.assert_close(
                raw[off : off + rows], t.mixed[:, 512:640], atol=0, rtol=0
            )
            torch.testing.assert_close(positions[off : off + rows], pos.T)
            torch.testing.assert_close(
                v[slots],
                t.mixed[:, 1280:1536].to(torch.float8_e4m3fn).view(torch.uint8),
            )
            if not draft:
                rlocs = ring[logical // 64].long() * 64 + logical % 64
                torch.testing.assert_close(cache.staging[2], logical)
                torch.testing.assert_close(cache.staging[3], rlocs)
            for row, path in enumerate(current):
                _check_row(t, cache, row, path, start, x[:, 512:640])
        for result, original in zip(fields, originals, strict=True):
            torch.testing.assert_close(result, original, atol=0, rtol=0)

    if draft:
        # A catch-up verifies 16 positions but commits only the accepted
        # prefix. Force a page transition with two windows sharing ring slots.
        @gluon.jit
        def catchup(c, w, cache, t):
            attention(c, w, cache, t, 58, 7, 16, True)

        t = Qwen4.allocate_scratch(d, 16)
        t.mixed.copy_(x)
        logical = torch.arange(58, 74, device=d)
        locs = table[logical // 64].long() * 64 + logical % 64
        before = v[locs].clone()
        fields[2][ring[0]] = 56
        # The block at 56 mixes two committed keys with the first two
        # accepted keys. The next block comes entirely from this catch-up.
        groups = torch.cat([fields[0][ring[0], :2], x[:6, 512:640]]).float()
        groups = groups.view(2, 4, 128).mean(1)
        groups *= torch.rsqrt(groups.square().mean(-1, keepdim=True) + 1.0e-6)
        cache = cache._replace(
            tree=None,
            seq_lens=c.new_full((1,), 66),
            pos=logical.unsqueeze(0).expand(3, -1),
            staging=(raw[:4], positions[:1], logical.new_empty(4), locs),
            scores=cache.scores.new_empty((16, pitch)),
        )
        cache.check(d, 16, draft=True)
        catchup[(grid,)](
            c,
            w,
            cache,
            t,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        torch.testing.assert_close(v[locs[8:]], before[8:])
        torch.testing.assert_close(
            v[locs[:8]], x[:8, 1280:1536].to(torch.float8_e4m3fn).view(torch.uint8)
        )
        for i, start in enumerate((56, 60)):
            torch.testing.assert_close(
                fields[1][blocks[0], start // 4].float(),
                _rotate(groups[i], rope[start]),
                atol=0.015,
                rtol=0.005,
            )
        torch.testing.assert_close(
            fields[1][blocks[0], 16:], originals[1][blocks[0], 16:]
        )
        torch.testing.assert_close(fields[0][ring[0]], x[2:6, 512:640])
        torch.testing.assert_close(fields[0][ring[1], :2], x[6:8, 512:640])
        torch.testing.assert_close(fields[0][ring[1], 2:], originals[0][ring[1], 2:])
        torch.testing.assert_close(fields[2][ring[0]], logical[2].expand(3))
        torch.testing.assert_close(fields[2][ring[1]], logical[6].expand(3))
        torch.testing.assert_close(t.slots[0, 58:66], locs[:8])
        assert (t.slots[0, 66:] == -1).all()


@pytest.mark.parametrize("rows,blocks", [(1, 132), (4, 132), (1, 144), (4, 144)])
def test_tree_draft_head(rows, blocks):
    from tokenspeed_kernel_ppu._triton import gluon
    from tokenspeed_kernel_ppu.ops.monokernel.draft import _tree_head
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.projection import (
        project_tiles_2048 as project_tiles,
    )

    @gluon.jit
    def compare_one(x, weight, logits, ref):
        _tree_head(x, weight, logits, 1, False, 2048)
        project_tiles(x, weight, ref, None, 1, 31040, 2048, 1, False)

    @gluon.jit
    def compare_four(x, weight, logits, ref):
        _tree_head(x, weight, logits, 4, False, 2048)
        project_tiles(x, weight, ref, None, 4, 31040, 2048, 1, False)

    compare = compare_one if rows == 1 else compare_four
    d = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=d).manual_seed(234)
    x = torch.randn(rows, 2048, device=d, dtype=torch.bfloat16, generator=rng)
    w = pack_matrix(torch.randn(31040, 2048, device=d, dtype=x.dtype, generator=rng))
    logits = x.new_empty((rows, 31040))
    expected = torch.empty_like(logits)
    for _ in range(2):
        x.normal_(generator=rng)
        logits.fill_(float("nan"))
        expected.fill_(float("nan"))
        compare[(blocks,)](x, w, logits, expected, num_warps=4)
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
