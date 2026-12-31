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

"""Check Qwen3.8 TP8 MTP input projections and full-shard vocabulary coverage."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW"),
    reason="Requires PPU Gluon",
)


@pytest.mark.parametrize("rows", [16, 6, 4, 1])
def test_draft_projections(rows):
    from tokenspeed_kernel_ppu.ops.monokernel.draft import (
        _merge_table,
        _normalize_table,
        _project_table,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.draft import (
        input_projection_2560 as input_projection,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    device = torch.device("cuda", torch.cuda.current_device())
    grid = (
        144
        if torch.cuda.get_device_properties(device).multi_processor_count >= 36
        else 132
    )
    rng = torch.Generator(device=device).manual_seed(738)

    def signs(*shape):
        return (
            2 * torch.randint(2, shape, generator=rng, device=device) - 1
        ).bfloat16()

    embedding = signs(32, 2560)
    h = signs(rows, 10240)
    ids = torch.arange(rows, device=device) + 16
    features = torch.arange(2560, device=device)
    e_order, h_order = (features * 17 + 91) % 2560, (features * 13 + 769) % 2560
    eye = torch.eye(2560, device=device).bfloat16()
    zero = embedding.new_zeros(10240)
    d = (zero[:2560], zero, pack_matrix(eye[e_order]), pack_matrix(eye[h_order]))
    projected = torch.empty_like(embedding)
    normal = torch.empty_like(embedding)
    partial = torch.empty(32, 4, 2560, device=device)
    _normalize_table[(32,)](embedding, d[0], normal, 2560, num_warps=4)
    _project_table[(160, 2)](normal, d[2], partial, 2560, num_warps=4)
    _merge_table[(32,)](partial, projected, 2560, num_warps=4)
    torch.testing.assert_close(projected, embedding[:, e_order], rtol=0, atol=0)

    # Every token is local to rank zero. Use distinct addresses for the eight
    # stores and an initially empty, correctly sized embedding mailbox.
    mail = torch.zeros(8, 24 * 20480, dtype=torch.int64, device=device)
    peers = torch.tensor([row.data_ptr() for row in mail], device=device)
    c = torch.zeros(64, device=device, dtype=torch.int32)
    t = FlashNext.allocate_scratch(device, rows)
    expected = (h.view(rows, 4, 2560)[:, :, h_order] + projected[ids, None, :]).flatten(
        1
    )
    for epoch, table in enumerate((embedding, projected), 1):
        c[1] = epoch
        t.draft.fill_(float("nan"))
        t.normal.fill_(float("nan"))
        input_projection[(grid,)](
            c,
            peers,
            0,
            ids,
            h,
            table,
            d,
            t,
            rows,
            (zero,),
            epoch == 2,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        torch.testing.assert_close(t.draft, expected, atol=0, rtol=0)
        norm = expected.view(rows, 4, 2560).float()
        norm *= torch.rsqrt(norm.square().mean(dim=-1, keepdim=True) + 1e-6)
        actual = t.normal
        if rows == 16:
            # Packed A fragments group 16 rows and 16 adjacent channels.
            actual = (
                t.normal.view(640, 8, 4, 2, 2, 2)
                .permute(4, 1, 0, 3, 2, 5)
                .reshape(rows, 10240)
            )
        torch.testing.assert_close(actual, norm.bfloat16().flatten(1), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [1, 4])
def test_draft_sharded_logits(rows):
    from tokenspeed_kernel_ppu.ops.monokernel.draft import _tree_head
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

    device = torch.device("cuda", torch.cuda.current_device())
    cols = torch.arange(31040, device=device)
    layout = (cols * 17 + 63) % 2560
    weight = torch.zeros(31040, 2560, device=device, dtype=torch.bfloat16)
    weight[cols, layout] = 1
    packed = pack_matrix(weight)
    x = torch.randn(rows, 2560, device=device, dtype=torch.bfloat16)
    for blocks, paired in ((243, True), (144, False)):
        out = x.new_full((rows, 31040), float("nan"))
        _tree_head[(blocks,)](x, packed, out, rows, paired, 2560, num_warps=4)
        torch.testing.assert_close(out, x[:, layout], atol=0, rtol=0)


def test_single_draft_pv_tail():
    """Opposite PV tiles must cancel before the two-token tail is added."""
    from tokenspeed_kernel_ppu.ops.monokernel.layer import FlashNext, PagedCache
    from tokenspeed_kernel_ppu.ops.monokernel.qsa import paged_2560 as paged
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    device = torch.device("cuda", torch.cuda.current_device())
    length = 2050
    # Q=K=0 gives uniform probabilities. Tiles 0 and 32 cancel exactly.
    # Accumulating the tail into tile 0 first crosses a BF16 rounding boundary.
    values = torch.zeros(64 + length, 256, device=device)
    v = values[64:, 0]
    v[:32] = 448
    v[1024:1056] = -448
    v[2048] = 3 / 512
    v[2049] = -2.25
    v8 = values.to(torch.float8_e4m3fn).view(torch.uint8)
    c = torch.zeros(64, device=device, dtype=torch.int32)
    table = torch.arange(1, 34, device=device, dtype=torch.int32)
    cache = PagedCache(
        c.new_tensor([length]),
        table,
        None,
        None,
        torch.zeros_like(v8),
        v8,
        None,
        None,
        None,
        None,
        (64, length, 0, 0, 0, 0),
        None,
        0,
    )
    t = FlashNext.allocate_scratch(device)
    t.queries.zero_()
    t.qkv.zero_()
    paged[(132,)](
        c,
        cache,
        t,
        0,
        length,
        1,
        num_warps=4,
        launch_cooperative_grid=True,
        extern_libs=SYNC_LIBS,
    )
    # The gate is sigmoid(0) and its input is rounded to BF16.
    expected = torch.zeros_like(t.gated[0])
    expected[::256] = (3 / 512 - 2.25) / length / 2
    torch.testing.assert_close(t.gated[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("k", [20, 40])
def test_chain_draft_packet(k):
    """Exercise both packet formats for the last draft of a 5/1/6 chain."""
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.ppu_proposal import (
        _local_or_stats,
        _pick_or_offset,
    )
    from tokenspeed_kernel.ops.sampling import vocab_shard_draft_stats
    from tokenspeed_kernel.ops.sampling.triton import DRAFT_SAMPLE_OFFSET_SALT

    cols, first = 31040, 7 * 31040
    logits = torch.zeros(1, cols, dtype=torch.bfloat16, device="cuda")
    ids = cols - 1 - 970 * torch.arange(32, device="cuda")
    values = torch.arange(32, 0, -1, device="cuda") / 16
    logits[0, ids] = values.bfloat16()
    slots = ids.new_tensor([1])
    top_k = slots.new_tensor([1, k], dtype=torch.int32)
    lengths = top_k.new_tensor([0, 50001])
    temp = values.new_tensor([1.0, 0.75])
    seed = slots.new_tensor([0, 42])
    offsets = torch.zeros_like(seed)
    picks = values.new_empty((1, 1024))
    packet = values.new_full((1, 128), float("nan"))
    args = logits, picks, slots, top_k
    _pick_or_offset[(1, 16)](
        *args, lengths, offsets, first, 4, 6, DRAFT_SAMPLE_OFFSET_SALT, num_warps=4
    )
    _local_or_stats[(1, 16)](*args, temp, seed, offsets, packet, first, num_warps=8)

    expected = torch.zeros_like(packet)
    if k <= 32:
        # K and top-p truncation happen only after the TP gather.
        expected[0, :32] = values
        expected[0, 32:64] = first + ids
        torch.testing.assert_close(packet, expected, atol=0, rtol=0)
    else:
        # Larger K uses full-support statistics with a precomputed offset.
        counters = lengths.long() * 6 + DRAFT_SAMPLE_OFFSET_SALT + 4
        torch.testing.assert_close(offsets[1], counters[1], atol=0, rtol=0)
        vocab_shard_draft_stats(
            logits,
            first,
            slots,
            temp,
            seed,
            counters,
            expected,
            logit_scale=None,
            softcap=None,
        )
        # The fused and standalone kernels can reduce exp sums in different
        # orders. Keep every other field, including the random draw, exact.
        got, ref = packet.view(-1, 8), expected.view(-1, 8)
        torch.testing.assert_close(got[:, 1], ref[:, 1], atol=0, rtol=1e-6)
        torch.testing.assert_close(got[:, 0], ref[:, 0], atol=0, rtol=0)
        torch.testing.assert_close(got[:, 2:], ref[:, 2:], atol=0, rtol=0)
