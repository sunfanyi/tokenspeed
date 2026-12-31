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
import torch.distributed as dist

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


def _proposal_inputs(device, k, spec_n):
    from tokenspeed_kernel.ops.sampling import VocabShardDraftInputs

    def full(shape, value=0, dtype=torch.float32):
        return torch.full(shape, value, device=device, dtype=dtype)

    return VocabShardDraftInputs(
        slots=full((1,), 1, torch.int64),
        writes=full((1,), 2, torch.int64),
        temperature=full((3,), 0.8),
        top_k=full((3,), k, torch.int32),
        top_p=full((3,), 0.95),
        seed=full((3,), 49, torch.int64),
        frontier=full((3,), 50001, torch.int32),
        offsets=full((3,), 0, torch.int64),
        stats=full((1, 128), float("nan")),
        landing=full((8, 128)),
        draft_probs=full((3, spec_n - 1, 31040), -1),
        out=full((1,), 0, torch.int32),
        sentinel=3.0,
        spec_num_tokens=spec_n,
        ranks=8,
    )


@pytest.mark.parametrize(("k", "spec_n"), [(20, 6), (40, 4), (40, 6)])
def test_chain_draft_packet(k, spec_n):
    """Check the last draft's top-k packet or full-support sampling counter."""
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.ppu_proposal import (
        prepare_candidates,
    )
    from tokenspeed_kernel.ops.sampling import vocab_shard_draft_stats
    from tokenspeed_kernel.ops.sampling.triton import DRAFT_SAMPLE_OFFSET_SALT

    cols, first = 31040, 7 * 31040
    logits = torch.zeros(1, cols, dtype=torch.bfloat16, device="cuda")
    ids = cols - 1 - 970 * torch.arange(32, device="cuda")
    values = torch.arange(32, 0, -1, device="cuda") / 16
    logits[0, ids] = values.bfloat16()
    step = spec_n - 2
    inputs = _proposal_inputs(logits.device, k, spec_n)
    packet = prepare_candidates(logits, first, inputs, step)
    expected = torch.zeros_like(packet)
    if k <= 32:
        # K and top-p truncation happen only after the TP gather.
        expected[0, :32] = values
        expected[0, 32:64] = first + ids
        torch.testing.assert_close(packet, expected, atol=0, rtol=0)
    else:
        # Larger K uses full-support statistics with a precomputed offset.
        counters = inputs.frontier.long() * spec_n + DRAFT_SAMPLE_OFFSET_SALT + step
        torch.testing.assert_close(inputs.offsets[1], counters[1], atol=0, rtol=0)
        vocab_shard_draft_stats(
            logits,
            first,
            inputs.slots,
            inputs.temperature,
            inputs.seed,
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


def test_flash_next_proposal_exchange(qwen_tp8_device):
    """Compare IPC replay with an actual all-gather, including the recorded q."""
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import ppu_proposal, tp8

    device = qwen_tp8_device
    rank = device.index
    run = tp8.for_hidden_size(2560).TP8Decode(dist.group.WORLD, device)
    first = rank * 31040

    inputs = _proposal_inputs(device, k=20, spec_n=6)
    x = torch.full((1, 31040), -10, dtype=torch.bfloat16, device=device)
    # Cross-shard ties and a state-write slot different from the slot being read.
    x[0, :5] = 2

    def exchange():
        return ppu_proposal.exchange_candidates(
            x, first, inputs, 2, run.peers, rank, run.sample_epoch
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        exchange()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            exchange()
        for k in (20, 1, 33, 32, 0):
            inputs.top_k[1] = k
            inputs.frontier[1].add_(1)
            packet = ppu_proposal.prepare_candidates(x, first, inputs, 2)
            dist.all_gather_into_tensor(inputs.landing, packet)
            expected = ppu_proposal.finish_candidates(
                x, first, inputs, 2, inputs.landing.view(8, 1, 128)
            ).clone()
            expected_q = inputs.draft_probs[2, 2].clone()
            inputs.draft_probs[2, 2].fill_(-1)
            inputs.out.fill_(-1)
            graph.replay()
            torch.testing.assert_close(inputs.out, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                inputs.draft_probs[2, 2], expected_q, atol=0, rtol=0
            )
            assert torch.all(inputs.draft_probs[1, 2] == -1)
    torch.cuda.synchronize()
    dist.barrier()
