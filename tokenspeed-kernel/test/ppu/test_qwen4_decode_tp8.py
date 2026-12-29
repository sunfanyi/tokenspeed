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

"""TP8 layer checks against a local Qwen4-35B-A3B MXFP4/FP8 checkpoint sample.

Set QWEN4_TP8_SAMPLE to a safetensors file containing layers 0 and 3,
mtp, token embeddings and the LM head with their original tensor names.
Run torchrun --standalone --nproc-per-node=8 -m pytest -q test_qwen4_decode_tp8.py
on a single host with PPU peer access. The peer tests use synthetic inputs
and do not need a checkpoint sample.
"""

import os

import pytest
import torch
import torch.distributed as dist


def equal_on_all_ranks(value):
    assert torch.isfinite(value).all()
    expected = value.clone()
    dist.broadcast(expected, 0)
    torch.testing.assert_close(value, expected, rtol=0, atol=0)


def check(name, got, ref, limit=0.015):
    a = got.float()
    b = ref.float()
    e = (a - b).norm() / b.norm().clamp_min(1.0e-8)
    assert torch.isfinite(a).all() and e < limit, (name, e.item(), dist.get_rank())


def hc(x, w, name):
    dev = x.device

    def get(key):
        return w[name + "_hyper_connection." + key + ".weight"].to(dev).float()

    a = x.view(-1, 4, 2048).float()
    z = (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1.0e-6)).flatten(1)
    z = (z * (1.0 + get("hc_norm"))).bfloat16().float()
    count = a.shape[1]
    p = ((z @ get("input_mix_weight_down").T) / count).bfloat16().float()
    logits = ((z @ get("block_inject_weight").T) / count).bfloat16().float()
    g = (
        (torch.nn.functional.silu(p).bfloat16().float() @ get("input_mix_weight_up").T)
        .bfloat16()
        .float()
        .sigmoid()
    )
    return ((g * z).view(-1, 4, 2048).mean(1)).bfloat16(), 2 * logits.sigmoid()


def delta_check(t, g, state):
    from tokenspeed_kernel.ops.attention.gdn import gdn_replay_commit

    qkv = t.qkv.flatten()[: 4 * 1536].view(4, -1)
    page = state.page.item()
    conv = torch.cat([state.conv[page].T.float(), qkv[:, :1024].float()])
    wconv = g[1][5].squeeze(1)
    rows = conv.unfold(0, 4, 1)
    z = torch.nn.functional.silu((rows * wconv).bfloat16().float().sum(-1)).bfloat16()
    check("conv", state.windows[state.destinations], rows[:, :, 1:], 1.0e-7)
    check("replay", state.replay[:, :768], z[:, 256:], 1.0e-6)
    q, k, v = z.float().split((256, 256, 512), -1)
    q = (
        torch.nn.functional.normalize(q.reshape(4, 2, 128), dim=-1).repeat_interleave(
            2, dim=1
        )
        / 128**0.5
    )
    k = torch.nn.functional.normalize(k.reshape(4, 2, 128), dim=-1).repeat_interleave(
        2, dim=1
    )
    a, b = t.ba.flatten()[:32].reshape(4, 8).float().chunk(2, 1)
    decay = torch.exp(-g[1][7].exp() * torch.nn.functional.softplus(b + g[1][8]))
    torch.testing.assert_close(state.replay[:, 768:772], b.bfloat16())
    torch.testing.assert_close(state.replay[:, 772:], a.bfloat16())
    pool = state.state
    dev = pool.device
    s = pool[page].float().clone()
    out = []
    for i in range(4):
        s = s * decay[i, :, None, None]
        u = (v[i].view(4, 128) - (s * k[i, :, None, :]).sum(-1)) * a[i].sigmoid()[
            :, None
        ]
        s += u[:, :, None] * k[i, :, None, :]
        out.append((s * q[i, :, None, :]).sum(-1))
        gdn_replay_commit(
            state.replay.unsqueeze(0),
            torch.stack((g[1][7], g[1][8])).reshape(1, 2, 4),
            state_addresses=torch.tensor(
                [pool.data_ptr()], device=dev, dtype=torch.uint64
            ),
            state_row_strides=torch.tensor(
                [pool.stride(0)], device=dev, dtype=torch.int64
            ),
            read_indices=state.page.view(1, 1),
            write_indices=torch.zeros((1, 1), device=dev, dtype=torch.int32),
            accepted_length=torch.tensor([i + 1], device=dev, dtype=torch.int32),
            request_mask=None,
            selected_requests=None,
            draft_token_num=4,
            geometry=(2, 4, 128, 128),
            num_householder=1,
            decay_lower_bound=None,
            state_dtype=pool.dtype,
            rows_aligned=True,
        )
        check(f"replay prefix {i + 1}", pool[0], s.to(pool.dtype), 0.005)
    check("gdn", t.recurrent, torch.stack(out).flatten(1), 0.005)


def attn_check(t, cache, base, num, tag):
    dev = t.queries.device
    ids = t.indices[6144 : 6144 + 512 * num].view(num, 512).long()
    for i in range(num):
        n = base + i + 1
        if base + num >= 2052:
            q = t.recurrent.view(4, 4, 128)[i].float()
            ix = torch.arange(n // 4, device=dev)
            k = cache.fields[1][cache.blocks[ix // 64].long(), ix % 64].float()
            expected = (q @ k.T).relu().sum(0)
            actual = cache.scores[i, : n // 4]
            check(tag + " score", actual, expected, 0.002)
            top = actual.topk(512).values
            assert ids[i].unique().numel() == 512
            torch.testing.assert_close(actual[ids[i]].sort(descending=True).values, top)
            if tag == "tied":
                cutoff = top.min()
                larger = ix[actual > cutoff]
                tied = ix[actual == cutoff]
                expected_ids = torch.cat([larger, tied[: 512 - larger.numel()]])
                torch.testing.assert_close(ids[i], expected_ids)
            pos = torch.cat(
                [
                    (ids[i][:, None] * 4 + torch.arange(4, device=dev)).flatten(),
                    torch.arange(n // 4 * 4, n, device=dev),
                ]
            )
        else:
            pos = torch.arange(n, device=dev)
        page_size = cache.strides[0]
        physical = cache.table[pos // page_size].long() * page_size + pos % page_size
        torch.testing.assert_close(t.slots[i, : len(pos)], physical)
        if num == 1:
            continue
        q = t.queries[i].view(2, 256).float()
        k = cache.k[physical].view(torch.float8_e4m3fn).float()
        v = cache.v[physical].view(torch.float8_e4m3fn).float()
        value = ((q @ k.T / 16).softmax(-1) @ v).bfloat16().float()
        gate = (
            t.qkv.flatten()[:6144]
            .reshape(4, 1536)[i, :1024]
            .view(2, 512)[:, 256:]
            .float()
            .sigmoid()
        )
        check(tag + " value", t.gated[i].view(2, 256), value * gate, 0.005)


def make_cache(dev, *, draft=False):
    from tokenspeed_kernel_ppu.ops.monokernel.layer import PagedCache

    capacity = 140288
    page_size = 256
    pitch = capacity // 4

    def pages(size):
        # The three cache groups have independent physical page assignments.
        return torch.randperm(capacity // size, device=dev, dtype=torch.int32) + 1

    def kv():
        return (
            torch.randn(capacity + page_size, 256, device=dev, dtype=torch.bfloat16)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    def ring(*shape):
        # Leave a gap between pages to exercise the arena strides.
        return torch.randn(*shape, device=dev, dtype=torch.bfloat16)[::2]

    fields = (
        ring(2 * (capacity // 64 + 1), 4, 128),
        ring(2 * (capacity // 256 + 1), 64, 128),
        torch.zeros((capacity // 64 + 1, 3), device=dev, dtype=torch.int64),
    )
    staging = (
        torch.empty(4, 128, device=dev, dtype=torch.bfloat16),
        torch.empty(1 if draft else 4, 3, device=dev, dtype=torch.int64),
        torch.empty(4, device=dev, dtype=torch.int64),
        torch.empty(4, device=dev, dtype=torch.int64),
    )
    angle = torch.arange(capacity, device=dev, dtype=torch.float32)[:, None] * (
        10000000.0 ** (-torch.arange(32, device=dev) / 32.0)
    )
    return PagedCache(
        seq_lens=torch.zeros(1, dtype=torch.int32, device=dev),
        table=pages(page_size),
        ring=pages(64),
        blocks=pages(256),
        k=kv(),
        v=kv(),
        pos=torch.empty(3, 4, device=dev, dtype=torch.int64),
        rope=torch.cat([torch.cos(angle), torch.sin(angle)], 1),
        staging=staging,
        fields=fields,
        strides=(page_size, capacity, 4, *(x.stride(0) for x in fields)),
        scores=torch.empty((4, pitch), device=dev, dtype=torch.float32),
        pitch=pitch,
    )


def prepare_step(cache, base, rows, length):
    pos = torch.arange(base, base + rows, device=cache.pos.device)
    cache.seq_lens.fill_(length)
    cache.pos[:, :rows].copy_(pos)
    size = cache.strides[0]
    slots = cache.table[pos // size].long() * size + pos % size
    cache.staging[3][:rows].copy_(slots)
    return cache._replace(pos=cache.pos[:, :rows])


def check_large_kv_offset(run, x, y, weights, cache):
    # Address the first KV row whose byte offset exceeds signed int32.
    # Only the four verifier rows of the last page are touched.
    page_size = cache.strides[0]
    first_row = (1 << 31) // 256
    table = cache.table.clone()
    table[0] = first_row // page_size
    size = (first_row + page_size, 256)
    far = cache._replace(
        table=table, k=cache.k.new_empty(size), v=cache.v.new_empty(size)
    )
    prepare_step(cache, 0, 4, 4)
    run.qsa(x, y, weights, cache)
    expected = y.clone()
    run.qsa(x, y, weights, far)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        run.scratch.slots[3, :4], torch.arange(4, device=x.device) + first_row
    )


def verify_peer_transfers(run, dev, rank, width):
    # Alternate full and partial buffers. Reuse both mailbox slots across
    # graph replays with different source data, including tag wraparound.
    buffers = [
        torch.empty(n, device=dev, dtype=torch.int32) for n in (1, 128, 72, 264, 512)
    ]
    rows = torch.zeros((width, 2048), dtype=torch.bfloat16, device=dev)
    owner = torch.arange(2048, device=dev) // 256
    for tensor in buffers:
        tensor.fill_(rank)
        run.broadcast_verify(tensor)
    run.reduce_embedding(rows)
    run.verify_epoch.fill_(-5)
    run.embedding_epochs.fill_(-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = []
        for tensor in buffers:
            run.broadcast_verify(tensor)
            results.append(run.reduce_embedding(rows))

    for step in range(4):
        expected = []
        for tensor in buffers:
            tensor.copy_(torch.arange(tensor.numel(), device=dev) - 75 + step + rank)
            reference = tensor.clone()
            dist.broadcast(reference, src=0)
            expected.append(reference)
        # PLE rows may contain several disjoint vocabulary shards.
        rows.normal_()
        rows.masked_fill_((owner + step) % 8 != rank, 0.0)
        reduced = rows.clone()
        dist.all_reduce(reduced)
        graph.replay()
        for tensor, reference in zip(buffers, expected, strict=True):
            torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
        for result in results:
            torch.testing.assert_close(result, reduced, rtol=0, atol=0)


def verify_tree_exchange(run, dev, rank):
    """Exercise both in-layer TP reductions across changing graph inputs."""
    from tokenspeed_kernel_ppu._triton import gluon
    from tokenspeed_kernel_ppu.ops.monokernel.exchange import exchange_2048 as exchange
    from tokenspeed_kernel_ppu.ops.monokernel.peer import begin
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS, _sync

    @gluon.jit(do_not_specialize=["rank"])
    def reduce(c, peers, rank, x, out, residual, inject, streams):
        begin(c)
        _sync(c)
        exchange(c, peers, rank, x, out, 16, 0)
        _sync(c)
        exchange(c, peers, rank, x, streams, 16, 1, None, None, residual, inject)

    x = torch.zeros((16, 2048), device=dev)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    residual = torch.zeros((16, 4, 2048), device=dev, dtype=torch.bfloat16)
    inject = torch.arange(1, 5, dtype=torch.float32, device=dev).repeat(16, 1)
    streams = torch.empty_like(residual)

    def launch():
        reduce[(run.blocks,)](
            run.counter,
            run.peers,
            rank,
            x,
            out,
            residual,
            inject,
            streams,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(3):
            launch()
    for _ in range(4):
        # Small integers make the reduction exact in every TP addition order.
        x.random_(-12, 13)
        expected = x.clone()
        dist.all_reduce(expected)
        graph.replay()
        torch.testing.assert_close(out, expected.bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(
            streams, (expected[:, None] * inject[:, :, None]).bfloat16(), atol=0, rtol=0
        )

    # With the original pairing, ranks 0 and 4 cancel before adding 1.
    # Pairing ranks 0 and 1 first would lose the unit contribution.
    x.fill_((2**25, 1, 0, 0, -(2**25), 0, 0, 0)[rank])
    graph.replay()
    torch.testing.assert_close(out, torch.ones_like(out), atol=0, rtol=0)


def verify_tree_qsa_peers(run, dev, rank):
    """Compare the shared selector in a target layer to a local 16-row scan."""
    from ppu.test_qwen4_moe_tp8 import _experts
    from ppu.test_qwen4_tree_qsa_tp8 import _paths
    from tokenspeed_kernel.ops.attention.qsa.tree import tree_metadata
    from tokenspeed_kernel_ppu._triton import gl, gluon
    from tokenspeed_kernel_ppu.ops.monokernel.indexer import score
    from tokenspeed_kernel_ppu.ops.monokernel.indexer import select_2048 as select
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix
    from tokenspeed_kernel_ppu.ops.monokernel.qsa import paged_2048 as paged
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    @gluon.jit
    def local(c, t, cache):
        length = gl.load(cache.tree[1]) + 16
        if length >= 2052:
            score(c, t, cache, length, 16, 2)
            select(
                c,
                cache.scores,
                cache.pitch,
                length,
                t.indices,
                t.indices + 21504,
                16,
                cache.tree[2],
            )
        paged(c, cache, t, 0, length, 16)

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16, device=dev)

    def fp8(n, k):
        return pack_matrix(
            torch.eye(n, k, device=dev).to(torch.float8_e4m3fn).view(torch.uint8)
        )

    hc = Qwen4.pack_hc(
        {
            "hc_norm.weight": zeros(8192),
            "input_mix_weight_down.weight": zeros(256, 8192),
            "input_mix_weight_up.weight": zeros(8192, 256),
            "block_inject_weight.weight": zeros(4, 8192),
        },
        "",
        dev,
        True,
    )
    attn = (
        fp8(1536, 2048),
        torch.ones(1536, device=dev),
        fp8(2048, 512),
        torch.ones(2048, device=dev),
        pack_matrix(torch.eye(640, 2048, device=dev).bfloat16()),
        zeros(256),
        zeros(256),
        zeros(128),
        zeros(128),
    )
    packed = ((hc, hc), attn, _experts(dev, 19).pack())
    # Replicate index keys and queries, but vary the physical KV pages.
    torch.manual_seed(117)
    base = make_cache(dev)
    table = base.table.roll(rank)
    prefix = base.seq_lens.new_full((1,), 50001)
    mask = (2 << torch.arange(16, device=dev, dtype=torch.int64)) - 1
    boundary = zeros(16, 128)
    x = zeros(16, 8192).normal_()
    y = torch.empty_like(x)
    t = run.scratch
    # QSA leaves its queries, gates and projected index heads available
    # after the two TP exchanges. Reuse those inputs with separate outputs.
    ref = Qwen4.allocate_scratch(dev, 16)._replace(
        recurrent=t.recurrent, queries=t.queries, qkv=t.qkv
    )
    ref_counter = torch.zeros_like(run.counter)

    def launch():
        nodes, (logical, *_) = tree_metadata(
            mask, prefix, 16, 16, base.blocks[None], base.ring[None], 256, 64, 4, 512
        )
        pos = logical.unsqueeze(0).expand(3, -1)
        cache = base._replace(
            seq_lens=prefix + 16,
            table=table,
            pos=pos,
            staging=tuple(v.new_empty(16, *v.shape[1:]) for v in base.staging),
            strides=(*base.strides[:2], pos.stride(0), *base.strides[3:]),
            scores=base.scores.new_empty(16, base.pitch),
            tree=(nodes.path, prefix, logical, boundary, nodes.self_slots, 16),
        )
        cache.scores.fill_(-1)
        run.qsa(x, y, packed, cache)
        return cache

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cache = launch()
    oracle = cache._replace(scores=torch.empty_like(cache.scores))
    run.counter[1].fill_(2**31 - 2)
    # Change the input at a fixed length, cross the signed tag boundary,
    # then cross the dense/sparse cutoff within one branching tree.
    prefixes = (50001, 50001, 2035, 2050, 2051, 66002, 131071, 62003)
    for step, start in enumerate(prefixes):
        paths = _paths(False, bool(step % 2))
        mask.copy_(mask.new_tensor([sum(1 << i for i in p) for p in paths]))
        prefix.fill_(start)
        base.fields[2][base.ring[start // 64]] = start // 4 * 4
        if start == 62003:
            base.fields[1].zero_()  # Many ties at the selection cutoff.
        x.normal_()
        boundary.fill_(float("nan"))
        t.indices.fill_(-1)
        graph.replay()
        ref.indices.zero_()
        oracle.scores.fill_(-1)
        local[(run.draft_blocks,)](
            ref_counter,
            ref,
            oracle,
            num_warps=4,
            launch_cooperative_grid=True,
            extern_libs=SYNC_LIBS,
        )
        first = rank % 4 * 4
        torch.testing.assert_close(
            cache.scores[:4], oracle.scores[first : first + 4], rtol=0, atol=0
        )
        sparse = cache.tree[2] + 1 >= 2052
        actual = t.indices[21504:29696].view(16, 512)
        expected = ref.indices[21504:29696].view(16, 512)
        torch.testing.assert_close(actual[sparse], expected[sparse])
        torch.testing.assert_close(t.slots, ref.slots)
        torch.testing.assert_close(t.gated, ref.gated, rtol=0, atol=0)
        equal_on_all_ranks(y)


def verify_ple(run, dev, rank, packed, state):
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

    if run.draft_blocks < 142 or run.blocks != 132:
        return
    x = torch.randn((4, 2048), device=dev, dtype=torch.bfloat16)
    inputs = torch.randn_like(x)
    output = x.new_empty((4, 10240))
    reference = x.new_empty((4, 8192))
    actual = torch.empty_like(reference)
    weight = x.new_empty((10240, 2048)).normal_()
    dist.broadcast(weight, src=0)
    shard = pack_matrix(weight.chunk(8)[rank].contiguous())
    ple = (inputs, shard, output, torch.empty_like(inputs))
    next_hc = packed[0][0]

    run.gdn(x, actual, packed, state, next_hc=next_hc, ple=ple)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run.gdn(x, actual, packed, state, next_hc=next_hc, ple=ple)

    owner = torch.arange(2048, device=dev) // 256
    for step in range(4):
        x.normal_()
        inputs.normal_()
        inputs.masked_fill_((owner + step) % 8 != rank, 0.0)
        reduced = inputs.clone()
        dist.all_reduce(reduced)
        expected = torch.nn.functional.linear(reduced, weight)
        run.gdn(x, reference, packed, state, next_hc=next_hc)
        graph.replay()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def set_argmax_edges(x, rank):
    x[:4].fill_(-float("inf"))
    x[0, -1] = -0.0 if rank == 0 else 0.0
    x[1:3].fill_(float("nan"))
    if rank == 7:
        x[2, -1] = -float("inf")
    if rank in (2, 5):
        x[3, 1023:1025] = 3.0


def verify_argmax(run, dev, rank, width):
    x = torch.zeros((width, 31040), dtype=torch.bfloat16, device=dev)
    tokens = torch.empty(width, dtype=torch.int64, device=dev)
    set_argmax_edges(x, rank)
    run.verify_argmax(x, tokens)
    assert tokens[:4].tolist() == [31039, -1, 248319, 2 * 31040 + 1023]
    # Replay an odd number of reductions so both publication slots
    # must be reused with fresh inputs across graph boundaries.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(3):
            run.verify_argmax(x, tokens)
    shards = [torch.empty_like(x) for _ in range(8)]
    # Cross the tag's sign bit during replay. All 32 bits of the peer's
    # publication tag must match before we consume the packed argmax.
    run.counter[1].fill_(2**31 - 2)
    for _ in range(4):
        x.normal_()
        dist.all_gather(shards, x)
        graph.replay()
        torch.testing.assert_close(tokens, torch.cat(shards, dim=1).argmax(1))


def verify_greedy_chain(run, dev, rank):
    ids = torch.empty(4, device=dev, dtype=torch.long)
    draft = torch.zeros((1, 4), device=dev, dtype=torch.int32)
    packed = torch.full((288,), -7, device=dev, dtype=torch.int32)
    pred, length, path = packed[:4], packed[128:129], packed[160:164]
    x = torch.zeros((4, 31040), dtype=torch.bfloat16, device=dev)
    run.verify_greedy(x, draft, pred, length, path)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run.verify_greedy(x, draft, pred, length, path)

    run.counter[1].fill_(2**31 - 5)
    for step in range(16):
        if step < 8:
            set_argmax_edges(x, rank)
        else:
            x.normal_()
        run.verify_argmax(x, ids)
        mask = step % 8
        proposals = [7] + [
            v + ((mask >> i) & 1) for i, v in enumerate(ids.tolist()[:3])
        ]
        draft[0].copy_(torch.tensor(proposals, device=dev) - rank)
        n = next((i + 1 for i in range(3) if (mask >> i) & 1), 4)
        expected = torch.full_like(packed, -7)
        expected[:4] = ids
        expected[128] = n
        expected[160:164] = torch.tensor([*range(n)] + [-1] * (4 - n), device=dev)
        # Exercise both mailbox slots without interleaving a reference launch.
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(packed, expected, rtol=0, atol=0)


def verify_selector(run, cache):
    from tokenspeed_kernel_ppu.ops.monokernel.indexer import score
    from tokenspeed_kernel_ppu.ops.monokernel.indexer import select_2048 as select
    from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS

    # One active channel per row gives exact scores. Cover both saturated
    # bins, an interior cutoff and a row with over 65535 ties. Give padding
    # the largest score so a missing tail mask changes the selected groups.
    dev = cache.scores.device
    groups = 65568
    pages = (groups + 63) // 64
    keys = torch.zeros((pages + 1, 64, 128), dtype=torch.bfloat16, device=dev)
    logical = keys[1:].view(-1, 128)
    logical[:, :4] = torch.tensor([0, 64, 256, 64], dtype=keys.dtype, device=dev)
    logical[520:1031, :3] = 512
    logical[groups - 1 :, :3] = 1024
    logical[groups:, 3] = 1024
    queries = run.scratch.recurrent.zero_().view(4, 4, 128)
    queries[:, 0, :4] = torch.eye(4, device=dev)
    cache = cache._replace(
        blocks=torch.arange(1, pages + 1, dtype=torch.int32, device=dev),
        fields=(cache.fields[0], keys, cache.fields[2]),
        strides=(*cache.strides[:4], keys.stride(0), cache.strides[5]),
        pitch=pages * 64,
        scores=torch.empty((4, pages * 64), device=dev),
    )
    aux = run.scratch.indices[:6144].zero_()
    ids = run.scratch.indices[6144:]
    launch = dict(num_warps=4, launch_cooperative_grid=True, extern_libs=SYNC_LIBS)
    score[(run.blocks,)](run.counter, run.scratch, cache, groups * 4, 4, 2, **launch)
    select[(run.blocks,)](
        run.counter, cache.scores, cache.pitch, groups * 4, aux, ids, 4, **launch
    )
    expected = torch.arange(512, device=dev, dtype=ids.dtype).repeat(4, 1)
    expected[:3, :511] += 520
    expected[:3, 511] = 0
    torch.testing.assert_close(ids.view(4, 512), expected)


def verify_draft_window(dev):
    from tokenspeed_kernel_ppu.ops.monokernel.draft_window import _draft_chain_window

    # Adjacent slots are valid memory but outside the request pool view.
    valid = torch.tensor([17, 254, 21], dtype=torch.int32, device=dev)[1:2]
    table = torch.tensor([3, 2], dtype=torch.int32, device=dev)
    ids = torch.arange(4, device=dev)
    accepted = torch.ones(1, device=dev, dtype=torch.int32)
    pool = torch.empty_like(accepted)
    window = torch.empty_like(accepted)
    selected = torch.empty_like(accepted)
    lengths = torch.empty(3, dtype=torch.int32, device=dev)
    positions = torch.empty(2, dtype=torch.int64, device=dev)
    slots = torch.empty_like(positions)

    for request, capacity, expected_lengths, expected_positions, expected_slots in (
        (0, 257, [255, 256, 257], [255, 256], [1023, 512]),
        (0, 256, [255, 256, 0], [255, 0], [1023, 0]),
        (0, 255, [255, 0, 0], [0, 0], [0, 0]),
        (-1, 257, [0, 0, 0], [0, 0], [0, 0]),
        (1, 257, [0, 0, 0], [0, 0], [0, 0]),
    ):
        pool.fill_(request)
        _draft_chain_window[(1,)](
            ids,
            accepted,
            pool,
            valid,
            table,
            window,
            selected,
            lengths,
            positions,
            slots,
            valid.numel(),
            capacity,
            256,
            num_warps=1,
        )
        assert lengths.tolist() == expected_lengths
        assert positions.tolist() == expected_positions
        assert slots.tolist() == expected_slots


def verify_layers(f, dev, rank):
    from tokenspeed_kernel_ppu.ops.monokernel.experts import (
        TP8Workspace2048 as TP8Workspace,
    )
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.moe import qwen4_moe_tp8

    def load(prefix):
        return {
            k.removeprefix(prefix): f.get_tensor(k)
            for k in f.keys()
            if k.startswith(prefix)
        }

    run = Qwen4.TP8Decode(dist.group.WORLD, dev)
    w = load("model.language_model.layers.0.")
    g = Qwen4.pack_target(w, rank, dev)
    x = torch.randn(4, 8192, device=dev, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    for dtype in (torch.float32, torch.bfloat16):
        # The serving arena interleaves layer views and reserves row 0 in scratch.
        state = Qwen4.DeltaState.allocate(dev, state_dtype=dtype)
        state = state._replace(
            conv=state.conv.new_empty(4, 1024, 3)[::2].normal_(),
            state=state.state.new_empty(4, 4, 128, 128)[::2].normal_(),
            page=state.page.fill_(1),
            windows=state.windows.new_empty(10, 1024, 3)[::2],
            destinations=state.destinations + 1,
        )
        initial = state.state[1].clone()
        for hidden in [x[:, :2048].contiguous(), x]:
            run.gdn(hidden, y, g, state, next_hc=g[0][0] if hidden is x else None)
            equal_on_all_ranks(y)
            delta_check(run.scratch, g, state)
            torch.testing.assert_close(state.state[1], initial, rtol=0, atol=0)
    expected, inject = hc(run.scratch.residual, w, "mlp")
    check("HC", run.scratch.mixed, expected)
    check("HC injection", run.scratch.inject, inject)

    # Compare the fused groups with the split-K standalone path before TP reduction.
    reference = TP8Workspace(dev)
    local = qwen4_moe_tp8(
        run.scratch.mixed, g[2], reference, torch.empty_like(run.scratch.local)
    )
    routes = reference.ids.numel()
    size = routes * 32
    fused = run.moe.parts.view(torch.uint8).flatten()
    for actual, expected in (
        (run.moe.ids, reference.ids),
        (run.moe.probs, reference.probs),
        (fused[:size], reference.packed.flatten()[:size]),
        (fused[size : size + routes * 2], reference.scales.flatten()[: routes * 2]),
        (run.scratch.local, local),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Each CTA selects its own expert, including ties at the top-8 cutoff.
    tied = g[2]._replace(router=torch.zeros_like(g[2].router))
    run.gdn(x, y, (g[0], g[1], tied), state)
    qwen4_moe_tp8(run.scratch.mixed, tied, reference, local)
    order = torch.arange(8, device=dev, dtype=run.moe.ids.dtype)
    torch.testing.assert_close(run.moe.ids, order.expand_as(run.moe.ids))
    torch.testing.assert_close(run.moe.probs, torch.full_like(run.moe.probs, 0.125))
    torch.testing.assert_close(run.scratch.local, local, rtol=0, atol=0)

    with torch.random.fork_rng(devices=[dev]):
        verify_ple(run, dev, rank, g, state)

    cache = make_cache(dev)
    a = Qwen4.pack_target(load("model.language_model.layers.3."), rank, dev)
    with pytest.raises(ValueError, match="staging or score"):
        run.qsa(x, y, a, cache._replace(pitch=cache.pitch - 64))
    with pytest.raises(ValueError, match="page tables"):
        run.qsa(x, y, a, cache._replace(blocks=cache.blocks[:-1]))
    check_large_kv_offset(run, x, y, a, cache)
    with pytest.raises(ValueError, match="No prepared HC"):
        run.gdn(x, y, g, state, prepared=True)

    # A chain must preserve each residual stream, the QSA cache writes and
    # the uncommitted GDN replay payload at both handoffs.
    prepare_step(cache, 131072, 4, 131076)

    def chain(fused):
        first, second, last = (torch.empty_like(x) for _ in range(3))
        run.gdn(x, first, g, state, next_layer=a if fused else None)
        run.qsa(
            first, second, a, cache, prepared=fused, next_layer=g if fused else None
        )
        run.gdn(second, last, g, state, prepared=fused)
        return [
            first,
            second,
            last,
            state.replay.clone(),
            *(v.clone() for v in cache.staging),
        ]

    reference = chain(False)
    for actual, expected in zip(chain(True), reference, strict=True):
        torch.testing.assert_close(
            actual.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )

    # At 139264 tokens some programs own a second tile of QSA scores.
    for base in [0, 29, 31, 32, 2045, 2048, 2049, 131072, 139264]:
        prepare_step(cache, base, 4, base + 4)
        run.qsa(x, y, a, cache, next_hc=g[0][0])
        logical = torch.arange(base, base + 4, device=dev)
        torch.testing.assert_close(cache.staging[2], logical)
        torch.testing.assert_close(cache.staging[1], cache.pos.T)
        recent = cache.ring[logical // 64].long() * 64 + logical % 64
        torch.testing.assert_close(cache.staging[3], recent)
        equal_on_all_ranks(y)
        attn_check(run.scratch, cache, base, 4, "qsa")
        if base == 131072:
            # Reuse an HC weight set from the sample as a stand-in for the final mixer.
            streams = y.clone()
            final_hc = Qwen4.pack_hc(w, "attn_hyper_connection.", dev, False)
            run.qsa(x, y, a, cache, final_hc=final_hc, next_hc=final_hc)
            torch.testing.assert_close(y, streams, rtol=0, atol=0)
            expected, _ = hc(streams, w, "attn")
            check("final HC", run.scratch.mixed, expected)
    cache.fields[1].zero_()
    run.qsa(x, y, a, cache)
    attn_check(run.scratch, cache, 139264, 4, "tied")
    verify_draft(run, f, dev, rank, x, load("mtp."))
    dist.barrier()


def verify_draft(run, f, dev, rank, x, mtp):
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4
    from tokenspeed_kernel_ppu.ops.monokernel.packing import pack_matrix

    cache = make_cache(dev, draft=True)
    d = Qwen4.pack_draft(mtp, rank, dev)
    fc_hidden = mtp["fc_hidden.weight"].to(dev).float()
    fc_embedding = mtp["fc_embedding.weight"].to(dev).float()
    del mtp
    emb = (
        f.get_tensor("model.language_model.embed_tokens.weight")
        .chunk(8)[rank]
        .contiguous()
        .to(dev)
    )
    raw_head = f.get_tensor("lm_head.weight").chunk(8)[rank].contiguous().to(dev)
    head = pack_matrix(raw_head)
    dy = torch.empty_like(x[:1])
    selected = torch.empty(1, device=dev, dtype=torch.int32)
    ids = torch.tensor([142, 17000, 40111, 248311], device=dev, dtype=torch.int64)
    out = torch.empty(31040, dtype=torch.bfloat16, device=dev)

    projected = run.prepare_draft_embedding(emb, d)
    with pytest.raises(ValueError, match="different weights"):
        stale = projected._replace(norm=projected.norm.clone())
        run.draft(
            ids, x, selected, dy, d, cache, stale, head, out, torch.empty_like(selected)
        )
    for accepted_row in range(4):
        # The second follow-up crosses a KV page for accepted_row == 1.
        draft_base = (131072, 131069, 131072, 139264)[accepted_row]
        reference = cache._replace(
            seq_lens=cache.seq_lens.clone(),
            pos=cache.pos.clone(),
            fields=tuple(
                torch.empty_strided(
                    t.shape, t.stride(), dtype=t.dtype, device=t.device
                ).copy_(t)
                for t in cache.fields
            ),
            scores=cache.scores.clone(),
            k=cache.k.clone(),
            v=cache.v.clone(),
            staging=tuple(t.clone() for t in cache.staging),
        )
        dtype = torch.int32 if accepted_row < 2 else torch.int64
        window = torch.empty(4, dtype=dtype, device=dev)
        sampled_rows = []
        selected.fill_(accepted_row)
        for step in (0, 1, 2):
            length = draft_base + accepted_row + step + 1
            step_cache = prepare_step(
                cache, length - 1 if step else draft_base, 1 if step else 4, length
            )
            draft_ids = window[step : step + 1] if step else ids
            token = window[step + 1 : step + 2]
            run.draft(
                draft_ids.int() if accepted_row < 2 else draft_ids,
                x if not step else dy,
                selected.long() if accepted_row % 2 else selected,
                dy,
                d,
                step_cache,
                emb,
                head,
                out,
                token,
            )
            if step == 0 and accepted_row < 3:
                # Catch-up owns only the accepted prefix, even on full rejection.
                tail = step_cache.staging[3][accepted_row + 1 : 4].long()
                assert torch.equal(cache.k[tail], reference.k[tail])
                assert torch.equal(cache.v[tail], reference.v[tail])
            sampled_rows.append(out.clone())
            equal_on_all_ranks(dy)
            # Reconstruct both FC projections, including the BF16 rounding
            # before their sum is broadcast over the four residual streams.
            rows = draft_ids.numel()
            local = draft_ids % emb.shape[0]
            vec = emb[local].float()
            vec[draft_ids // emb.shape[0] != rank] = 0
            dist.all_reduce(vec)
            vec = torch.nn.functional.rms_norm(
                vec, (2048,), 1 + d[3][0].float(), 1.0e-6
            )
            streams = run.scratch.hidden[:rows].reshape(-1, 2048).float()
            h_fc = (streams @ fc_hidden.T).bfloat16().view(rows, 4, 2048)
            e_fc = (vec.bfloat16().float() @ fc_embedding.T).bfloat16()
            check(
                "draft input projection",
                run.scratch.draft[:rows].view(rows, 4, 2048),
                h_fc + e_fc[:, None, :],
                0.005,
            )
            check(
                "vocabulary projection",
                out,
                raw_head.float() @ run.scratch.mixed[0].float(),
                0.005,
            )
            attn_check(
                run.scratch,
                cache,
                draft_base + accepted_row + step,
                1,
                f"draft-{accepted_row}-{step}",
            )
            vals = [torch.empty_like(out) for _ in range(8)]
            dist.all_gather(vals, out)
            assert token.item() == torch.cat(vals).argmax().item()

        first = prepare_step(reference, draft_base, 4, draft_base + 4)
        prefixes = []
        live_ids = ids.clone()
        live_pos = first.pos.clone()
        if accepted_row % 2:
            live_pos = live_pos[:1].expand(3, 4)
        live_cache = first._replace(
            pos=live_pos,
            strides=(*first.strides[:2], live_pos.stride(0), *first.strides[3:]),
        )

        def release_window():
            prefixes.append("window")
            live_ids.zero_()
            live_pos[:1].zero_()

        request = dict(
            accepted=selected + 1,
            pool_index=torch.tensor([1], device=dev),
            valid_lengths=torch.tensor([0, draft_base], device=dev, dtype=torch.int32),
        )
        proposals = run.draft_chain(
            live_ids,
            x,
            d,
            live_cache,
            projected if accepted_row % 2 else emb,
            head,
            **request,
            on_window=release_window,
            on_prefix=lambda: prefixes.append("prefix"),
        )
        assert prefixes == ["window", "prefix"]
        assert proposals.dtype == torch.int32 and proposals.shape == (1, 4)
        assert proposals[0, 0].item() == ids[accepted_row].item()
        assert torch.equal(proposals[0, 1:], window[1:].int())
        assert torch.equal(first.k, cache.k)
        assert torch.equal(first.v, cache.v)
        for got, expected in zip(
            (*first.fields, *first.staging[:3]),
            (*cache.fields, *cache.staging[:3]),
            strict=True,
        ):
            torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)

        # Replay the reference choices so all three steps see the
        # same prefix, including the follow-up across a page boundary.
        observed = []

        def choose(logits, step):
            assert step == len(observed)
            observed.append(logits.flatten().clone())
            return window[step + 1 : step + 2]

        sampled = run.draft_chain(
            ids, x, d, first, projected, head, **request, sample=choose
        )
        assert torch.equal(sampled, proposals)
        for got, expected in zip(observed, sampled_rows, strict=True):
            assert torch.equal(got, expected)

        # Capture with a persistent handoff and compare all accepted widths
        # against eager execution on the unprojected vocabulary.
        for overlap in (False, True):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = run.draft_chain(
                    live_ids if overlap else ids,
                    x,
                    d,
                    live_cache if overlap else first,
                    projected,
                    head,
                    **request,
                    on_window=release_window if overlap else None,
                )
            for _ in range(3):
                # Refill the source between replays. The callback in the
                # graph overwrites it as soon as the snapshot is ready.
                if overlap:
                    live_ids.copy_(ids)
                    live_pos[:1].copy_(first.pos[:1])
                graph.replay()
                torch.testing.assert_close(replay, proposals, rtol=0, atol=0)
                equal_on_all_ranks(replay)
                assert torch.equal(first.k, cache.k)
                assert torch.equal(first.v, cache.v)
                if overlap:
                    assert not live_ids.any() and not live_pos[0].any()

    # A stopped request still executes all three graph launches. Even if
    # the catch-up slots point to real pages, no cache entry may change.
    first = prepare_step(cache, 0, 4, 4)
    pages = (first.k, first.v, *first.fields)
    before = [field.clone() for field in pages]
    run.draft_chain(
        ids,
        x,
        d,
        first,
        projected,
        head,
        accepted=torch.zeros_like(selected),
        pool_index=torch.zeros_like(selected),
        valid_lengths=torch.zeros_like(selected),
    )
    for field, expected in zip(pages, before, strict=True):
        torch.testing.assert_close(field, expected, rtol=0, atol=0)

    # Graph warmup can produce NaN logits. Exercise a tied vocabulary,
    # a missing rank and all ranks missing, including a stopped input.
    warm_ids = torch.tensor([1, 1, -1, 0], dtype=torch.int32, device=dev)
    warm_cache = prepare_step(cache, 0, 4, 3)
    selected.fill_(2)
    warm_head = torch.zeros_like(head)
    for missing in (0, 1, 8):
        if rank < missing:
            warm_head.fill_(float("nan"))
        run.draft(warm_ids, x, selected, dy, d, warm_cache, emb, warm_head, out, token)
        assert token.item() == (missing * 31040 if missing < 8 else -1)


@pytest.mark.skipif(
    not os.environ.get("QWEN4_TP8_SAMPLE"), reason="Needs the Qwen4 layer sample"
)
def test_qwen4_decode_tp8(qwen_tp8_device):
    from safetensors import safe_open

    dev = qwen_tp8_device
    rank = dev.index
    torch.manual_seed(49)
    with safe_open(os.environ["QWEN4_TP8_SAMPLE"], framework="pt", device="cpu") as f:
        verify_layers(f, dev, rank)


@pytest.mark.parametrize("width", [4, 16], ids=["chain", "tree"])
def test_tree_peer_replay(qwen_tp8_device, width):
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4

    dev = qwen_tp8_device
    rank = dev.index
    run = Qwen4.TP8Decode(dist.group.WORLD, dev, max_rows=width)
    torch.manual_seed(119 + rank)
    verify_peer_transfers(run, dev, rank, width)
    verify_argmax(run, dev, rank, width)
    if width == 4:
        verify_greedy_chain(run, dev, rank)
        verify_draft_window(dev)
        verify_selector(run, make_cache(dev))
    else:
        verify_tree_exchange(run, dev, rank)
    dist.barrier()


def test_tree_qsa_peer_replay(qwen_tp8_device):
    from tokenspeed_kernel_ppu.ops.monokernel.layer import Qwen4

    dev = qwen_tp8_device
    rank = dev.index
    run = Qwen4.TP8Decode(dist.group.WORLD, dev, max_rows=16)
    verify_tree_qsa_peers(run, dev, rank)
    dist.barrier()
