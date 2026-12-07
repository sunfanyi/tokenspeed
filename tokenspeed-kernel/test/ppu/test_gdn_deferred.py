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

"""Deferred GDN verify on PPU across graph replays and state-page transitions."""

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    gdn_l2norm,
    torch_gdn_recurrence,
)
from tokenspeed_kernel.ops.attention.gdn import GdnPendingReplay, gdn_decode_mtp
from tokenspeed_kernel.platform import current_platform
from utils import move_pages_past_int32

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize("normalize,large_offset", [(True, False), (False, True)])
def test_deferred_gdn_state_and_outputs(normalize, large_offset):
    # Include all accepted lengths, an already committed row, and a stale page.
    batch, capacity, heads, vheads, dim = 7, 9, 1, 4, 128
    rng = torch.Generator(device="cuda").manual_seed(173)

    def rand(*shape):
        return (torch.randn(shape, device="cuda", generator=rng) * 0.125).bfloat16()

    def window():
        q, k = [rand(batch, 4, heads, dim * 2)[..., ::2] for _ in range(2)]
        return (
            q,
            k,
            rand(batch, 4, vheads, dim),
            rand(batch, 4, vheads),
            rand(batch, 4, vheads),
        )

    log_a, dt_bias = (rand(vheads).float() for _ in range(2))
    state = rand(batch + 1, vheads + 1, dim, dim)[:, :vheads]
    pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    if large_offset:
        (state,), pages = move_pages_past_int32((state,), pages)
    live = pages.long()
    initial = state[live].clone()
    old = [window(), window()]
    q, k, v, a, b = window()
    width = (heads + vheads) * dim + 2 * vheads
    payload = torch.zeros(
        2, 2, capacity * 4, width, device="cuda", dtype=torch.bfloat16
    )
    steps = torch.zeros(2, capacity, device="cuda", dtype=torch.int32)
    saved_pages = torch.full((2, 2, capacity), -1, device="cuda", dtype=torch.int32)
    for bank, (_, pk, pv, pa, pb) in enumerate(old):
        shape = (batch * 4, -1)
        payload[bank, 1, : batch * 4] = torch.cat(
            [t.reshape(shape) for t in (pk, pv, pa, pb)], -1
        )
        steps[bank, :batch] = (torch.arange(batch, device="cuda") + bank) % 5
        saved_pages[bank, 1, :batch] = pages
        saved_pages[bank, 1, batch - 1] = -1
    rows = torch.arange(batch - 1, -1, -1, device="cuda", dtype=torch.int32)
    # The new batch has reversed order. One request has no retained payload.
    codes = rows.clone()
    codes[1] = -1
    indices = pages.flip(0).contiguous()
    next_bank = torch.ones(1, device="cuda", dtype=torch.int32)
    lengths = steps if large_offset else torch.zeros_like(steps[:1, :batch])
    pending = GdnPendingReplay(payload, 1, codes, lengths, saved_pages, next_bank)

    def forward():
        return gdn_decode_mtp(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=log_a,
            dt_bias=dt_bias,
            initial_state=state,
            initial_state_indices=indices,
            num_householder=1,
            decay_lower_bound=None,
            scale=0.0625,
            disable_state_update=True,
            use_qk_l2norm=normalize,
            intermediate_states_buffer=None,
            output_state_indices=None,
            output_state=None,
            tree_ancestors=None,
            replay_payload=None,
            pending_replay=pending,
        )

    def reference(inputs, start):
        rq, rk, rv, ra, rb = (x.double() for x in inputs)
        if normalize:
            rq, rk = gdn_l2norm(rq, 1e-6), gdn_l2norm(rk, 1e-6)
        return torch_gdn_recurrence(
            rq,
            rk,
            rv,
            gdn_gate(ra, dt_bias.double(), log_a.double()),
            rb.sigmoid(),
            start,
            scale=0.0625,
            parents=None,
            compute_dtype=torch.float64,
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward()
    state[live] = initial
    for bank in (0, 1):
        next_bank.fill_(1 - bank)
        codes.copy_(rows + bank * capacity)
        codes[1] = -1
        before = state[live].double()
        _, history = reference(old[bank], before)
        count = steps[bank, :batch].long()
        owns = (count > 0) & (saved_pages[bank, 1, :batch] == pages)
        owns[batch - 2] = False
        if lengths.shape[0] == 1:
            # Snapshot filters stale pages and lays out lengths in the new batch order.
            codes[0] = -1
            lengths[0].copy_(torch.where(owns, count, 0).flip(0))
        accepted = torch.where(
            owns[:, None, None, None],
            history[torch.arange(batch), (count - 1).clamp_min(0)],
            before,
        )
        expected, _ = reference((q, k, v, a, b), accepted.flip(0))
        graph.replay()
        torch.testing.assert_close(out.double(), expected, atol=5e-4, rtol=8e-3)
        torch.testing.assert_close(
            state[live], accepted.bfloat16(), atol=5e-4, rtol=8e-3
        )
        assert torch.equal(state[live][~owns], before.bfloat16()[~owns])
