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


"""Single-request TP8 verification across the recurrent layers and their QSA."""

import torch
from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.gdn import qwen4_gdn_tp8, qwen38_gdn_tp8
from tokenspeed_kernel_ppu.ops.monokernel.qsa import qwen4_qsa_tp8, qwen38_qsa_tp8
from tokenspeed_kernel_ppu.ops.monokernel.sync import SYNC_LIBS, _sync


@gluon.jit(do_not_specialize=["rank"])
def chain_block_tp8(
    c,
    peers,
    rank,
    x,
    tmp,
    y,
    packed,
    states,
    cache,
    t,
    s,
    final_hc,
    hints,
    continuation,
    prepared: gl.constexpr,
    HIDDEN: gl.constexpr,
    ROWS: gl.constexpr,
):
    # The first block starts after PLE, so it has just two GDN layers.
    # All other blocks consume the mix prepared by the preceding QSA.
    for i in gl.static_range(len(states)):
        # Keep the large GDN bodies in separate uniform control-flow regions.
        # Each valid state has a nonempty convolution buffer. The uniform
        # guard prevents Sail from keeping common address arithmetic live
        # through the other three layers (and spilling to local memory).
        if states[i][0].to(gl.int64) != 0:
            follow = packed[i + 1][0][0]
            advance = (follow, packed[i + 1][1][0])
            source = x if i == 0 else (y if (len(states) - i) % 2 else tmp)
            dest = tmp if (len(states) - i) % 2 else y
            if HIDDEN == 2560:
                qwen38_gdn_tp8(
                    c,
                    peers,
                    rank,
                    source,
                    dest,
                    packed[i][0],
                    packed[i][1],
                    packed[i][2],
                    states[i],
                    t,
                    s,
                    (follow[1], None),
                    4 * HIDDEN,
                    advance,
                    prepared or i != 0,
                    None,
                    ROWS,
                    block_hc=True,
                )
            else:
                qwen4_gdn_tp8(
                    c,
                    peers,
                    rank,
                    source,
                    dest,
                    packed[i][0],
                    packed[i][1],
                    packed[i][2],
                    states[i],
                    t,
                    s,
                    (follow[1], None),
                    4 * HIDDEN,
                    advance,
                    prepared or i != 0,
                    None,
                    stage_qkv=i != 0,
                    block_hc=True,
                )
            # finish() leaves the handoff without a grid fence. Qwen4
            # issues the next QKV copy before that fence. On Qwen3.8 it
            # must also retire the readers of the shared peer epoch.
            if HIDDEN == 2560:
                _sync(c)

    if HIDDEN == 2560:
        qwen38_qsa_tp8(
            c,
            peers,
            rank,
            tmp,
            y,
            packed[-1][0],
            packed[-1][1],
            packed[-1][2],
            cache,
            t,
            s,
            final_hc,
            hints,
            continuation,
            True,
            ROWS,
            block_hc=True,
        )
    else:
        qwen4_qsa_tp8(
            c,
            peers,
            rank,
            tmp,
            y,
            packed[-1][0],
            packed[-1][1],
            packed[-1][2],
            cache,
            t,
            s,
            final_hc,
            hints,
            continuation,
            True,
            stage_qkv=True,
            block_hc=True,
        )


def launch_block(
    run, x, y, packed, states, cache, *, rows, prepared, next_layer, final_hc
):
    """Bind each layer's own weights, convolution windows and replay payload."""
    if len(states) not in (2, 3) or len(packed) != len(states) + 1:
        raise ValueError("A chain block requires two or three GDN layers and a QSA")
    if rows > run.scratch.mixed.shape[0]:
        raise ValueError("Insufficient workspace for the chain block")
    if x.data_ptr() == y.data_ptr() or any(st.conv.numel() == 0 for st in states):
        raise ValueError(
            "Block verification requires distinct buffers and nonempty convolution states"
        )
    if (final_hc is None) == (next_layer is None):
        raise ValueError("Provide either the final mixer or the following layer")
    if cache.tree is not None or any(st.tree is not None for st in states):
        raise ValueError("A chain block cannot verify tree nodes")
    if any(st.conv.device != x.device for st in states):
        raise ValueError("ReplaySSM and activations must share a device")
    width = 4 * run.layout.hidden
    run._check(x, (rows, width), torch.bfloat16)
    run._check(y, (rows, width), torch.bfloat16)
    cache.check(x.device, rows, draft=False)
    if run.layout.hidden == 2560:
        keys, positions, tags, _ = cache.staging
        if (
            keys.numel() < 128 * rows
            or positions.numel() < 3 * rows
            or tags.numel() < rows
        ):
            raise ValueError("Incomplete QSA verification staging")
        blocks = run.draft_blocks
    else:
        blocks = run.blocks
    operands = tuple(st.kernel_args(chain_rows=rows) for st in states)
    hints, continuation = run._next_mixer(x, packed[0], prepared, final_hc, next_layer)
    kernel = chain_block_tp8[(blocks,)](
        run.counter,
        run.peers,
        run.rank,
        x,
        torch.empty_like(y),
        y,
        tuple(packed),
        operands,
        cache,
        run.scratch,
        run.moe,
        final_hc,
        hints,
        continuation,
        prepared,
        run.layout.hidden,
        rows,
        num_warps=4,
        launch_cooperative_grid=True,
        extern_libs=SYNC_LIBS,
    )
    if next_layer is not None:
        run._prepared = (y, next_layer)
    return kernel
