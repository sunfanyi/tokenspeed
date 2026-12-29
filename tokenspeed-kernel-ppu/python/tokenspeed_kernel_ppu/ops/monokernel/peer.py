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

import ctypes as C
from weakref import finalize

import torch
import torch.distributed as dist
from tokenspeed_kernel_ppu._triton import gl, gluon
from tokenspeed_kernel_ppu.ops.monokernel.layout import VERIFY_SYNC_WORDS
from tokenspeed_kernel_ppu.ops.monokernel.primitives import lanes
from tokenspeed_kernel_ppu.ops.monokernel.sync import wait_tag


class Handle(C.Structure):
    _fields_ = [("data", C.c_ubyte * 64)]


def check(code):
    if code:
        raise RuntimeError(f"PPU IPC error {code}")


def release(api, peers, rank):
    for i, p in enumerate(peers):
        if p.value and i != rank:
            api.hggcIpcCloseMemHandle(p)
    api.hggcFree(peers[rank])


def connect(group, device, words):
    if dist.get_world_size(group) != 8:
        raise ValueError("Qwen TP8 needs eight local ranks")
    api = C.CDLL("libhggcrt1.so")
    rank = dist.get_rank(group)
    peers = [C.c_void_p() for _ in range(8)]
    handle = Handle()
    size = words * C.sizeof(C.c_uint64)
    addresses = torch.empty(8, device=device, dtype=torch.int64)
    check(api.hggcMalloc(C.byref(peers[rank]), C.c_size_t(size)))
    finalize(addresses, release, api, peers, rank)
    check(api.hggcMemset(peers[rank], 0, size))
    check(api.hggcIpcGetMemHandle(C.byref(handle), peers[rank]))
    blob = torch.tensor(list(handle.data), dtype=torch.uint8, device=device)
    handles = [torch.empty_like(blob) for _ in range(8)]
    dist.all_gather(handles, blob, group=group)
    for i, h in enumerate(handles):
        if i != rank:
            other = Handle.from_buffer_copy(bytes(h.cpu().tolist()))
            check(api.hggcIpcOpenMemHandle(C.byref(peers[i]), other, 1))
    addresses.copy_(
        torch.tensor([p.value for p in peers], device="cpu", dtype=torch.int64)
    )
    return addresses


@gluon.jit
def receive(ptr, tag):
    x = gl.atomic_load(ptr, sem="relaxed", scope="sys")
    return wait_tag(ptr.to(gl.int64), x, tag)


@gluon.jit
def begin(c):
    if gl.program_id(0) == 0:
        gl.store(c + 1, gl.load(c + 1) + 1)


@gluon.jit
def exchange_argmax(peers, rank, peak, tag, offset):
    # Only the low word carries the score and index. This also keeps the
    # all-NaN sentinel used during graph warmup out of the generation tag.
    payload = (tag.to(gl.int64) << 32) | (peak.to(gl.int64) & 0xFFFFFFFF)
    u = lanes(8)
    dest = gl.load(peers + u).to(gl.pointer_type(gl.int64))
    gl.atomic_store(
        dest + offset + rank,
        payload + u.to(gl.int64) * 0,
        sem="relaxed",
        scope="sys",
    )
    gl.barrier()
    local = gl.load(peers + rank).to(gl.pointer_type(gl.int64))
    keys = receive(local + offset + u, tag).to(gl.int32)
    values = keys & -65536
    best = gl.max(values, 0)
    indices = u * 31040 + 31039 - (keys & 65535)
    token = gl.min(gl.where(values == best, indices, 248320), 0)
    return gl.where(best == -2147483648, -1, token)


_SYNC_WORDS = gl.constexpr(VERIFY_SYNC_WORDS)


@gluon.jit(do_not_specialize=["rank"])
def verify_broadcast_tp8(
    epoch, peers, rank, packed, WORDS: gl.constexpr, OFFSET: gl.constexpr
):
    # The root publishes every packed word. The other ranks signal entry
    # before waiting, so the root cannot lap a reader by two epochs.
    tag = gl.load(epoch) + 1
    high = tag.to(gl.int64) << 32
    offset = OFFSET + (tag & 1) * _SYNC_WORDS
    root = gl.load(peers).to(gl.pointer_type(gl.int64)) + offset
    me = gl.load(peers + rank).to(gl.pointer_type(gl.int64)) + offset
    BLOCK: gl.constexpr = 128 if WORDS <= 128 else _SYNC_WORDS
    if rank == 0:
        L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        u = gl.arange(0, 8, layout=gl.SliceLayout(1, L))
        j = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, L))
        peers_out = gl.load(peers + u).to(gl.pointer_type(gl.int64)) + offset
        bits = gl.load(packed + j, j < WORDS, 0).to(gl.uint32).to(gl.int64)
        gl.atomic_store(
            peers_out[:, None] + j[None, :],
            (high | bits)[None, :] + u[:, None].to(gl.int64) * 0,
            mask=(u[:, None] != 0) & (j[None, :] < BLOCK),
            sem="relaxed",
            scope="sys",
        )
        gl.barrier()
        who = gl.arange(0, 8, layout=gl.BlockedLayout([1], [32], [4], [0]))
        receive(root + gl.maximum(who, 1), tag)
    else:
        gl.atomic_store(root + rank, high, sem="relaxed", scope="sys")
        gl.barrier()
        j2 = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [32], [4], [0]))
        value = receive(me + j2, tag)
        gl.store(packed + j2, value.to(gl.int32), j2 < WORDS)
    gl.barrier()
    gl.store(epoch, tag)
