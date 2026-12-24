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

"""Native fused GDN for four-token BF16 chain verification on PPU 1.5."""

import ctypes as ct
import logging
import shutil
import subprocess
from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel_ppu._native import compile_hgcc

_LOG = logging.getLogger(__name__)
# Measured occupancy of the 256-register Triton tile on PPU 1.5.
_TRITON_BLOCKS_PER_CU = 16
_ready: set[int] = set()


class _Args(ct.Structure):
    _fields_ = (
        [
            (name, ct.c_void_p)
            for name in [
                "q",
                "k",
                "v",
                "a",
                "b",
                "loga",
                "bias",
                "state",
                "ids",
                "payload",
                "codes",
                "steps",
                "pages",
                "out",
            ]
        ]
        + [(name, ct.c_int64) for name in ["page_stride", "bank_stride", "page_bank"]]
        + [
            (name, ct.c_int)
            for name in [
                "rows",
                "H",
                "V",
                "cap",
                "qs",
                "ks",
                "vs",
                "a_stride",
                "b_stride",
                "group",
                "prepared_lengths",
            ]
        ]
        + [("scale", ct.c_float)]
    )


@cache
def _library(device):
    """Build once before capture. Cache the actual CTA residency per device."""
    if not shutil.which("hgcc"):
        return None
    source = Path(__file__).with_suffix(".cu")
    try:
        binary = compile_hgcc(
            source,
            "gdn_verify_",
            flags=[
                "-x",
                "hg",
                "-arch=ppu_15",
                "-O3",
                "-std=c++17",
                "-Xcompiler=-fPIC",
                "-shared",
                str(source),
            ],
            headers=(),
            version="1",
        )
        lib = ct.CDLL(str(binary))
        lib.gdn_verify.argtypes = [ct.POINTER(_Args), ct.c_void_p]
        lib.gdn_verify.restype = ct.c_int
        lib.gdn_residency.argtypes = []
        lib.gdn_residency.restype = ct.c_int
        with torch.cuda.device(device):
            active = lib.gdn_residency()
    except (OSError, subprocess.CalledProcessError) as exc:
        _LOG.warning("HGCC deferred verify unavailable, keeping Triton (%s)", exc)
        return None
    return (lib, active) if active > 0 else None


def _prefer_native(work, cus, active):
    """Estimate launch waves for the two single-warp kernels.

    The 256-register Triton tile sustains 16 blocks per CU on PPU 1.5.
    Native setup amortizes beyond two Triton waves when the native kernel
    needs at most three waves for every four Triton waves.
    """

    def waves(blocks):
        per_wave = cus * blocks
        return (work + per_wave - 1) // per_wave

    triton_waves = waves(_TRITON_BLOCKS_PER_CU)
    return triton_waves > 2 and 4 * waves(active) <= 3 * triton_waves


def _supports(q, k, v, a, b, loga, bias, state, ids, pending):
    # GDN validates the BF16 bank geometry and int32 metadata upstream.
    # Check the additional constraints of vector loads and flattened token rows.
    rows, tokens, h, d = q.shape
    hv = v.shape[2]
    if (
        tokens != 4
        or d != 128
        or not 0 < rows <= 65535
        or not 0 < h <= hv <= 65535
        or hv % h
        or hv % 4
        or pending.pages.shape[2] > (2**31 - 1) // 2
    ):
        return False
    if (
        ids.dtype != torch.int32
        or ids.stride(0) != 1
        or state.dtype != torch.bfloat16
        or pending.payload.dtype != torch.bfloat16
        or state.stride()[1:] != (d * d, d, 1)
        or state.stride(0) < hv * d * d
        or state.stride(0) % 64
        or state.data_ptr() % 128
        or pending.payload.data_ptr() % 16
    ):
        return False
    for x in (loga, bias):
        if (
            x.device != q.device
            or x.dtype != torch.float32
            or x.shape != (hv,)
            or x.stride(0) != 1
        ):
            return False
    for x in (q, k, v, a, b):
        if (
            x.dtype != torch.bfloat16
            or x.stride(0) != 4 * x.stride(1)
            or not 0 < x.stride(1) < 2**31
            or x.stride(-1) != 1
        ):
            return False
    return all(
        x.stride(2) == 128 and x.stride(1) % 8 == 0 and x.data_ptr() % 16 == 0
        for x in (q, k, v)
    )


def hgcc_library_for(
    q,
    k,
    v,
    a,
    b,
    loga,
    bias,
    state,
    ids,
    pending,
    platform,
    *,
    force,
    warming,
):
    """Check the ABI even for forced launches. Only auto dispatch uses wave estimates."""
    work = q.shape[0] * v.shape[2]
    if (
        not force
        and not warming
        and work <= 2 * _TRITON_BLOCKS_PER_CU * platform.sm_count
    ):
        return None
    arch = platform.arch_version
    if not platform.is_ppu or (arch.major, arch.minor) != (1, 5):
        return None
    if not _supports(q, k, v, a, b, loga, bias, state, ids, pending):
        return None
    with torch.cuda.device(q.device):
        device = q.device.index
        if torch.cuda.is_current_stream_capturing() and device not in _ready:
            return None
        loaded = _library(device)
        _ready.add(device)
    if loaded is None:
        return None
    lib, active = loaded
    # Auto warmup preloads HGCC and lets Triton warm every fallback tile.
    if force or (not warming and _prefer_native(work, platform.sm_count, active)):
        return lib
    return None


def launch_hgcc_verify(q, k, v, a, b, loga, bias, state, ids, pending, scale, platform):
    lib = hgcc_library_for(
        q,
        k,
        v,
        a,
        b,
        loga,
        bias,
        state,
        ids,
        pending,
        platform,
        force=True,
        warming=False,
    )
    if lib is None:
        raise ValueError("HGCC deferred verify is unavailable for these inputs")
    batch, tokens, h, dim = q.shape
    hv = v.shape[2]
    out = q.new_empty((batch, tokens, hv, dim))
    scale = dim**-0.5 if scale is None else scale
    with torch.cuda.device(q.device):
        tensors = (
            q,
            k,
            v,
            a,
            b,
            loga,
            bias,
            state,
            ids,
            pending.payload[:, pending.layer],
            pending.rows,
            pending.steps,
            pending.pages[:, pending.layer],
            out,
        )
        args = _Args(
            *(x.data_ptr() for x in tensors),
            state.stride(0),
            pending.payload.stride(0),
            pending.pages.stride(0),
            batch,
            h,
            hv,
            pending.pages.shape[2],
            *(x.stride(1) for x in (q, k, v, a, b)),
            hv // h,
            pending.steps.shape[0] == 1,
            scale,
        )
        rc = lib.gdn_verify(ct.byref(args), torch.cuda.current_stream().cuda_stream)
        # State is mutable. Never retry after a native launch.
        if rc:
            raise RuntimeError(f"Deferred verify failed with HGGC code {rc}")
        return out
