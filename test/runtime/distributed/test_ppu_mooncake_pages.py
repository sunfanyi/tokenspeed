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

import ctypes as c

import pytest

from tokenspeed.runtime.pd.host_peer import mooncake_library


@pytest.mark.parametrize("operation", ["write", "read"])
def test_ppu_mooncake_transfers_noncontiguous_pages(operation):
    """Exercise the host C ABI against an SDK peer over loopback TCP."""
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_ppu:
        pytest.skip("requires a PPU SDK image")
    from mooncake.engine import TransferEngine

    lib = c.CDLL(mooncake_library())
    lib.ts_mooncake_create.argtypes = [c.c_char_p] * 4
    lib.ts_mooncake_create.restype = c.c_void_p
    lib.ts_mooncake_destroy.argtypes = [c.c_void_p]
    lib.ts_mooncake_destroy.restype = None
    lib.ts_mooncake_register.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
    lib.ts_mooncake_unregister.argtypes = [c.c_void_p, c.c_void_p]
    transfer = getattr(lib, f"ts_mooncake_{operation}_pages")
    indices = c.POINTER(c.c_int64)
    transfer.argtypes = [
        c.c_void_p,
        c.c_char_p,
        indices,
        indices,
        c.c_size_t,
        indices,
        c.c_size_t,
        c.c_size_t,
    ]

    host = "127.0.0.1"
    peer = TransferEngine()
    assert peer.initialize(host, "P2PHANDSHAKE", "tcp", "") == 0
    target = f"{host}:{peer.get_rpc_port()}".encode()
    engine = lib.ts_mooncake_create(host.encode(), b"P2PHANDSHAKE", b"tcp", b"")
    assert engine
    source = (c.c_uint8 * 64)(*range(64))
    dest = (c.c_uint8 * 64)(*[255] * 64)
    local, remote = (source, dest) if operation == "write" else (dest, source)
    try:
        assert peer.register_memory(c.addressof(remote), len(remote)) == 0
        assert lib.ts_mooncake_register(engine, c.addressof(local), len(local)) == 0
        # Two fields across two pages. A batch of three splits the second field.
        fields = (c.c_int64 * 10)(
            c.addressof(source),
            8,
            c.addressof(dest),
            6,
            2,
            c.addressof(source) + 32,
            5,
            c.addressof(dest) + 32,
            7,
            3,
        )
        pair = c.c_int64 * 2
        assert transfer(engine, target, pair(2, 0), pair(1, 3), 2, fields, 2, 3) == 0
        expected = bytearray([255] * 64)
        expected[6:8], expected[18:20] = bytes(source[16:18]), bytes(source[0:2])
        expected[39:42], expected[53:56] = bytes(source[42:45]), bytes(source[32:35])
        assert bytes(dest) == expected
        assert lib.ts_mooncake_unregister(engine, c.addressof(local)) == 0
        assert peer.unregister_memory(c.addressof(remote)) == 0
    finally:
        lib.ts_mooncake_destroy(engine)
