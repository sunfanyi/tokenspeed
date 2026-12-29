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

"""Shape-independent Gluon operations for Qwen TP8 decode."""

from tokenspeed_kernel_ppu._triton import gl, gluon


@gluon.jit
def lanes(N: gl.constexpr):
    return gl.arange(0, N, layout=gl.BlockedLayout([1], [32], [4], [0]))


@gluon.jit
def bf(x):
    return x.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def sigmoid(v):
    return 1.0 / (1.0 + gl.exp(-v))


@gluon.jit
def _gdn_head_channels(d):
    # A warp covers one 128-channel head. Each lane takes four channels
    # eight apart. Consecutive lanes visit the four original warps.
    return (d % 4) * 8 + d // 16 + (d // 4 % 4) * 32


@gluon.jit
def _gdn_head_sum_squares(z):
    # Match the CTA reduction bit for bit. Reproduce its XOR 16 and 8
    # steps in registers first. The warp butterfly then combines offsets
    # 4, 2, 1 within each old warp, followed by 64 and 32 across warps.
    heads: gl.constexpr = z.shape[0]
    gl.static_assert(z.shape[1] == 128)
    even, odd = gl.split(gl.reshape(z * z, (heads, 64, 2)))
    x0, x16 = gl.split(gl.reshape(even, (heads, 32, 2)))
    x8, x24 = gl.split(gl.reshape(odd, (heads, 32, 2)))
    total = gl.sum((x0 + x16) + (x8 + x24), 1)
    return gl.convert_layout(total, gl.SliceLayout(1, z.type.layout))


@gluon.jit
def _hc_a_offset(row, col):
    # A single m16n16k16 step consumes four BF16 pairs per lane. Put
    # those pairs in the MMA register order (a0, a1, a2, a3) so that
    # fragment() can read each lane's operands as one 16-byte vector.
    lane = row % 8 * 4 + col % 8 // 2
    word = col % 16 // 8 * 2 + row // 8
    return col // 16 * 256 + lane * 8 + word * 2 + col % 2


@gluon.jit
def _tree_fp_offset(row, col):
    # Pack one 16x32 tile in MMA operand order. A lane reads the four
    # FP8 words for rows r and r+8, then their upper K halves, at once.
    lane = row % 8 * 4 + col % 16 // 4
    word = col % 32 // 16 * 2 + row // 8
    return col // 32 * 512 + lane * 16 + word * 4 + col % 4


@gluon.jit
def prefetch_weight(weight, worker, WORKERS: gl.constexpr, BYTES: gl.constexpr):
    # Each of the 128 threads issues one L2 hint per 128 bytes of packed weights.
    STRIDE: gl.constexpr = 128
    TILE: gl.constexpr = 128 * STRIDE
    gl.static_assert(BYTES % TILE == 0)
    tiles: gl.constexpr = BYTES // TILE
    base = weight.to(gl.pointer_type(gl.uint8))
    for i in gl.static_range(gl.cdiv(tiles, WORKERS)):
        tile = worker + i * WORKERS
        if tile < tiles:
            offset = (
                tile * TILE
                + gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [4], [0]))
                * STRIDE
            )
            gl.inline_asm_elementwise(
                "ppu.prefetch.global.L2 [$1 + 0];",
                constraints="=r,l",
                args=((base + offset).to(gl.int64),),
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )


@gluon.jit
def unpack_fragment(v):
    lo, hi = gl.split(gl.reshape(v, (128, 2, 2)))
    a, c = gl.split(lo)
    b, d = gl.split(hi)
    V: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    return (
        gl.convert_layout(a, V),
        gl.convert_layout(b, V),
        gl.convert_layout(c, V),
        gl.convert_layout(d, V),
    )


@gluon.jit
def _mx_product(a0, a2, data, zero, s0, s1, idx):
    return gl.inline_asm_elementwise(
        "ppu.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, {$8,$8,$9,$9}, "
        "{$10,$11,$12,$13}, {$14,$15,$16,$17,$18,$19,$20,$21}, {$22,$23}, $24, $24, 0;",
        constraints="=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,f,f,f,f,r,r,r",
        args=(a0, a2) + data + zero + (s0, s1, idx * 0),
        dtype=(gl.float32,) * 8,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def mma(a0, a2, w, acc, FP8: gl.constexpr, a1=None, a3=None):
    # Short tiles duplicate the low eight rows. A full tree supplies
    # both halves of A to the same instruction and reuses B for all rows.
    opcode: gl.constexpr = (
        "ppu.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
        if FP8
        else "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
    )
    if a1 is not None:
        return gl.inline_asm_elementwise(
            opcode + "{$0,$1,$2,$3,$4,$5,$6,$7}, {$8,$9,$10,$11}, "
            "{$12,$13,$14,$15}, {$16,$17,$18,$19,$20,$21,$22,$23};",
            constraints="=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,r,r,f,f,f,f,f,f,f,f",
            args=(a0, a1, a2, a3) + w + acc,
            dtype=(gl.float32,) * 8,
            is_pure=True,
            pack=1,
        )
    return gl.inline_asm_elementwise(
        opcode + "{$0,$1,$2,$3,$4,$5,$6,$7}, {$8,$8,$9,$9}, "
        "{$10,$11,$12,$13}, {$14,$15,$16,$17,$18,$19,$20,$21};",
        constraints="=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,f,f,f,f",
        args=(a0, a2) + w + acc,
        dtype=(gl.float32,) * 8,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def mma_rows(p, w, acc, FP8: gl.constexpr, STEPS: gl.constexpr, FULL: gl.constexpr):
    a0 = gl.load(p)
    a2 = gl.load(p + 4)
    if FULL:
        second = p + 8 * STEPS * 8
        return mma(a0, a2, w, acc, FP8, gl.load(second), gl.load(second + 4))
    else:
        return mma(a0, a2, w, acc, FP8)


@gluon.jit
def _bf16_key(scores, index, LAST: gl.constexpr):
    # BF16 scores occupy the high half of each FP32 word. Fold signed
    # zero and use the low half to prefer the lowest index on ties.
    bits = scores.to(gl.int32, bitcast=True)
    bits = gl.where(bits == -2147483648, 0, bits)
    return (bits ^ ((bits >> 31) & 0x7FFF0000)) | (LAST - index)


@gluon.jit
def _key_score(key):
    return ((key & -65536) ^ ((key >> 31) & 0x7FFF0000)).to(gl.float32, bitcast=True)


@gluon.jit
def _signed_byte(v):
    return (v + gl.where(v < 0.0, -0.5, 0.5)).to(gl.int8).to(gl.uint8, bitcast=True)


@gluon.jit
def _int_product(a, w, acc):
    # Even if all signs agree, 2560 * 127 * 127 fits in a signed int32.
    return gl.inline_asm_elementwise(
        "ppu.mma.sync.aligned.m16n16k32.row.col.s32.s8.s8.s32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, {$8,$9,$10,$11}, "
        "{$12,$13,$14,$15}, {$16,$17,$18,$19,$20,$21,$22,$23};",
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        args=a + w + acc,
        dtype=(gl.int32,) * 8,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _tree_positions(path, t):
    # Parents precede children. Remove this node and prepend the three
    # committed positions so that even the root has three taps to pop.
    # The padded mask fits in 19 bits, so its FP32 exponent gives the
    # highest set bit exactly, without chasing parent pointers.
    bits = ((path & ((1 << t) - 1)) << 3) | 7
    positions = (t,)
    for j in gl.static_range(3):
        bit = (bits.to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 127
        positions = (bit - 3,) + positions
        bits = bits ^ (1 << bit)
    return positions


@gluon.jit
def slot(Table, idx, page_size):
    page = gl.load(Table + idx // page_size).to(gl.int64)
    return gl.where(page > 0, page * page_size + idx % page_size, 0)


@gluon.jit
def rotate(x, Pos, Stride, Rope, N: gl.constexpr):
    # Interleaved MRoPE assigns 11/11/10 frequency pairs to the three axes.
    d = lanes(N)
    j = d % 32
    axis = gl.where(j % 3 == 1, 1, gl.where((j % 3 == 2) & (j < 30), 2, 0))
    p = gl.load(Pos + axis * Stride, d < 64, 0).to(gl.int64)
    angle = Rope + p * 64 + j
    c = gl.load(angle, d < 64, 1.0)
    s = gl.load(angle + 32, d < 64, 0.0)
    other = gl.gather(x, d ^ 32, axis=0)
    return x * c + gl.where(d < 32, -other, other) * s


@gluon.jit
def _emit_groups(dst, positions, values, key, ties, g, e):
    # A tile has at most 2048 scores. One prefix scan can carry both
    # the strictly greater and the tied counts in separate 16-bit halves.
    larger = (values > key).to(gl.int32)
    same = (values == key).to(gl.int32)
    counts = larger | (same << 16)
    prefix = gl.cumsum(counts, 0)
    gt = g + (prefix & 65535) - 1
    eq = e + (prefix >> 16) - 1
    gl.store(dst + gt, positions, larger != 0)
    gl.store(dst + 512 - ties + eq, positions, (same != 0) & (eq < ties))
    return gl.sum(counts, 0)
