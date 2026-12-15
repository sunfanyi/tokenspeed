// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cstdint>
#include <type_traits>

#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
using tvm::ffi::TensorView;
using BF16 = __ppu_bfloat16;

constexpr int kGroup = 64;

__device__ __forceinline__ unsigned shared_address(void const* ptr) {
  unsigned addr;
  asm volatile("{ .reg .u64 sp; ppu.cvta.to.shared.u64 sp, %1; "
               "ppu.cvt.u32.u64 %0, sp; }" : "=r"(addr) : "l"(ptr));
  return addr;
}

template <int Height, int Width = kGroup, int RowStep = 1>
__device__ __forceinline__ void read_tile(BF16* dst, const BF16* src,
                                          int rows, int ld, int row, int col) {
  const int64_t pitch = int64_t(ld) * RowStep * sizeof(BF16);
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
      "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
      :: "r"(shared_address(dst)), "l"(src), "r"(ld), "r"(rows), "r"(1),
         "r"(Width), "r"(Height), "r"(1), "l"(pitch), "l"(pitch * rows),
         "r"(col), "r"(row), "r"(0), "r"(Width == 32 ? 1 : 0) : "memory");
}

template <bool Transpose, int Width = kGroup>
__device__ __forceinline__ void read_fragment(unsigned addr, uint4& reg) {
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "
               "{%0,%1,%2,%3}, [%4], %5,%6,%7;"
               : "=r"(reg.x), "=r"(reg.y), "=r"(reg.z), "=r"(reg.w)
               : "l"(static_cast<int64_t>(addr)), "r"(Transpose ? Width : 1),
                 "r"(Transpose ? 1 : Width), "r"(Width == 32 ? 1 : 0) : "memory");
}

// PPU 1.5 tensor core, one 16 x 16 x 16 BF16 product with FP32 accumulators.
__device__ __forceinline__ void mma(float (&d)[8], uint4 a, uint4 b) {
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%16,%17,%18,%19,%20,%21,%22,%23};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
        "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
        "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]));
}

hggcStream_t active_stream(TensorView tensor) {
  auto dev = tensor.device();
  return static_cast<hggcStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));
}

// Match tl.sigmoid on the PPU, including the division used by its lowering.
__device__ __forceinline__ float gate_sigmoid(float value) {
  float exponent, reciprocal;
  asm("ppu.ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(-value * 0x1.715476p+0f));
  asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(reciprocal) : "f"(1.f), "f"(1.f + exponent));
  return reciprocal;
}

// Use the existing ppu Triton epilogue's FP32 rounding. Its short-vector
// lowering emits a rounded multiply and add; the wide-vector lowering fuses them.
__device__ __forceinline__ float mix_branch(float gate, float input, float sum, int hidden) {
  const float probability = gate_sigmoid(gate);
  if (hidden > 128) return fmaf(probability, input, sum);
  float product, result;
  asm("ppu.mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(probability), "f"(input));
  asm("ppu.add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(sum), "f"(product));
  return result;
}

template <int Width>
struct alignas(sizeof(BF16) * Width) GateVector { BF16 data[Width]; };

template <int Width>
__global__ void mix_projected_gates(const BF16* gates, const BF16* normalized,
                                    BF16* mixed, int hidden, int64_t count) {
  const int64_t offset = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * Width;
  if (offset >= count) return;
  const int64_t row = offset / hidden, channel = offset % hidden;
  float sums[Width] = {};
#pragma unroll
  for (int branch = 0; branch < 4; ++branch) {
    const int64_t i = (row * 4 + branch) * hidden + channel;
    const auto g = *reinterpret_cast<const GateVector<Width>*>(gates + i);
    const auto x = *reinterpret_cast<const GateVector<Width>*>(normalized + i);
#pragma unroll
    for (int j = 0; j < Width; ++j)
      sums[j] = mix_branch(__bfloat162float(g.data[j]), __bfloat162float(x.data[j]),
                           sums[j], hidden);
  }
  GateVector<Width> output;
#pragma unroll
  for (int j = 0; j < Width; ++j) output.data[j] = __float2bfloat16_rn(.25f * sums[j]);
  *reinterpret_cast<GateVector<Width>*>(mixed + offset) = output;
}

void hc_mix_gates(TensorView gates, TensorView normalized, TensorView mixed) {
  const int hidden = mixed.size(1);
  const int64_t count = mixed.size(0) * int64_t(hidden);
  if (!count) return;
  auto stream = active_stream(normalized);
  auto launch = [&](auto width_tag) {
    constexpr int width = decltype(width_tag)::value;
    const int64_t blocks = (count + width * 128 - 1) / (width * 128);
    mix_projected_gates<width><<<blocks, 128, 0, stream>>>(
        static_cast<const BF16*>(gates.data_ptr()), static_cast<const BF16*>(normalized.data_ptr()),
        static_cast<BF16*>(mixed.data_ptr()), hidden, count);
  };
  const uintptr_t pointers = reinterpret_cast<uintptr_t>(gates.data_ptr()) |
                             reinterpret_cast<uintptr_t>(normalized.data_ptr()) |
                             reinterpret_cast<uintptr_t>(mixed.data_ptr());
  if (hidden % 2 == 0 && pointers % alignof(GateVector<2>) == 0) {
    launch(std::integral_constant<int, 2>{});
  } else {
    launch(std::integral_constant<int, 1>{});
  }
  auto status = hggcGetLastError();
  TVM_FFI_ICHECK(status == hggcSuccess) << hggcGetErrorString(status);
}

// A warp computes one branch for 16 tokens and 16 channels. Keep the K tiles
// in their original order so BF16 gates agree with the vendor matrix product.
template <int M, int Stages>
__global__ void ppu_hc_small_up_and_mix(const BF16* activated, const BF16* normalized,
                                        const BF16* up, BF16* mixed, int rows,
                                        int hidden, int rank) {
  constexpr int stage_size = (M + 64) * kGroup;
  constexpr int warps = 4 * (M / 16);
  extern __shared__ __align__(128) uint16_t storage[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int branch = warp % 4, row_tile = warp / 4;
  const int row_start = blockIdx.y * M, channel = blockIdx.x * 16;
  float acc[8] = {};

  // Alternate two shared-memory groups: load the next K panels while the
  // current panels feed MMA. The wait and block barrier precede every read;
  // the bottom barrier prevents reuse until all warps consumed the panels.
  auto load = [&](int buffer, int base) {
    for (int panel = warp; panel < 5 * Stages; panel += warps) {
      const int stage = panel / 5, operand = panel % 5;
      const int k = base + stage * kGroup;
      if (k < rank) {
        BF16* tile = reinterpret_cast<BF16*>(storage) +
                     (buffer * Stages + stage) * stage_size;
        if (operand == 0) {
          read_tile<M>(tile, activated, rows, rank, row_start, k);
        } else {
          read_tile<16>(tile + (M + (operand - 1) * 16) * kGroup, up,
                        4 * hidden, rank, (operand - 1) * hidden + channel, k);
        }
      }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };
  load(0, 0);
  for (int base = 0; base < rank; base += Stages * kGroup) {
    const int buffer = (base / (Stages * kGroup)) % 2;
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (base + Stages * kGroup < rank) load(buffer ^ 1, base + Stages * kGroup);
#pragma unroll
    for (int stage = 0; stage < Stages; ++stage) {
      if (base + stage * kGroup < rank) {
        const unsigned origin =
            shared_address(storage + (buffer * Stages + stage) * stage_size) / 16;
        const unsigned a_base = origin + row_tile * 16 * kGroup / 8;
        const unsigned b_base = origin + (M + branch * 16) * kGroup / 8;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          uint4 a, b;
          read_fragment<false>(a_base + 2 * step, a);
          read_fragment<true>(b_base + 2 * step, b);
          mma(acc, a, b);
        }
      }
    }
    __syncthreads();
  }

  auto* gates = reinterpret_cast<BF16*>(storage);
#pragma unroll
  for (int item = 0; item < 8; ++item) {
    gates[((branch * (M / 16) + row_tile) * 8 + item) * 32 + lane] =
        __float2bfloat16_rn(acc[item]);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16; i += warps * 32) {
    const int tile = i / 256, item = (i / 32) % 8, owner = i % 32;
    const int row = row_start + tile * 16 + owner / 4 + (item / 2 % 2) * 8;
    const int col = channel + owner % 4 * 2 + item / 4 * 8 + item % 2;
    if (row < rows) {
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float gate = __bfloat162float(gates[j * M * 16 + i]);
        const float x = __bfloat162float(normalized[(int64_t(row) * 4 + j) * hidden + col]);
        sum = mix_branch(gate, x, sum, hidden);
      }
      mixed[int64_t(row) * hidden + col] = __float2bfloat16_rn(sum * .25f);
    }
  }
}

template <int M, int Stages>
void launch_small_up(TensorView activated, TensorView normalized, TensorView up,
                     TensorView mixed, hggcStream_t stream) {
  constexpr int shared = 2 * sizeof(BF16) * (M + 64) * kGroup * Stages;
  constexpr int threads = 32 * 4 * (M / 16);
  const int rows = mixed.size(0), hidden = mixed.size(1), rank = activated.size(1);
  ppu_hc_small_up_and_mix<M, Stages><<<dim3(hidden / 16, (rows + M - 1) / M),
                                         threads, shared, stream>>>(
      static_cast<const BF16*>(activated.data_ptr()), static_cast<const BF16*>(normalized.data_ptr()),
      static_cast<const BF16*>(up.data_ptr()), static_cast<BF16*>(mixed.data_ptr()), rows, hidden, rank);
}

// Warps processing adjacent channels share the same activation panel.
template <int M, int Channels>
__global__ void ppu_hc_large_up_and_mix(
    const BF16* activated, const BF16* up, const BF16* normalized, BF16* mixed,
    int rows, int hidden, int rank) {
  constexpr int N = 4 * Channels, warp_rows = M / 16;
  constexpr bool stage_input = Channels == 32;
  constexpr int warps = warp_rows * (Channels / 16);
  constexpr int stage_elements = (M + N) * 64;
  extern __shared__ __align__(128) uint16_t storage[];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int m = blockIdx.y * M, h = blockIdx.x * Channels;
  int row_tile = stage_input ? warp % warp_rows : warp;
  int col_tile = stage_input ? warp / warp_rows : 0;
  auto a_stage = [&](int s) { return reinterpret_cast<BF16*>(storage) + s * stage_elements; };
  auto b_stage = [&](int s) { return a_stage(s) + M * 64; };
  auto load = [&](int stage, int k) {
    if (warp == 0) read_tile<M>(a_stage(stage), activated, rows, rank, m, k);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (warp == (q + 1) % warps) {
        int src_row = q * hidden + h;
        read_tile<Channels>(b_stage(stage) + q * Channels * 64, up, 4 * hidden, rank, src_row, k);
      }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };
  float accum[4][8] = {};
  load(0, 0);
  for (int k = 0; k < rank; k += 64) {
    int s = (k / 64) % 2;
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (k + 64 < rank) {
      load(s ^ 1, k + 64);
    } else if constexpr (stage_input) {
      // With no next K panel, stage the four normalized branches in its
      // place. Each 64-byte row maps to two adjacent output warps.
      static_assert(4 * M * Channels <= stage_elements);
      if (warp < 4) {
        read_tile<M, Channels, 4>(a_stage(s ^ 1) + warp * M * Channels,
                                  normalized + warp * hidden, rows, hidden, m, h);
      }
      asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    }
    unsigned a_base = shared_address(a_stage(s)) / 16 + row_tile * 16 * 8;
    unsigned b_base = shared_address(b_stage(s)) / 16 + col_tile * 16 * 8;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      uint4 a, b[4];
      read_fragment<false>(a_base + 2 * step, a);
#pragma unroll
      for (int j = 0; j < 4; ++j) read_fragment<true>(b_base + j * Channels * 8 + 2 * step, b[j]);
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(accum[j], a, b[j]);
    }
    __syncthreads();
  }
  uint4 inputs[4];
  if constexpr (stage_input) {
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    unsigned base = shared_address(a_stage(((rank + 63) / 64) % 2)) / 16 +
                    row_tile * 16 * Channels / 8 + col_tile * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      read_fragment<false, Channels>(base + j * M * Channels / 8, inputs[j]);
  }
  // Each warp already owns every gate for a 16 x 16 output tile.
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    int row = m + row_tile * 16 + lane / 4 + (pair % 2) * 8;
    int col = h + col_tile * 16 + (lane % 4) * 2 + (pair / 2) * 8;
    if (row < rows && col < hidden) {
      float mixed0 = 0.0f, mixed1 = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float gate0 = __bfloat162float(__float2bfloat16_rn(accum[j][2 * pair]));
        float gate1 = __bfloat162float(__float2bfloat16_rn(accum[j][2 * pair + 1]));
        float2 x;
        if constexpr (stage_input) {
          x = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&inputs[j])[pair]);
        } else {
          x = __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(
              normalized + (int64_t(row) * 4 + j) * hidden + col));
        }
        mixed0 = mix_branch(gate0, x.x, mixed0, hidden);
        mixed1 = mix_branch(gate1, x.y, mixed1, hidden);
      }
      *reinterpret_cast<__ppu_bfloat162*>(mixed + int64_t(row) * hidden + col) =
          __floats2bfloat162_rn(mixed0 * .25f, mixed1 * .25f);
    }
  }
}

template <int M, int Channels>
void launch_large_up(TensorView activated, TensorView normalized, TensorView up,
                     TensorView mixed, hggcStream_t stream) {
  constexpr int shared = 2 * (M + 4 * Channels) * 64 * sizeof(BF16);
  constexpr int threads = 32 * (M / 16) * (Channels / 16);
  const int rows = mixed.size(0), hidden = mixed.size(1), rank = activated.size(1);
  dim3 grid(hidden / Channels, (rows + M - 1) / M);
  ppu_hc_large_up_and_mix<M, Channels><<<grid, threads, shared, stream>>>(
      static_cast<const BF16*>(activated.data_ptr()), static_cast<const BF16*>(up.data_ptr()),
      static_cast<const BF16*>(normalized.data_ptr()), static_cast<BF16*>(mixed.data_ptr()),
      rows, hidden, rank);
}

void fused_hc_up(TensorView activated, TensorView normalized, TensorView up, TensorView mixed) {
  auto stream = active_stream(normalized);
  // Two 12-KiB K panels overlap loading and MMA. The extra row warps improve
  // small-batch occupancy on PPU 1.5 without changing the ordered MMA or
  // BF16 gate rounding.
  if (mixed.size(0) <= 32) launch_small_up<32, 1>(activated, normalized, up, mixed, stream);
  else if (mixed.size(0) <= 64) launch_large_up<64, 16>(activated, normalized, up, mixed, stream);
  // Wider tiles halve the grid, leaving too few blocks at decode sizes.
  else if (mixed.size(0) < 4096) launch_large_up<128, 16>(activated, normalized, up, mixed, stream);
  else launch_large_up<128, 32>(activated, normalized, up, mixed, stream);
  auto status = hggcGetLastError();
  TVM_FFI_ICHECK(status == hggcSuccess) << hggcGetErrorString(status);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_hc_up, fused_hc_up);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_mix_gates, hc_mix_gates);
