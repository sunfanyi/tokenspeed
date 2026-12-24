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

#include <hggc_runtime.h>
#include <stdint.h>

namespace {
using BF = cutlass::bfloat16_t;
using Dense =
    std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>;
constexpr int BK = 64, WM = 64, WN = 64, STAGES = 4;
template <int BM, int BN>
using HeadGemm =
    deep_gemm::BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, BK, STAGES, true,
                                      false, false, true, Dense, BF, 1, false>;
using Convert = deep_gemm::epilogue::EpilogueElementTraits<BF>;

// Signed high word sorts like BF16. Collapse signed zero and ignore NaNs.
// A reduced key carries the winning column within the N warp.
__device__ __forceinline__ int pack(unsigned b, int col) {
  const unsigned mag = b & 0x7fffu;
  const unsigned ordered = (b & 0x8000u) ? -mag : b;
  return mag > 0x7f80u ? INT32_MIN : int((ordered << 16) | (0xffffu - col));
}
}  // namespace

template <int BM, int BN, typename Gemm = HeadGemm<BM, BN>>
__global__ __launch_bounds__(
    Gemm::MaxThreadsPerBlock,
    1) void head_bf16_local_max(const BF* x, const BF* w, uint16_t* out,
                                int* keys, int m, int n, int k, int first,
                                int rows) {
  extern __shared__ char smem[];
  deep_gemm::DenseGemmTileSchedulerArguments dims(m, n, k);
  deep_gemm::DenseGemmScheduler<BM, BN> sched(dims);
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
  const int wm = warp / Gemm::kWarpsN, wn = warp % Gemm::kWarpsN;
  const int lane = threadIdx.x % 32;
  const int u = lane / 4, v = lane % 4;
  const int lda = k, ldb = k;
  using ML = typename Gemm::Mainloop;
  const typename ML::Params p{x, w, m, n, k, lda, ldb};
  uint32_t bi, bj;
  while (sched.fetch_next_work(bi, bj)) {
    float acc[Gemm::kMmasPerWarpM][Gemm::kMmasPerWarpN][Gemm::kAccumPerThread] =
        {};
    ML::run(p, smem, warp, wm, wn, 0, bi * BM, bj * BN, acc);
    const int col0 = bj * BN + wn * WN;
    if (col0 >= n) continue;
    // Keep bounds checks out of the unrolled reduction for full warps.
    auto epilogue = [&](auto tail) {
      // The 16x16 TC02 atom has 4 lanes per row and two adjacent
      // column pairs per lane, separated by half an atom.
#pragma unroll
      for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = bi * BM + wm * WM + i * 16 + 8 * half + u;
          int best = INT32_MIN;
#pragma unroll
          for (int j = 0; j < WN / 16; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int idx = half * 2 + h * 4;
              const int col = 16 * j + 8 * h + 2 * v;
              const bool valid = !tail || col0 + col < n;
              const unsigned bits =
                  Convert::cvt_pack(acc[i][j][idx + 1], acc[i][j][idx]);
              if (valid && row >= first && row < first + rows)
                *reinterpret_cast<unsigned*>(out + int64_t(row - first) * n +
                                             col0 + col) = bits;
              const int pair =
                  max(pack(bits & 0xffffu, col), pack(bits >> 16, col + 1));
              best = valid ? max(best, pair) : best;
            }
          }
          best = max(best, __shfl_xor_sync(0xffffffffu, best, 1));
          best = max(best, __shfl_xor_sync(0xffffffffu, best, 2));
          if (v == 0 && row < m) keys[int64_t(col0 / WN) * m + row] = best;
        }
      }
    };
    if (col0 + WN <= n) {
      epilogue(std::false_type{});
    } else {
      epilogue(std::true_type{});
    }
  }
}

extern "C" int run_head_max(const BF* x, const BF* w, uint16_t* out, int* keys,
                            int m, int n, int k, int first, int rows, int sms,
                            hggcStream_t stream) {
  if (n % 2 || k % BK || m <= 0 || first < 0 || first > m || rows < 0 ||
      rows > m - first)
    return -1;

  // At most half a 256-row tile is live. Keep the warp MMA, K traversal
  // and BF16-to-key conversion identical while dropping inactive M warps.
  if (m <= 128) {
    using Small = HeadGemm<128, 256>;
    head_bf16_local_max<128, 256>
        <<<sms, Small::MaxThreadsPerBlock, Small::SharedStorageSize, stream>>>(
            x, w, out, keys, m, n, k, first, rows);
  } else {
    using Full = HeadGemm<256, 256>;
    head_bf16_local_max<256, 256>
        <<<sms, Full::MaxThreadsPerBlock, Full::SharedStorageSize, stream>>>(
            x, w, out, keys, m, n, k, first, rows);
  }
  return int(hggcGetLastError());
}
