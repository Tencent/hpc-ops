// Copyright 2026 hpc-ops authors

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cute/arch/mma_sm89.hpp"
#include "src/gemm/gemm.h"

namespace hpc {
namespace gemm {
namespace {

// One CTA computes [Rows, 16]. Put W on the 16-row side of the MMA so that
// all activation rows fit in its 8-column operand. All K stripes for a CTA
// reduce locally, without a global partial buffer or a second launch.
template <int Rows, int Width, int Warps>
__global__ void projection_kernel(const uint2 *x, const uint2 *weight, const float *x_scale,
                                  const float *weight_scale, __nv_bfloat16 *output, int n) {
  using Mma = cute::SM89_16x8x32_F32E4M3E4M3F32_TN;
  constexpr int kBlocks = Width / 32;
  constexpr int kPitch = Width / sizeof(uint2);
  const int warp = threadIdx.y;
  const int lane = threadIdx.x;
  const int row = lane / 4;
  const int part = lane % 4;
  const int col = blockIdx.x * 16 + row;
  const int token = 2 * part;

  float4 sum = {};
#pragma unroll 4
  for (int block = warp; block < kBlocks; block += Warps) {
    // Each quad reads the same 32-byte K permutation from both operands.
    // The dot product and its scale are invariant under that permutation.
    const int offset = 4 * block + part;
    const uint2 first = weight[col * kPitch + offset];
    const uint2 second = weight[(col + 8) * kPitch + offset];
    uint2 act = {};
    if (row < Rows) {
      act = x[row * kPitch + offset];
    }
    float4 dot;
    Mma::fma(dot.x, dot.y, dot.z, dot.w, first.x, second.x, first.y, second.y, act.x, act.y, 0.f,
             0.f, 0.f, 0.f);

    const float ws = weight_scale[(col / 32) * kBlocks + block];
    if (token < Rows) {
      const float s = ws * x_scale[token * kBlocks + block];
      sum.x = fmaf(dot.x, s, sum.x);
      sum.z = fmaf(dot.z, s, sum.z);
    }
    if (token + 1 < Rows) {
      const float s = ws * x_scale[(token + 1) * kBlocks + block];
      sum.y = fmaf(dot.y, s, sum.y);
      sum.w = fmaf(dot.w, s, sum.w);
    }
  }

  __shared__ float4 stripes[Warps - 1][32];
  if (warp != 0) {
    stripes[warp - 1][lane] = sum;
  }
  __syncthreads();
  if (warp != 0 || token >= Rows) {
    return;
  }
#pragma unroll
  for (int i = 0; i < Warps - 1; ++i) {
    const float4 v = stripes[i][lane];
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  auto *dst = output + token * n + col;
  dst[0] = __float2bfloat16_rn(sum.x);
  dst[8] = __float2bfloat16_rn(sum.z);
  if (token + 1 < Rows) {
    dst[n] = __float2bfloat16_rn(sum.y);
    dst[n + 8] = __float2bfloat16_rn(sum.w);
  }
}

template <int Rows>
void launch_projection(const uint2 *x, const uint2 *weight, const float *x_scale,
                       const float *weight_scale, __nv_bfloat16 *output, int n, int k,
                       cudaStream_t stream) {
  if (k == 1280) {
    projection_kernel<Rows, 1280, 4>
        <<<n / 16, dim3(32, 4), 0, stream>>>(x, weight, x_scale, weight_scale, output, n);
  } else {
    constexpr int kWarps = Rows == 1 ? 16 : 8;
    projection_kernel<Rows, 8192, kWarps>
        <<<n / 16, dim3(32, kWarps), 0, stream>>>(x, weight, x_scale, weight_scale, output, n);
  }
}

}  // namespace

void gemm_fp8_block32_async(const void *x, const void *weight, const float *x_scale,
                            const float *weight_scale, void *output, int m, int n, int k,
                            cudaStream_t stream) {
  const auto *a = static_cast<const uint2 *>(x);
  const auto *b = static_cast<const uint2 *>(weight);
  auto *y = static_cast<__nv_bfloat16 *>(output);
  // The entry point checks 1 <= m <= 8 before launch.
  using Launcher = decltype(&launch_projection<1>);
  static constexpr Launcher launchers[] = {
      launch_projection<1>, launch_projection<2>, launch_projection<3>, launch_projection<4>,
      launch_projection<5>, launch_projection<6>, launch_projection<7>, launch_projection<8>};
  launchers[m - 1](a, b, x_scale, weight_scale, y, n, k, stream);
}

}  // namespace gemm
}  // namespace hpc
