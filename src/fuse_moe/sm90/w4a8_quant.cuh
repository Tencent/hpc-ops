// Copyright (C) 2026 Tencent.

#ifndef SRC_FUSE_MOE_SM90_W4A8_QUANT_CUH_
#define SRC_FUSE_MOE_SM90_W4A8_QUANT_CUH_

#include <cuda_runtime.h>
#include <stdint.h>

#include "cutlass/fast_math.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace fuse_moe {
namespace w4a8_kernels {

constexpr int kQuantGroupSize = 128;
constexpr int kQuantThreads = 128;
constexpr int kResetValuesPerLane = 8;

__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float silu_approx_ftz(float x) {
  constexpr float kNegLog2E = -1.4426950408889634f;
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * kNegLog2E));
  return x * rcp_approx_ftz(1.f + e);
}

// A group of 128 values is covered by one warp or one half warp.
template <int kValues>
__device__ __forceinline__ void quantize_w4a8_group(vec_t<float, kValues> values,
                                                    __nv_fp8_e4m3 *output, float *scale_output) {
  static_assert(kValues == 4 || kValues == 8);
  constexpr int kGroupLanes = kQuantGroupSize / kValues;
  const unsigned int mask =
      kGroupLanes == 32 ? 0xffffffffu : ((threadIdx.x & 16) == 0 ? 0x0000ffffu : 0xffff0000u);
  float maximum = 0.f;
#pragma unroll
  for (int i = 0; i < kValues; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
#pragma unroll
  for (int offset = kGroupLanes / 2; offset > 0; offset /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, offset, kGroupLanes));
  }
  // The frozen DynamicGroup FP32 scale uses a floor, not an additive epsilon.
  const float scale = fmaxf(maximum * (1.f / 448.f), 1e-30f);
  const float inverse = rcp_approx_ftz(scale);
#pragma unroll
  for (int i = 0; i < kValues; ++i) values[i] *= inverse;
  store(output, to<__nv_fp8x4_e4m3>(values));
  if (threadIdx.x % kGroupLanes == 0) *scale_output = scale;
}

template <int kValues>
__device__ __forceinline__ void apply_swiglu_bf16(vec_t<float, kValues> &gate,
                                                  vec_t<float, kValues> up, float swiglu_limit) {
  if (swiglu_limit > 0.0f) {
    const float neg_limit = -swiglu_limit;
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      gate[i] = fminf(gate[i], swiglu_limit);
      up[i] = fminf(fmaxf(up[i], neg_limit), swiglu_limit);
    }
  }
  // Keep the BF16 product boundary before dynamic quantization.
  static_assert(kValues % 2 == 0);
#pragma unroll
  for (int i = 0; i < kValues; i += 2) {
    const float2 prod = make_float2(silu_approx_ftz(gate[i]) * up[i],
                                    silu_approx_ftz(gate[i + 1]) * up[i + 1]);
    const float2 rounded = __bfloat1622float2(__float22bfloat162_rn(prod));
    gate[i] = rounded.x;
    gate[i + 1] = rounded.y;
  }
}

// Paired C stores BF16 gate then up, each TileN/2 columns wide.
// The caller completes R2S and a CTA barrier first, and retains a CTA barrier
// after this helper before persistent-task reuse. There are exactly 8 warps.
template <int kTaskM, int kTileN, int kValues, int kThreads = 256, class SharedC>
__device__ __forceinline__ void quantize_paired_gateup(const SharedC &c, __nv_fp8_e4m3 *middle,
                                                       float *middle_scale, int row_base,
                                                       int valid_rows, int tile_n,
                                                       int intermediate_size, float swiglu_limit) {
  static_assert((kTaskM == 8 || kTaskM == 16 || kTaskM == 24 || kTaskM == 32 || kTaskM == 40 ||
                 kTaskM == 48 || kTaskM == 56 || kTaskM == 64) &&
                (kTileN == 256 || kTileN == 512));
  constexpr int kHalfN = kTileN / 2;
  constexpr int kGroupsPerTile = kTileN / 256;
  constexpr int kLanes = 128 / kValues;
  const int lane = threadIdx.x % kLanes;
#pragma unroll
  for (int group = threadIdx.x / kLanes; group < kTaskM * kGroupsPerTile;
       group += kThreads / kLanes) {
    const int local_row = group / kGroupsPerTile;
    const int group128 = group % kGroupsPerTile;
    const int column = group128 * 128 + lane * kValues;
    // A smaller adaptive math tile writes only the valid row prefix.
    // The row predicate is uniform across all lanes in a quantization group.
    if (local_row < valid_rows) {
      auto values = to<float>(load<__nv_bfloat162, kValues / 2>(&c(column, local_row)));
      const auto up = to<float>(load<__nv_bfloat162, kValues / 2>(&c(column + kHalfN, local_row)));
      apply_swiglu_bf16(values, up, swiglu_limit);
      const int64_t row = static_cast<int64_t>(row_base) + local_row;
      quantize_w4a8_group(
          values, middle + row * intermediate_size + tile_n * kHalfN + column,
          middle_scale + row * (intermediate_size / 128) + tile_n * kGroupsPerTile + group128);
    }
  }
}

// Early dispatch helped small routed decode cases, but regressed wider projections.
constexpr int kEarlySwiGluMaxRows = 8;
constexpr int kEarlySwiGluMaxWidth = 1024;

// The scale layout is row-major [rows,width/128], matching the native W4A8 GEMM.
template <bool kActivate, bool kReset = false, bool kEarlyActivationPdl = false>
__global__ void w4a8_quant_kernel(const __nv_bfloat16 *input, __nv_fp8_e4m3 *output, float *scales,
                                  int width, int groups, cutlass::FastDivmod groups_per_row,
                                  int *reset_seqlens, int num_experts, float swiglu_limit) {
  static_assert(!kEarlyActivationPdl || kActivate);
  static_assert(!kReset || !kActivate);
  constexpr int kValues = kReset ? kResetValuesPerLane : 4;
  constexpr int kGroupLanes = kQuantGroupSize / kValues;
  constexpr int kGroupsPerBlock = kQuantThreads / kGroupLanes;
  // Small-batch routing has no global counter reset dependency on input quantization.
  if constexpr (!kActivate && !kReset) cudaTriggerProgrammaticLaunchCompletion();
  if constexpr (kReset) {
    // Complete native MoE counter reset even for warps past the quantization tail.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_experts;
         i += gridDim.x * blockDim.x) {
      reset_seqlens[i] = 0;
    }
  }
  const int lane = threadIdx.x % kGroupLanes;
  const int group = blockIdx.x * kGroupsPerBlock + threadIdx.x / kGroupLanes;
  if constexpr (kActivate) {
    cudaGridDependencySynchronize();
    // W2 still waits for these quantized activations before reading them.
    if constexpr (kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
  }
  if (group < groups) {
    if constexpr (kReset) {
      // The input is 16-byte aligned and the FP8 workspace is 256-byte aligned.
      // Each group starts on a row-aligned 128-value boundary.
      const int64_t offset = static_cast<int64_t>(group) * kQuantGroupSize + lane * kValues;
      quantize_w4a8_group(to<float>(load<__nv_bfloat162, kValues / 2>(input + offset)),
                          output + offset, scales + group);
    } else {
      int row, column_group;
      groups_per_row(row, column_group, group);
      const int column = column_group * kQuantGroupSize + lane * kValues;
      const int64_t row_offset = static_cast<int64_t>(row) * width;
      const auto *source = input + row_offset * (kActivate ? 2 : 1) + column;
      auto values = to<float>(load<__nv_bfloat162, kValues / 2>(source));
      if constexpr (kActivate) {
        const auto up = to<float>(load<__nv_bfloat162, kValues / 2>(source + width));
        apply_swiglu_bf16(values, up, swiglu_limit);
      }

      quantize_w4a8_group(values, output + row_offset + column, scales + group);
    }
  }
  if constexpr (kActivate && !kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
}

template <int kSplitK, bool kEarlyActivationPdl = false>
__global__ void w4a8_quant_splitk_kernel(const float *__restrict__ partials,
                                         __nv_fp8_e4m3 *__restrict__ output,
                                         float *__restrict__ scales, int width, int rows,
                                         int groups, cutlass::FastDivmod groups_per_row,
                                         float swiglu_limit) {
  constexpr int kValues = 4;
  constexpr int kGroupLanes = kQuantGroupSize / kValues;
  constexpr int kGroupsPerBlock = kQuantThreads / kGroupLanes;
  cudaGridDependencySynchronize();
  if constexpr (kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
  const int lane = threadIdx.x % kGroupLanes;
  const int group = blockIdx.x * kGroupsPerBlock + threadIdx.x / kGroupLanes;
  if (group < groups) {
    int row, column_group;
    groups_per_row(row, column_group, group);
    const int column = column_group * kQuantGroupSize + lane * kValues;
    const int64_t row_offset = static_cast<int64_t>(row) * width;
    const int64_t split_stride = static_cast<int64_t>(rows) * width * 2;
    const int64_t gate_base = row_offset * 2 + column;
    float4 g_sum = {0.f, 0.f, 0.f, 0.f};
    float4 u_sum = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
      const float4 g = *reinterpret_cast<const float4 *>(partials + s * split_stride + gate_base);
      const float4 u =
          *reinterpret_cast<const float4 *>(partials + s * split_stride + gate_base + width);
      g_sum.x += g.x;
      g_sum.y += g.y;
      g_sum.z += g.z;
      g_sum.w += g.w;
      u_sum.x += u.x;
      u_sum.y += u.y;
      u_sum.z += u.z;
      u_sum.w += u.w;
    }
    vec_t<float, kValues> values;
    vec_t<float, kValues> up;
    const float2 g01 = __bfloat1622float2(__float22bfloat162_rn(make_float2(g_sum.x, g_sum.y)));
    const float2 g23 = __bfloat1622float2(__float22bfloat162_rn(make_float2(g_sum.z, g_sum.w)));
    const float2 u01 = __bfloat1622float2(__float22bfloat162_rn(make_float2(u_sum.x, u_sum.y)));
    const float2 u23 = __bfloat1622float2(__float22bfloat162_rn(make_float2(u_sum.z, u_sum.w)));
    values[0] = g01.x;
    values[1] = g01.y;
    values[2] = g23.x;
    values[3] = g23.y;
    up[0] = u01.x;
    up[1] = u01.y;
    up[2] = u23.x;
    up[3] = u23.y;
    apply_swiglu_bf16(values, up, swiglu_limit);
    quantize_w4a8_group(values, output + row_offset + column, scales + group);
  }
  if constexpr (!kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
}

}  // namespace w4a8_kernels

// The entry point validates the input alignment and that rows * width fits in
// int32. Width is a positive multiple of 128. For activation, input has shape
// [rows,2*width] (or [split_k,rows,2*width] FP32 when split_k > 1).
template <bool kActivate>
inline bool w4a8_quantize_async(const void *input, void *output, float *scales, int rows, int width,
                                cudaStream_t stream, int *reset_seqlens, int num_experts,
                                float swiglu_limit = 0.0f, int split_k = 1) {
  if (rows == 0) return true;
  const int groups = rows * (width / w4a8_kernels::kQuantGroupSize);
  const dim3 grid(static_cast<unsigned int>((groups + 3) / 4));
  const cutlass::FastDivmod groups_per_row(width / w4a8_kernels::kQuantGroupSize);
  const auto *source = static_cast<const __nv_bfloat16 *>(input);
  auto *destination = static_cast<__nv_fp8_e4m3 *>(output);
  if constexpr (kActivate) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(w4a8_kernels::kQuantThreads);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const bool early_dispatch =
        rows <= w4a8_kernels::kEarlySwiGluMaxRows && width <= w4a8_kernels::kEarlySwiGluMaxWidth;
    if (split_k > 1) {
      const auto *partials = static_cast<const float *>(input);
      if (split_k == 4) {
        auto kernel = early_dispatch ? w4a8_kernels::w4a8_quant_splitk_kernel<4, true>
                                     : w4a8_kernels::w4a8_quant_splitk_kernel<4, false>;
        return cudaLaunchKernelEx(&config, kernel, partials, destination, scales, width, rows,
                                  groups, groups_per_row, swiglu_limit) == cudaSuccess;
      }
      if (split_k == 2) {
        auto kernel = early_dispatch ? w4a8_kernels::w4a8_quant_splitk_kernel<2, true>
                                     : w4a8_kernels::w4a8_quant_splitk_kernel<2, false>;
        return cudaLaunchKernelEx(&config, kernel, partials, destination, scales, width, rows,
                                  groups, groups_per_row, swiglu_limit) == cudaSuccess;
      }
      return false;
    }
    auto kernel = early_dispatch ? w4a8_kernels::w4a8_quant_kernel<true, false, true>
                                 : w4a8_kernels::w4a8_quant_kernel<true>;
    return cudaLaunchKernelEx(&config, kernel, source, destination, scales, width, groups,
                              groups_per_row, nullptr, 0, swiglu_limit) == cudaSuccess;
  } else if (reset_seqlens != nullptr) {
    constexpr int kGroupsPerBlock = w4a8_kernels::kQuantThreads *
                                    w4a8_kernels::kResetValuesPerLane /
                                    w4a8_kernels::kQuantGroupSize;
    const dim3 reset_grid(
        static_cast<unsigned int>((groups + kGroupsPerBlock - 1) / kGroupsPerBlock));
    w4a8_kernels::w4a8_quant_kernel<false, true>
        <<<reset_grid, w4a8_kernels::kQuantThreads, 0, stream>>>(source, destination, scales, width,
                                                                 groups, groups_per_row,
                                                                 reset_seqlens, num_experts, 0.0f);
  } else {
    w4a8_kernels::w4a8_quant_kernel<false><<<grid, w4a8_kernels::kQuantThreads, 0, stream>>>(
        source, destination, scales, width, groups, groups_per_row, nullptr, 0, 0.0f);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc

#endif  // SRC_FUSE_MOE_SM90_W4A8_QUANT_CUH_
