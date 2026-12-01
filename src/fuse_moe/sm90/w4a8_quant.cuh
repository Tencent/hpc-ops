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

// All lanes in a warp supply four contiguous values from one group of 128.
__device__ __forceinline__ void quantize_w4a8_group(vec_t<float, 4> values, __nv_fp8_e4m3 *output,
                                                    float *scale_output) {
  float maximum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  }
  // The frozen DynamicGroup FP32 scale uses a floor, not an additive epsilon.
  const float scale = fmaxf(maximum / 448.f, 1e-30f);
  const float inverse = 1.f / scale;
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] *= inverse;
  store(output, to<__nv_fp8x4_e4m3>(values));
  if (threadIdx.x % 32 == 0) *scale_output = scale;
}

__device__ __forceinline__ void apply_swiglu_bf16(vec_t<float, 4> &gate, vec_t<float, 4> up,
                                                  float swiglu_limit) {
  if (swiglu_limit > 0.0f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      gate[i] = gate[i] > swiglu_limit ? swiglu_limit : gate[i];
      up[i] = up[i] > swiglu_limit ? swiglu_limit : up[i];
      up[i] = up[i] < -swiglu_limit ? -swiglu_limit : up[i];
    }
  }
  // Keep the BF16 product boundary before dynamic quantization.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gate[i] = __bfloat162float(__float2bfloat16_rn(silu(gate[i]) * up[i]));
  }
}

// Paired C stores BF16 gate then up, each TileN/2 columns wide.
// The caller completes R2S and a CTA barrier first, and retains a CTA barrier
// after this helper before persistent-task reuse. There are exactly 8 warps.
template <int kTaskM, int kTileN, class SharedC>
__device__ __forceinline__ void quantize_paired_gateup(const SharedC &c, __nv_fp8_e4m3 *middle,
                                                       float *middle_scale, int row_base,
                                                       int valid_rows, int tile_n,
                                                       int intermediate_size, float swiglu_limit) {
  static_assert((kTaskM == 8 || kTaskM == 16 || kTaskM == 40) && (kTileN == 256 || kTileN == 512));
  constexpr int kHalfN = kTileN / 2;
  constexpr int kGroupsPerTile = kTileN / 256;
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int group = threadIdx.x / 32; group < kTaskM * kGroupsPerTile; group += 8) {
    const int local_row = group / kGroupsPerTile;
    const int group128 = group % kGroupsPerTile;
    const int column = group128 * 128 + lane * 4;
    // A smaller adaptive math tile writes only the valid row prefix.
    // This predicate is warp-uniform, preserving the full-mask reduction.
    if (local_row < valid_rows) {
      auto values = to<float>(load<__nv_bfloat162, 2>(&c(column, local_row)));
      const auto up = to<float>(load<__nv_bfloat162, 2>(&c(column + kHalfN, local_row)));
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

// One warp quantizes one contiguous group of 128 values. The scale layout is
// row-major [rows,width/128], matching the native W4A8 GEMM's input contract.
template <bool kActivate, bool kReset = false, bool kEarlyActivationPdl = false>
__global__ void w4a8_quant_kernel(const __nv_bfloat16 *input, __nv_fp8_e4m3 *output, float *scales,
                                  int width, int groups, cutlass::FastDivmod groups_per_row,
                                  int *reset_seqlens, int num_experts, float swiglu_limit) {
  static_assert(!kEarlyActivationPdl || kActivate);
  // Small-batch routing has no global counter reset dependency on input quantization.
  if constexpr (!kActivate && !kReset) cudaTriggerProgrammaticLaunchCompletion();
  if constexpr (kReset) {
    // Complete native MoE counter reset even for warps past the quantization tail.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_experts;
         i += gridDim.x * blockDim.x) {
      reset_seqlens[i] = 0;
    }
  }
  const int lane = threadIdx.x % 32;
  const int group = blockIdx.x * 4 + threadIdx.x / 32;
  if constexpr (kActivate) {
    cudaGridDependencySynchronize();
    // W2 still waits for these quantized activations before reading them.
    if constexpr (kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
  }
  if (group < groups) {
    int row, column_group;
    groups_per_row(row, column_group, group);
    const int column = column_group * 128 + lane * 4;
    const int64_t row_offset = static_cast<int64_t>(row) * width;
    const auto *source = input + row_offset * (kActivate ? 2 : 1) + column;
    auto values = to<float>(load<__nv_bfloat162, 2>(source));
    if constexpr (kActivate) {
      const auto up = to<float>(load<__nv_bfloat162, 2>(source + width));
      apply_swiglu_bf16(values, up, swiglu_limit);
    }

    quantize_w4a8_group(values, output + row_offset + column, scales + group);
  }
  if constexpr (kActivate && !kEarlyActivationPdl) cudaTriggerProgrammaticLaunchCompletion();
}

}  // namespace w4a8_kernels

// The entry point validates that width is a positive multiple of 128 and that
// rows * width fits in int32. For activation, input has shape [rows,2*width].
template <bool kActivate>
inline bool w4a8_quantize_async(const void *input, void *output, float *scales, int rows, int width,
                                cudaStream_t stream, int *reset_seqlens = nullptr,
                                int num_experts = 0, float swiglu_limit = 0.0f) {
  if (rows == 0) return true;
  const int groups = rows * (width / 128);
  const dim3 grid(static_cast<unsigned int>((groups + 3) / 4));
  const cutlass::FastDivmod groups_per_row(width / 128);
  const auto *source = static_cast<const __nv_bfloat16 *>(input);
  auto *destination = static_cast<__nv_fp8_e4m3 *>(output);
  if constexpr (kActivate) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(128);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const bool early_dispatch = rows <= w4a8_kernels::kEarlySwiGluMaxRows &&
                                width <= w4a8_kernels::kEarlySwiGluMaxWidth;
    auto kernel = early_dispatch ? w4a8_kernels::w4a8_quant_kernel<true, false, true>
                                 : w4a8_kernels::w4a8_quant_kernel<true>;
    return cudaLaunchKernelEx(&config, kernel, source, destination, scales, width, groups,
                              groups_per_row, nullptr, 0, swiglu_limit) == cudaSuccess;
  } else if (reset_seqlens != nullptr) {
    w4a8_kernels::w4a8_quant_kernel<false, true>
        <<<grid, 128, 0, stream>>>(source, destination, scales, width, groups, groups_per_row,
                                   reset_seqlens, num_experts, 0.0f);
  } else {
    w4a8_kernels::w4a8_quant_kernel<false><<<grid, 128, 0, stream>>>(
        source, destination, scales, width, groups, groups_per_row, nullptr, 0, 0.0f);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc

#endif  // SRC_FUSE_MOE_SM90_W4A8_QUANT_CUH_
