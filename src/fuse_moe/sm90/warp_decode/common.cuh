// Copyright (C) 2026 Tencent.
// Shared SM90 device and launch helpers for warp_decode FP8 MoE kernels.

#ifndef SRC_FUSE_MOE_SM90_WARP_DECODE_COMMON_CUH_
#define SRC_FUSE_MOE_SM90_WARP_DECODE_COMMON_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hpc {
namespace fuse_moe {
namespace warp_decode {
namespace detail {

using Fp8 = __nv_fp8_e4m3;
using Bf16 = __nv_bfloat16;

constexpr int kWarpSize = 32;
constexpr int kScaleGroup = 128;
constexpr int kVecBytes = 16;  // 16 FP8 values == 16 B == uint4

// Exact 2^-5 prescale keeps FP16 dual-accumulator sums below 65504 (max 8 * 448 * 14 = 50176).
constexpr float kHalf2Prescale = 0.03125f;
constexpr float kHalf2Unscale = 32.0f;

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
}

__device__ __forceinline__ uint4 load_evict_u4(const Fp8* ptr) {
  uint4 value;
  asm("ld.global.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(ptr));
  return value;
}

__device__ __forceinline__ uint2 load_evict_u2(const Fp8* ptr) {
  uint2 value;
  asm("ld.global.L1::evict_first.v2.u32 {%0, %1}, [%2];"
      : "=r"(value.x), "=r"(value.y)
      : "l"(ptr));
  return value;
}

__device__ __forceinline__ uint32_t load_evict_u1(const Fp8* ptr) {
  uint32_t value;
  asm("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
  return value;
}

__device__ __forceinline__ __half2 unpack_fp8_h2(uint16_t packed) {
  return static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3));
}

__device__ __forceinline__ float2 unpack_fp8_f2(uint16_t packed) {
  return __half22float2(unpack_fp8_h2(packed));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int delta = kWarpSize / 2; delta > 0; delta /= 2) {
    v += __shfl_xor_sync(0xffffffff, v, delta);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  return __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(v)));
}

__device__ __forceinline__ bool is_local_expert(int expert, int expert_start,
                                                int num_local_experts) {
  return expert >= expert_start && expert < expert_start + num_local_experts;
}

__device__ __forceinline__ float silu_f32(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

__device__ __forceinline__ float silu_bf16_mul(float gate, float up) {
  const float g = __bfloat162float(__float2bfloat16_rn(gate));
  const float u = __bfloat162float(__float2bfloat16_rn(up));
  return silu_f32(g) * u;
}

__device__ __forceinline__ void store_bf16_output(Bf16* out, const Bf16* shared_output,
                                                  size_t index, float value) {
  if (shared_output != nullptr) value += __bfloat162float(shared_output[index]);
  out[index] = __float2bfloat16_rn(value);
}

__device__ __forceinline__ void store_bf16_output_pair(Bf16* out, const Bf16* shared_output,
                                                       size_t index, float v0, float v1) {
  if (shared_output != nullptr) {
    const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(shared_output + index);
    const float2 sf = __bfloat1622float2(s2);
    v0 += sf.x;
    v1 += sf.y;
  }
  *reinterpret_cast<__nv_bfloat162*>(out + index) = __floats2bfloat162_rn(v0, v1);
}

inline cudaLaunchConfig_t make_pdl_config(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                                          cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

}  // namespace detail
}  // namespace warp_decode
}  // namespace fuse_moe
}  // namespace hpc

#endif  // SRC_FUSE_MOE_SM90_WARP_DECODE_COMMON_CUH_
