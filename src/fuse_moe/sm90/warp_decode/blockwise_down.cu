// Copyright (C) 2026 Tencent.
// Adapted from Religious-J/warp_decode, commit 1b3fff273d00d4cad4c9f366b0a74dbc80ee2e86.
// warp_decode: down kernel for blockwise FP8 MoE decode on SM90 H20-3e.
//   - L1::evict_first weight loads and 1/32-prescaled dual-accumulator __hfma2
//   - Interleaved 512B coalesced narrow subgroups (I=128/256) with inline BF16->FP8 quant
//   - Throttled pre-PDL prefetch_l2 (PREFETCH_OUTS=2 on narrow B>=4, full on I=512)
//   - OUTPUTS=16 on narrow H>=3072 B=8; OUTPUTS_LARGE=8 on H=2048 I=512 !FUSED_QUANT
//   - Paired __nv_bfloat162 epilogue stores on non-split, non-interleaved paths

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "src/fuse_moe/fuse_moe_warp_decode.h"
#include "src/fuse_moe/sm90/warp_decode/common.cuh"

namespace hpc {
namespace fuse_moe {
namespace warp_decode {
namespace {

using detail::Bf16;
using detail::Fp8;
using detail::is_local_expert;
using detail::kHalf2Prescale;
using detail::kHalf2Unscale;
using detail::kScaleGroup;
using detail::kVecBytes;
using detail::kWarpSize;
using detail::load_evict_u1;
using detail::load_evict_u2;
using detail::load_evict_u4;
using detail::make_pdl_config;
using detail::prefetch_l2;
using detail::store_bf16_output;
using detail::store_bf16_output_pair;
using detail::unpack_fp8_h2;

constexpr int kWarpsPerCta = 4;
constexpr int kOutsPerWarp = 4;

// Measured SM90 H20-3e Cold-L2 dispatch policy thresholds:
constexpr int kNarrowXLargeMinHidden = 3072;   // OUTPUTS=16 needs >=3072 to avoid CTA starvation.
constexpr int kNarrowLargePrefetchOuts = 2;    // Throttles pre-PDL L2 bursts at B>=4.
constexpr int kFixed512SmallBatchOutputs = 8;  // Doubles H/CTA for B<=2 split-topk.

template <int kVec>
__device__ __forceinline__ void quantize_inline(const Bf16* x, uint32_t (&packed)[kVec / 4],
                                                float& scale) {
  static_assert(kVec == kVecBytes);
  float values[kVec];
  float maximum = 0.f;
  const uint4 v0 = *reinterpret_cast<const uint4*>(x);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + 8);
  const Bf16* bf0 = reinterpret_cast<const Bf16*>(&v0);
  const Bf16* bf1 = reinterpret_cast<const Bf16*>(&v1);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    values[j] = __bfloat162float(bf0[j]);
    maximum = fmaxf(maximum, fabsf(values[j]));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    values[8 + j] = __bfloat162float(bf1[j]);
    maximum = fmaxf(maximum, fabsf(values[8 + j]));
  }
  constexpr int kGroupLanes = kScaleGroup / kVec;
#pragma unroll
  for (int delta = kGroupLanes / 2; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, kGroupLanes));
  }
  scale = __fdiv_rn(fmaxf(maximum, 1.e-10f), 448.f);
  const float inv = __fdiv_rn(1.f, scale);
#pragma unroll
  for (int p = 0; p < kVec / 4; ++p) {
    const __nv_fp8x2_e4m3 lo(make_float2(values[4 * p] * inv, values[4 * p + 1] * inv));
    const __nv_fp8x2_e4m3 hi(make_float2(values[4 * p + 2] * inv, values[4 * p + 3] * inv));
    packed[p] = uint32_t(lo.__x) | (uint32_t(hi.__x) << 16);
  }
}

// General & narrow intermediate down kernel with L1::evict_first, full K-loop unrolling,
// hoisted topk_scale, and SM90 PDL weight prefetching.
template <int kStaticInter, bool kSplitTopk, int kSubgroup = kWarpSize, bool kFusedQuant = false,
          int kStaticTopk = 0, int kStaticHidden = 0, int kStaticExperts = 0,
          int kOutputs = kOutsPerWarp, bool kInterleaved = false, int kPrefetchOuts = kOutputs>
__global__ void moe_down_3d_batched_general_kernel(
    const Fp8* buffer, const Fp8* W, const float* buffer_scale, const float* w_scale,
    const int* topk_ids, const float* topk_scale, Bf16* out, const Bf16* shared_output,
    int hidden_arg, int inter_arg, int num_experts_arg, int topk_arg, int expert_start) {
  const int hidden = kStaticHidden ? kStaticHidden : hidden_arg;
  const int num_experts = kStaticExperts ? kStaticExperts : num_experts_arg;
  const int topk = kStaticTopk ? kStaticTopk : topk_arg;
  constexpr int kVec = kSubgroup < kWarpSize ? 16
                       : kStaticInter == 128 ? 4
                       : kStaticInter == 256 ? 8
                                             : kVecBytes;
  constexpr int kUnroll =
      kStaticInter ? (kStaticInter + kSubgroup * kVec - 1) / (kSubgroup * kVec) : 1;
  const int inter = kStaticInter ? kStaticInter : inter_arg;
  const int scale_cols = inter / kScaleGroup;
  const int weight_scale_cols = (scale_cols + 3) / 4 * 4;
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x & (kSubgroup - 1);
  const int subgroup_id = (threadIdx.x & (kWarpSize - 1)) / kSubgroup;
  constexpr int kSubgroups = kWarpSize / kSubgroup;
  constexpr int kRowStride = kInterleaved ? kSubgroups : 1;
  const int token_id = blockIdx.x;
  constexpr int kGroupsPerCta = (kSplitTopk ? 1 : kWarpsPerCta) * kSubgroups;
  static_assert(!kInterleaved || (kScaleGroup % (kSubgroups * kOutputs) == 0));
  const int h_group_base =
      (blockIdx.y * (kSplitTopk ? 1 : kWarpsPerCta) + (kSplitTopk ? 0 : warp_id)) *
      (kSubgroups * kOutputs);
  const int h_base =
      kInterleaved
          ? (h_group_base + subgroup_id)
          : (blockIdx.y * kGroupsPerCta + (kSplitTopk ? 0 : warp_id * kSubgroups) + subgroup_id) *
                kOutputs;
  float acc[kOutputs]{};

  // Zero-register L2 prefetch of the first slot's weights BEFORE PDL wait.
  if constexpr (kPrefetchOuts > 0) {
    const int first_s = kSplitTopk ? warp_id : 0;
    const int first_ge = topk_ids[token_id * topk + first_s];
    if (is_local_expert(first_ge, expert_start, num_experts) && lane_id * kVec < inter) {
      const int e0 = first_ge - expert_start;
      const Fp8* w0 = W + (static_cast<size_t>(e0) * hidden + h_base) * inter + lane_id * kVec;
#pragma unroll
      for (int j = 0; j < kPrefetchOuts; ++j) {
        prefetch_l2(w0 + j * kRowStride * inter);
      }
    }
  }

  const __half2 prescale_h2 = __float2half2_rn(kHalf2Prescale);
  const __half2 zero_h2 = __float2half2_rn(0.f);

  cudaGridDependencySynchronize();

#pragma unroll 1
  for (int s = kSplitTopk ? warp_id : 0; s < (kSplitTopk ? warp_id + 1 : topk); ++s) {
    const int flat_tok = token_id * topk + s;
    const int global_expert_id = topk_ids[flat_tok];
    if (!is_local_expert(global_expert_id, expert_start, num_experts)) continue;
    const int expert_id = global_expert_id - expert_start;
    const Fp8* x_ptr = buffer + static_cast<size_t>(flat_tok) * inter;
    const Fp8* w_ptr = W + (static_cast<size_t>(expert_id) * hidden + h_base) * inter;
    const float* xs_ptr =
        kFusedQuant ? nullptr : buffer_scale + static_cast<size_t>(flat_tok) * scale_cols;
    const int ws_row = kInterleaved ? (h_group_base / kScaleGroup) : (h_base / kScaleGroup);
    const float* ws_ptr =
        w_scale +
        (static_cast<size_t>(expert_id) * (hidden / kScaleGroup) + ws_row) * weight_scale_cols;
    const float route_mult = kSplitTopk ? kHalf2Unscale : (topk_scale[flat_tok] * kHalf2Unscale);
    float expert_acc[kSplitTopk ? 1 : kOutputs]{};
#pragma unroll kUnroll
    for (int k = lane_id * kVec; k < inter; k += kSubgroup * kVec) {
      uint32_t xp[kVec / 4];
      float inline_scale = 0.f;
      if constexpr (kFusedQuant) {
        static_assert(kVec == kVecBytes);
        quantize_inline<kVec>(
            reinterpret_cast<const Bf16*>(buffer) + static_cast<size_t>(flat_tok) * inter + k, xp,
            inline_scale);
      } else if constexpr (kVec == 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_ptr + k);
        xp[0] = v.x;
        xp[1] = v.y;
        xp[2] = v.z;
        xp[3] = v.w;
      } else if constexpr (kVec == 8) {
        const uint2 v = *reinterpret_cast<const uint2*>(x_ptr + k);
        xp[0] = v.x;
        xp[1] = v.y;
      } else {
        xp[0] = *reinterpret_cast<const uint32_t*>(x_ptr + k);
      }
      const auto* x_pairs = reinterpret_cast<const uint16_t*>(xp);
      __half2 xh[kVec / 2];
#pragma unroll
      for (int p = 0; p < kVec / 2; ++p) xh[p] = __hmul2(unpack_fp8_h2(x_pairs[p]), prescale_h2);
      const float scale = (kFusedQuant ? inline_scale : xs_ptr[k / kScaleGroup]) *
                          ws_ptr[k / kScaleGroup] * route_mult;
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        uint32_t wp[kVec / 4];
        if constexpr (kVec == 16) {
          const uint4 v = load_evict_u4(w_ptr + j * kRowStride * inter + k);
          wp[0] = v.x;
          wp[1] = v.y;
          wp[2] = v.z;
          wp[3] = v.w;
        } else if constexpr (kVec == 8) {
          const uint2 v = load_evict_u2(w_ptr + j * kRowStride * inter + k);
          wp[0] = v.x;
          wp[1] = v.y;
        } else {
          wp[0] = load_evict_u1(w_ptr + j * kRowStride * inter + k);
        }
        const auto* w_pairs = reinterpret_cast<const uint16_t*>(wp);
        __half2 d0 = zero_h2, d1 = zero_h2;
#pragma unroll
        for (int p = 0; p < kVec / 4; ++p) {
          d0 = __hfma2(xh[2 * p], unpack_fp8_h2(w_pairs[2 * p]), d0);
          d1 = __hfma2(xh[2 * p + 1], unpack_fp8_h2(w_pairs[2 * p + 1]), d1);
        }
        const float2 df = __half22float2(__hadd2(d0, d1));
        if constexpr (kSplitTopk) {
          acc[j] = fmaf(df.x + df.y, scale, acc[j]);
        } else {
          expert_acc[j] = fmaf(df.x + df.y, scale, expert_acc[j]);
        }
      }
    }
    if constexpr (!kSplitTopk) {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        acc[j] += expert_acc[j];
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kOutputs; ++j) {
#pragma unroll
    for (int delta = kSubgroup / 2; delta > 0; delta /= 2) {
      acc[j] += __shfl_xor_sync(0xffffffff, acc[j], delta, kSubgroup);
    }
  }
  if constexpr (kSplitTopk) {
    __shared__ float partial[kStaticTopk ? kStaticTopk : kWarpSize][kSubgroups * kOutputs];
    if (lane_id == 0) {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        const int col =
            kInterleaved ? (j * kSubgroups + subgroup_id) : (subgroup_id * kOutputs + j);
        partial[warp_id][col] = acc[j];
      }
    }
    __syncthreads();
    if (threadIdx.x < kSubgroups * kOutputs) {
      float value = 0.f;
      for (int s = 0; s < topk; ++s) {
        const int global_expert_id = topk_ids[token_id * topk + s];
        if (!is_local_expert(global_expert_id, expert_start, num_experts)) continue;
        value = fmaf(partial[s][threadIdx.x], topk_scale[token_id * topk + s], value);
      }
      const size_t out_idx =
          static_cast<size_t>(token_id) * hidden + blockIdx.y * (kSubgroups * kOutputs) +
          threadIdx.x;
      store_bf16_output(out, shared_output, out_idx, value);
    }
  } else if (lane_id == 0) {
    if constexpr (kInterleaved) {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        const size_t out_idx =
            static_cast<size_t>(token_id) * hidden + h_group_base + j * kSubgroups + subgroup_id;
        store_bf16_output(out, shared_output, out_idx, acc[j]);
      }
    } else if constexpr (kOutputs % 2 == 0) {
#pragma unroll
      for (int j = 0; j < kOutputs; j += 2) {
        const size_t out_idx = static_cast<size_t>(token_id) * hidden + h_base + j;
        store_bf16_output_pair(out, shared_output, out_idx, acc[j], acc[j + 1]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        const size_t out_idx = static_cast<size_t>(token_id) * hidden + h_base + j;
        store_bf16_output(out, shared_output, out_idx, acc[j]);
      }
    }
  }
}

template <int kStaticInter>
void launch_moe_down_general(const void* buffer, const void* W, const float* buffer_scale,
                             const float* w_scale, const int* topk_ids, const float* topk_scale,
                             const void* shared_output, void* out, int batch_size, int hidden,
                             int inter, int num_experts, int topk, int expert_start,
                             cudaStream_t stream) {
  cudaLaunchAttribute attr[1];
  if (batch_size <= 2 && topk <= kWarpSize) {
    const dim3 grid(batch_size, hidden / kOutsPerWarp);
    auto cfg = make_pdl_config(grid, dim3(topk * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(&cfg, moe_down_3d_batched_general_kernel<kStaticInter, true>,
                       static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), buffer_scale,
                       w_scale, topk_ids, topk_scale, static_cast<Bf16*>(out),
                       static_cast<const Bf16*>(shared_output), hidden, inter, num_experts, topk,
                       expert_start);
  } else {
    const dim3 grid(batch_size, hidden / kOutsPerWarp / kWarpsPerCta);
    auto cfg = make_pdl_config(grid, dim3(kWarpsPerCta * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(&cfg, moe_down_3d_batched_general_kernel<kStaticInter, false>,
                       static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), buffer_scale,
                       w_scale, topk_ids, topk_scale, static_cast<Bf16*>(out),
                       static_cast<const Bf16*>(shared_output), hidden, inter, num_experts, topk,
                       expert_start);
  }
}

template <int kStaticInter, int kSubgroup, bool kFusedQuant = false, int kStaticTopk = 0,
          int kOutputs = kOutsPerWarp, bool kSplitTopk = true, bool kInterleaved = false,
          int kPrefetchOuts = kOutputs>
void launch_moe_down_subgroup(const void* buffer, const void* W, const float* buffer_scale,
                              const float* w_scale, const int* topk_ids, const float* topk_scale,
                              const void* shared_output, void* out, int batch_size, int hidden,
                              int inter, int num_experts, int topk, int expert_start,
                              cudaStream_t stream) {
  constexpr int kWarps = kSplitTopk ? 0 : kWarpsPerCta;
  constexpr int kOutsPerCta = (kSplitTopk ? 1 : kWarpsPerCta) * (kWarpSize / kSubgroup) * kOutputs;
  const dim3 grid(batch_size, hidden / kOutsPerCta);
  const dim3 block((kSplitTopk ? topk : kWarps) * kWarpSize);
  cudaLaunchAttribute attr[1];
  auto cfg = make_pdl_config(grid, block, 0, stream, attr);
  cudaLaunchKernelEx(
      &cfg,
      moe_down_3d_batched_general_kernel<kStaticInter, kSplitTopk, kSubgroup, kFusedQuant,
                                         kStaticTopk, 0, 0, kOutputs, kInterleaved, kPrefetchOuts>,
      static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), buffer_scale, w_scale, topk_ids,
      topk_scale, static_cast<Bf16*>(out), static_cast<const Bf16*>(shared_output), hidden, inter,
      num_experts, topk, expert_start);
}

template <int kStaticInter, bool kFusedQuant, int kStaticTopk>
void launch_moe_down_narrow_tile(const void* buffer, const void* W, const float* buffer_scale,
                                 const float* w_scale, const int* topk_ids, const float* topk_scale,
                                 const void* shared_output, void* out, int batch_size, int hidden,
                                 int inter, int num_experts, int topk, int expert_start,
                                 cudaStream_t stream) {
  constexpr int kSubgroup = (kStaticInter == 256) ? 16 : 8;
  constexpr int kOutputsSmall = (kStaticInter == 256) ? 4 : 2;
  constexpr int kOutputsMed = (kStaticInter == 256) ? 8 : 4;
  constexpr int kOutputsLarge = 8;
  if constexpr (kFusedQuant && kStaticTopk != 0) {
    constexpr int kOutputsXLarge = 16;
    constexpr int kOutPerCtaXLarge = (kWarpSize / kSubgroup) * kOutputsXLarge;
    if (batch_size >= 8 && hidden >= kNarrowXLargeMinHidden && (hidden % kOutPerCtaXLarge == 0)) {
      launch_moe_down_subgroup<kStaticInter, kSubgroup, true, kStaticTopk, kOutputsXLarge, true,
                               true, kNarrowLargePrefetchOuts>(
          buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
          hidden, inter, num_experts, topk, expert_start, stream);
      return;
    }
  }
  if (batch_size >= 4 && kStaticTopk != 0) {
    launch_moe_down_subgroup<kStaticInter, kSubgroup, kFusedQuant, kStaticTopk, kOutputsLarge, true,
                             true, kNarrowLargePrefetchOuts>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        hidden, inter, num_experts, topk, expert_start, stream);
    return;
  }
  if (batch_size == 1 && hidden <= kNarrowXLargeMinHidden) {
    launch_moe_down_subgroup<kStaticInter, kSubgroup, kFusedQuant, kStaticTopk, kOutputsSmall, true,
                             true>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                   shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                   expert_start, stream);
    return;
  }
  launch_moe_down_subgroup<kStaticInter, kSubgroup, kFusedQuant, kStaticTopk, kOutputsMed, true,
                           true>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                 shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                 expert_start, stream);
}

template <int kStaticInter, bool kFusedQuant>
void dispatch_moe_down_narrow_topk(const void* buffer, const void* W, const float* buffer_scale,
                                   const float* w_scale, const int* topk_ids,
                                   const float* topk_scale, const void* shared_output, void* out,
                                   int batch_size, int hidden, int inter, int num_experts, int topk,
                                   int expert_start, cudaStream_t stream) {
  if (topk == 8) {
    launch_moe_down_narrow_tile<kStaticInter, kFusedQuant, 8>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        hidden, inter, num_experts, topk, expert_start, stream);
  } else if (topk == 10) {
    launch_moe_down_narrow_tile<kStaticInter, kFusedQuant, 10>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        hidden, inter, num_experts, topk, expert_start, stream);
  } else {
    launch_moe_down_narrow_tile<kStaticInter, kFusedQuant, 0>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        hidden, inter, num_experts, topk, expert_start, stream);
  }
}

template <int kHidden, int kExperts, int kTopk, bool kFusedQuant = false,
          int kOutputsLarge = kOutsPerWarp>
void launch_moe_down_fixed_512(const void* buffer, const void* W, const float* buffer_scale,
                               const float* w_scale, const int* topk_ids, const float* topk_scale,
                               const void* shared_output, void* out, int batch_size,
                               int expert_start, cudaStream_t stream) {
  cudaLaunchAttribute attr[1];
  if (batch_size <= 2) {
    const dim3 grid(batch_size, kHidden / kFixed512SmallBatchOutputs);
    auto cfg = make_pdl_config(grid, dim3(kTopk * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(&cfg,
                       moe_down_3d_batched_general_kernel<512, true, kWarpSize, kFusedQuant, kTopk,
                                                          kHidden, kExperts,
                                                          kFixed512SmallBatchOutputs>,
                       static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), buffer_scale,
                       w_scale, topk_ids, topk_scale, static_cast<Bf16*>(out),
                       static_cast<const Bf16*>(shared_output), kHidden, 512, kExperts, kTopk,
                       expert_start);
  } else {
    const dim3 grid(batch_size, kHidden / kOutputsLarge / kWarpsPerCta);
    auto cfg = make_pdl_config(grid, dim3(kWarpsPerCta * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(
        &cfg,
        moe_down_3d_batched_general_kernel<512, false, kWarpSize, kFusedQuant, kTopk, kHidden,
                                           kExperts, kOutputsLarge>,
        static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), buffer_scale, w_scale,
        topk_ids, topk_scale, static_cast<Bf16*>(out), static_cast<const Bf16*>(shared_output),
        kHidden, 512, kExperts, kTopk, expert_start);
  }
}

// Single shape table for specialized I=512 down kernels (shared by fused and non-fused paths).
// For H=2048 non-fused B=8, kOutputsLarge=8 eliminates the 1.31-wave tail on 78 SMs.
template <bool kFusedQuant>
bool dispatch_fixed_512(const void* buffer, const void* W, const float* buffer_scale,
                        const float* w_scale, const int* topk_ids, const float* topk_scale,
                        const void* shared_output, void* out, int batch_size, int hidden,
                        int num_experts, int topk, int expert_start, cudaStream_t stream) {
  if (batch_size > 8) return false;
  constexpr int kH2048OutputsLarge = kFusedQuant ? 4 : 8;
  if (hidden == 2048 && num_experts == 256 && topk == 8) {
    launch_moe_down_fixed_512<2048, 256, 8, kFusedQuant, kH2048OutputsLarge>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        expert_start, stream);
    return true;
  }
  if (hidden == 3072 && num_experts == 256 && topk == 8) {
    launch_moe_down_fixed_512<3072, 256, 8, kFusedQuant, 4>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        expert_start, stream);
    return true;
  }
  if (hidden == 2048 && num_experts == 512 && topk == 10) {
    launch_moe_down_fixed_512<2048, 512, 10, kFusedQuant, kH2048OutputsLarge>(
        buffer, W, buffer_scale, w_scale, topk_ids, topk_scale, shared_output, out, batch_size,
        expert_start, stream);
    return true;
  }
  return false;
}

void launch_moe_down_general_512_fused(const void* buffer, const void* W, const float* w_scale,
                                       const int* topk_ids, const float* topk_scale,
                                       const void* shared_output, void* out, int batch_size,
                                       int hidden, int inter, int num_experts, int topk,
                                       int expert_start, cudaStream_t stream) {
  cudaLaunchAttribute attr[1];
  if (batch_size <= 2 && topk <= kWarpSize) {
    const dim3 grid(batch_size, hidden / kOutsPerWarp);
    auto cfg = make_pdl_config(grid, dim3(topk * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(&cfg, moe_down_3d_batched_general_kernel<512, true, kWarpSize, true>,
                       static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), nullptr,
                       w_scale, topk_ids, topk_scale, static_cast<Bf16*>(out),
                       static_cast<const Bf16*>(shared_output), hidden, inter, num_experts, topk,
                       expert_start);
  } else {
    const dim3 grid(batch_size, hidden / kOutsPerWarp / kWarpsPerCta);
    auto cfg = make_pdl_config(grid, dim3(kWarpsPerCta * kWarpSize), 0, stream, attr);
    cudaLaunchKernelEx(&cfg, moe_down_3d_batched_general_kernel<512, false, kWarpSize, true>,
                       static_cast<const Fp8*>(buffer), static_cast<const Fp8*>(W), nullptr,
                       w_scale, topk_ids, topk_scale, static_cast<Bf16*>(out),
                       static_cast<const Bf16*>(shared_output), hidden, inter, num_experts, topk,
                       expert_start);
  }
}

}  // namespace

void down_async(const void* buffer, const void* W, const float* buffer_scale, const float* w_scale,
                const int* topk_ids, const float* topk_scale, const void* shared_output, void* out,
                int batch_size, int hidden, int inter, int num_experts, int topk, int expert_start,
                cudaStream_t stream) {
  if (!batch_size) return;

  if (inter == 512 &&
      dispatch_fixed_512<false>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                shared_output, out, batch_size, hidden, num_experts, topk,
                                expert_start, stream)) {
    return;
  }

  if (batch_size <= 8 && topk <= kWarpSize && (inter == 128 || inter == 256)) {
    if (inter == 128) {
      dispatch_moe_down_narrow_topk<128, false>(buffer, W, buffer_scale, w_scale, topk_ids,
                                                topk_scale, shared_output, out, batch_size, hidden,
                                                inter, num_experts, topk, expert_start, stream);
    } else {
      dispatch_moe_down_narrow_topk<256, false>(buffer, W, buffer_scale, w_scale, topk_ids,
                                                topk_scale, shared_output, out, batch_size, hidden,
                                                inter, num_experts, topk, expert_start, stream);
    }
    return;
  }

  switch (inter) {
    case 128:
      launch_moe_down_general<128>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                   shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                   expert_start, stream);
      break;
    case 256:
      launch_moe_down_general<256>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                   shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                   expert_start, stream);
      break;
    case 512:
      launch_moe_down_general<512>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                   shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                   expert_start, stream);
      break;
    default:
      launch_moe_down_general<0>(buffer, W, buffer_scale, w_scale, topk_ids, topk_scale,
                                 shared_output, out, batch_size, hidden, inter, num_experts, topk,
                                 expert_start, stream);
  }
}

void down_bf16_async(const void* buffer, const void* W, const float* w_scale, const int* topk_ids,
                     const float* topk_scale, const void* shared_output, void* out, int batch_size,
                     int hidden, int inter, int num_experts, int topk, int expert_start,
                     cudaStream_t stream) {
  if (!batch_size) return;
  if (inter == 128) {
    dispatch_moe_down_narrow_topk<128, true>(buffer, W, nullptr, w_scale, topk_ids, topk_scale,
                                             shared_output, out, batch_size, hidden, inter,
                                             num_experts, topk, expert_start, stream);
  } else if (inter == 256) {
    dispatch_moe_down_narrow_topk<256, true>(buffer, W, nullptr, w_scale, topk_ids, topk_scale,
                                             shared_output, out, batch_size, hidden, inter,
                                             num_experts, topk, expert_start, stream);
  } else if (!dispatch_fixed_512<true>(buffer, W, nullptr, w_scale, topk_ids, topk_scale,
                                       shared_output, out, batch_size, hidden, num_experts, topk,
                                       expert_start, stream)) {
    launch_moe_down_general_512_fused(buffer, W, w_scale, topk_ids, topk_scale, shared_output, out,
                                      batch_size, hidden, inter, num_experts, topk, expert_start,
                                      stream);
  }
}

}  // namespace warp_decode
}  // namespace fuse_moe
}  // namespace hpc
