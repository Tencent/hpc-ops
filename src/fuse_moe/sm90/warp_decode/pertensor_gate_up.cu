// Copyright (C) 2026 Tencent.
// Output-oriented FP8 per-tensor gate_up decode, adapted from Religious-J/warp_decode
// commit 1b3fff2.
// Optimized for SM90 H20-3e (Hunyuan-v3 TP8: H=4096, I=192, top-k=8):
//   - 512B contiguous row loads, L1::evict_first, PDL after K-loop;
//   - B=1 SPLIT_K=4, B=2 prefetched, B=5 kOutputs=4 (avoids wave tail), else kOutputs=2.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "src/fuse_moe/fuse_moe_warp_decode.h"
#include "src/fuse_moe/sm90/warp_decode/common.cuh"
#include "src/utils/utils.cuh"

namespace hpc {
namespace fuse_moe {
namespace warp_decode {
namespace {

using detail::Bf16;
using detail::Fp8;
using detail::is_local_expert;
using detail::kVecBytes;
using detail::kWarpSize;
using detail::load_evict_u4;
using detail::make_pdl_config;
using detail::unpack_fp8_f2;
using detail::warp_reduce_sum;

constexpr int kHidden = 4096;
constexpr int kInter = 192;
constexpr int kTopk = 8;

template <bool kUseBf16Multiply>
__device__ __forceinline__ Fp8 activate_and_quantize(float gate, float up, float act_scale) {
  gate = __bfloat162float(__float2bfloat16_rn(gate));
  up = __bfloat162float(__float2bfloat16_rn(up));
  float value;
  if constexpr (kUseBf16Multiply) {
    const Bf16 activated = __float2bfloat16_rn(hpc::silu(gate));
    value = __bfloat162float(__hmul(activated, __float2bfloat16_rn(up)));
  } else {
    value = hpc::silu(gate) * up;
  }
  return Fp8(value * act_scale);
}

// 512B/row contiguous FP8 gate_up with optional full-tile prefetch, intra-CTA Split-K, and PDL.
template <int kWarps, int kOutputs, bool kUseBf16Multiply, bool kPrefetch = true, int kSplitK = 1>
__global__ void gate_up_pertensor_kernel(const Fp8* input, const Fp8* weight,
                                         const float* gate_up_scale, const float* act_scale,
                                         const int* ids, Fp8* buffer, int num_local_experts,
                                         int expert_start) {
  static_assert(kSplitK == 1 || (kOutputs == 1 && kWarps % kSplitK == 0));
  static_assert(kSplitK == 1 || kHidden % (kSplitK * kWarpSize * kVecBytes) == 0);
  constexpr int kRowsPerCta = kWarps / kSplitK;
  const int route = blockIdx.x;
  const int token = route / kTopk;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x >> 5;
  const int row_in_cta = (kSplitK > 1) ? (warp / kSplitK) : warp;
  const int k_part = (kSplitK > 1) ? (warp % kSplitK) : 0;
  const int neuron = (kSplitK > 1) ? (blockIdx.y * kRowsPerCta + row_in_cta)
                                   : ((blockIdx.y * kWarps + warp) * kOutputs);
  const int global_expert = ids[route];
  if (!is_local_expert(global_expert, expert_start, num_local_experts)) {
    if (lane == 0 && (kSplitK == 1 || k_part == 0)) {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) buffer[route * kInter + neuron + j] = Fp8(0.f);
    }
    return;
  }
  const int expert = global_expert - expert_start;
  const Fp8* x = input + static_cast<size_t>(token) * kHidden;
  const Fp8* gate = weight + (static_cast<size_t>(expert) * (2 * kInter) + neuron) * kHidden;
  const Fp8* up = gate + kInter * kHidden;
  float gate_acc[kOutputs]{};
  float up_acc[kOutputs]{};

  constexpr int kChunk = (kSplitK > 1) ? (kHidden / kSplitK) : kHidden;
  const int k_begin = (kSplitK > 1) ? (k_part * kChunk + lane * kVecBytes) : (lane * kVecBytes);
  const int k_end = (kSplitK > 1) ? ((k_part + 1) * kChunk) : kHidden;

  uint4 pref_g[kPrefetch ? kOutputs : 1], pref_u[kPrefetch ? kOutputs : 1];
  if constexpr (kPrefetch) {
#pragma unroll
    for (int j = 0; j < kOutputs; ++j) {
      pref_g[j] = load_evict_u4(gate + j * kHidden + k_begin);
      pref_u[j] = load_evict_u4(up + j * kHidden + k_begin);
    }
  }

  auto k_step = [&](int k) {
    uint4 cur_g[kPrefetch ? kOutputs : 1], cur_u[kPrefetch ? kOutputs : 1];
    if constexpr (kPrefetch) {
#pragma unroll
      for (int j = 0; j < kOutputs; ++j) {
        cur_g[j] = pref_g[j];
        cur_u[j] = pref_u[j];
      }
    }
    const uint4 packed_x = *reinterpret_cast<const uint4*>(x + k);
    if constexpr (kPrefetch) {
      if (k + kWarpSize * kVecBytes < k_end) {
#pragma unroll
        for (int j = 0; j < kOutputs; ++j) {
          pref_g[j] = load_evict_u4(gate + j * kHidden + k + kWarpSize * kVecBytes);
          pref_u[j] = load_evict_u4(up + j * kHidden + k + kWarpSize * kVecBytes);
        }
      }
    }
    const auto* x_pairs = reinterpret_cast<const uint16_t*>(&packed_x);
    float2 decoded[kVecBytes / 2];
#pragma unroll
    for (int i = 0; i < kVecBytes / 2; ++i) decoded[i] = unpack_fp8_f2(x_pairs[i]);
#pragma unroll
    for (int j = 0; j < kOutputs; ++j) {
      const uint4 gv = kPrefetch ? cur_g[j] : load_evict_u4(gate + j * kHidden + k);
      const uint4 uv = kPrefetch ? cur_u[j] : load_evict_u4(up + j * kHidden + k);
      const auto* gp = reinterpret_cast<const uint16_t*>(&gv);
      const auto* up_p = reinterpret_cast<const uint16_t*>(&uv);
      float g_p = 0.f, u_p = 0.f;
#pragma unroll
      for (int i = 0; i < kVecBytes / 2; ++i) {
        const float2 g = unpack_fp8_f2(gp[i]);
        const float2 u = unpack_fp8_f2(up_p[i]);
        g_p = fmaf(decoded[i].x, g.x, g_p);
        g_p = fmaf(decoded[i].y, g.y, g_p);
        u_p = fmaf(decoded[i].x, u.x, u_p);
        u_p = fmaf(decoded[i].y, u.y, u_p);
      }
      gate_acc[j] += g_p;
      up_acc[j] += u_p;
    }
  };
  if constexpr (kPrefetch) {
#pragma unroll
    for (int k = k_begin; k < k_end; k += kWarpSize * kVecBytes) k_step(k);
  } else if constexpr (kOutputs > 2) {
#pragma unroll 1
    for (int k = k_begin; k < k_end; k += kWarpSize * kVecBytes) k_step(k);
  } else {
#pragma unroll 2
    for (int k = k_begin; k < k_end; k += kWarpSize * kVecBytes) k_step(k);
  }

  cudaTriggerProgrammaticLaunchCompletion();
#pragma unroll
  for (int j = 0; j < kOutputs; ++j) {
    gate_acc[j] = warp_reduce_sum(gate_acc[j]);
    up_acc[j] = warp_reduce_sum(up_acc[j]);
  }
  if constexpr (kSplitK > 1) {
    __shared__ float smem_gate[kRowsPerCta][kSplitK];
    __shared__ float smem_up[kRowsPerCta][kSplitK];
    if (lane == 0) {
      smem_gate[row_in_cta][k_part] = gate_acc[0];
      smem_up[row_in_cta][k_part] = up_acc[0];
    }
    __syncthreads();
    if (lane == 0 && k_part == 0) {
      float g_sum = 0.f, u_sum = 0.f;
#pragma unroll
      for (int p = 0; p < kSplitK; ++p) {
        g_sum += smem_gate[row_in_cta][p];
        u_sum += smem_up[row_in_cta][p];
      }
      const float multiplier = gate_up_scale[expert];
      const float quant_multiplier = act_scale[0];
      buffer[route * kInter + neuron] = activate_and_quantize<kUseBf16Multiply>(
          g_sum * multiplier, u_sum * multiplier, quant_multiplier);
    }
  } else if (lane == 0) {
    const float multiplier = gate_up_scale[expert];
    const float quant_multiplier = act_scale[0];
#pragma unroll
    for (int j = 0; j < kOutputs; ++j) {
      buffer[route * kInter + neuron + j] = activate_and_quantize<kUseBf16Multiply>(
          gate_acc[j] * multiplier, up_acc[j] * multiplier, quant_multiplier);
    }
  }
}

// Measured SM90 H20-3e Cold-L2 batch tiers for Hunyuan-v3 TP8 (H=4096, I=192, top-k=8):
//   B=1:   kSplitK=4, kOutputs=1 (1536 CTAs)
//   B=2:   kPrefetch=true, kOutputs=2
//   B=5:   kPrefetch=false, kOutputs=4 (480 CTAs, avoids 960-CTA wave cliff on 78 SMs)
//   other: kPrefetch=false, kOutputs=2 (48 regs)
template <bool kUseBf16Multiply>
void launch_gate_up_pertensor(const Fp8* input, const Fp8* weight, const float* gate_up_scale,
                              const float* act_scale, const int* ids, Fp8* buffer, int batch_size,
                              int num_local_experts, int expert_start, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const dim3 block(kWarps * kWarpSize);
  cudaLaunchAttribute attr[1];
  if (batch_size == 1) {
    constexpr int kOutputs = 1;
    constexpr int kSplitK = 4;
    const dim3 grid(batch_size * kTopk, kInter / (kWarps / kSplitK), 1);
    auto cfg = make_pdl_config(grid, block, 0, stream, attr);
    cudaLaunchKernelEx(
        &cfg, gate_up_pertensor_kernel<kWarps, kOutputs, kUseBf16Multiply, true, kSplitK>, input,
        weight, gate_up_scale, act_scale, ids, buffer, num_local_experts, expert_start);
  } else if (batch_size <= 2) {
    constexpr int kOutputs = 2;
    const dim3 grid(batch_size * kTopk, kInter / (kWarps * kOutputs), 1);
    auto cfg = make_pdl_config(grid, block, 0, stream, attr);
    cudaLaunchKernelEx(&cfg, gate_up_pertensor_kernel<kWarps, kOutputs, kUseBf16Multiply, true>,
                       input, weight, gate_up_scale, act_scale, ids, buffer, num_local_experts,
                       expert_start);
  } else if (batch_size == 5) {
    constexpr int kOutputs = 4;
    const dim3 grid(batch_size * kTopk, kInter / (kWarps * kOutputs), 1);
    auto cfg = make_pdl_config(grid, block, 0, stream, attr);
    cudaLaunchKernelEx(&cfg, gate_up_pertensor_kernel<kWarps, kOutputs, kUseBf16Multiply, false>,
                       input, weight, gate_up_scale, act_scale, ids, buffer, num_local_experts,
                       expert_start);
  } else {
    constexpr int kOutputs = 2;
    const dim3 grid(batch_size * kTopk, kInter / (kWarps * kOutputs), 1);
    auto cfg = make_pdl_config(grid, block, 0, stream, attr);
    cudaLaunchKernelEx(&cfg, gate_up_pertensor_kernel<kWarps, kOutputs, kUseBf16Multiply, false>,
                       input, weight, gate_up_scale, act_scale, ids, buffer, num_local_experts,
                       expert_start);
  }
}

}  // namespace

void gate_up_pertensor_async(const void* input, const void* weight, const float* gate_up_scale,
                             const float* act_and_mul_scale, const int* ids, void* buffer,
                             int batch_size, int num_local_experts, int expert_start,
                             bool use_bf16_mul, cudaStream_t stream) {
  if (batch_size == 0) return;
  const auto* fp8_input = static_cast<const Fp8*>(input);
  const auto* fp8_weight = static_cast<const Fp8*>(weight);
  auto* fp8_buffer = static_cast<Fp8*>(buffer);
  if (use_bf16_mul) {
    launch_gate_up_pertensor<true>(fp8_input, fp8_weight, gate_up_scale, act_and_mul_scale, ids,
                                   fp8_buffer, batch_size, num_local_experts, expert_start, stream);
  } else {
    launch_gate_up_pertensor<false>(fp8_input, fp8_weight, gate_up_scale, act_and_mul_scale, ids,
                                    fp8_buffer, batch_size, num_local_experts, expert_start,
                                    stream);
  }
}

}  // namespace warp_decode
}  // namespace fuse_moe
}  // namespace hpc
