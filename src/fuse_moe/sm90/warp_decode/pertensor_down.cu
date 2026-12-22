// Copyright (C) 2026 Tencent.
// Output-oriented FP8 per-tensor down decode, adapted from Religious-J/warp_decode
// commit 1b3fff2.
// Optimized for SM90 H20-3e (Hunyuan-v3 TP8: H=4096, I=192, top-k=8):
//   - coalesced 512B/step warp-wide uint4 (8 rows * 192B = 3 * 512B),
//     L1::evict_first, 1/32-prescaled __hfma2, 0 spills;
//   - 8-warp kSplitTopk=true for B<=3 (kBlocks=1/2), zero-barrier serial loop for B>=4
//     (1-warp/CTA for B=4,5, 2-warp/CTA for B>=6, 1-slot pre-PDL prefetch).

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
using detail::kVecBytes;
using detail::kWarpSize;
using detail::load_evict_u4;
using detail::make_pdl_config;
using detail::prefetch_l2;
using detail::unpack_fp8_h2;

constexpr int kHidden = 4096;
constexpr int kInter = 192;
constexpr int kTopk = 8;

// Derived coalesced 512B/step geometry for down_pertensor_kernel (8 rows * 192B = 3 * 512B).
constexpr int kDownRowsPerBlock = 8;
constexpr int kDownChunksPerRow = kInter / kVecBytes;
constexpr int kDownBlockBytes = kDownRowsPerBlock * kInter;
constexpr int kDownStepsPerBlock = kDownBlockBytes / (kWarpSize * kVecBytes);
constexpr int kDownBlockPartials = kDownStepsPerBlock * kWarpSize;
constexpr int kDownStep1ChunkDelta = kWarpSize % kDownChunksPerRow;
constexpr int kDownStep2ChunkDelta = (2 * kWarpSize) % kDownChunksPerRow;

static_assert(kInter % kVecBytes == 0);
static_assert(kDownBlockBytes % (kWarpSize * kVecBytes) == 0);
static_assert(kDownStepsPerBlock == 3);

// Down kernel with L1::evict_first, PDL weight prefetch, and coalesced 512B/step warp-wide uint4:
// - kSplitTopk=false: serial top-k loop, zero __syncthreads() (used for B>=4).
// - kSplitTopk=true:  8 warps in parallel over top-k (used for B<=3).
template <bool kSplitTopk, int kWarps, int kPrefetchSlots = 2, int kBlocks = 1>
__global__ __launch_bounds__(kSplitTopk ? kTopk * kWarpSize : kWarps * kWarpSize,
                             kSplitTopk ? (kBlocks == 1 ? 8 : 4)
                                        : (kBlocks == 1 ? (2048 / (kWarps * kWarpSize)) : 16))
void down_pertensor_kernel(const Fp8* buffer, const Fp8* weight, const float* down_scale,
                           const int* ids, const float* route_scale, const Bf16* shared_output,
                           Bf16* out, int num_local_experts, int expert_start) {
  if constexpr (!kSplitTopk) {
    // Coalesced 512B/step warp-wide uint4, serial top-k, zero __syncthreads().
    // kBlocks consecutive 8-row blocks share the loaded/prescaled activation chunk xh[8].
    constexpr int kRowsPerWarp = kBlocks * kDownRowsPerBlock;
    const int token = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int h_base = (blockIdx.y * kWarps + warp) * kRowsPerWarp;

    // Zero-register L2 prefetch across PDL boundary for first kPrefetchSlots slots.
#pragma unroll
    for (int s = 0; s < kPrefetchSlots; ++s) {
      const int ge = ids[token * kTopk + s];
      if (is_local_expert(ge, expert_start, num_local_experts)) {
        const int e = ge - expert_start;
        const Fp8* w0 = weight + (static_cast<size_t>(e) * kHidden + h_base) * kInter;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
          for (int step = 0; step < kDownStepsPerBlock; ++step) {
            prefetch_l2(w0 + b * kDownBlockBytes + (step * kWarpSize + lane) * kVecBytes);
          }
        }
      }
    }

    // Keep k_off inline (not an int(&)[3] helper) so <false,2,1,2> stays at 62 regs.
    const int m0 = lane % kDownChunksPerRow;
    const int m1 = m0 + kDownStep1ChunkDelta;
    const int m2 = m0 + kDownStep2ChunkDelta;
    const int k_off[kDownStepsPerBlock] = {
        m0 * kVecBytes, (m1 >= kDownChunksPerRow ? m1 - kDownChunksPerRow : m1) * kVecBytes,
        (m2 >= kDownChunksPerRow ? m2 - kDownChunksPerRow : m2) * kVecBytes};
    const __half2 prescale_h2 = __float2half2_rn(kHalf2Prescale);
    const __half2 zero_h2 = __float2half2_rn(0.f);
    float acc[kBlocks][kDownStepsPerBlock]{};

    cudaGridDependencySynchronize();

#pragma unroll 1
    for (int slot = 0; slot < kTopk; ++slot) {
      const int route = token * kTopk + slot;
      const int global_expert = ids[route];
      if (!is_local_expert(global_expert, expert_start, num_local_experts)) continue;
      const int expert = global_expert - expert_start;
      const Fp8* w_base = weight + (static_cast<size_t>(expert) * kHidden + h_base) * kInter;
      const Fp8* x = buffer + route * kInter;
      const float scale = down_scale[expert] * route_scale[route] * kHalf2Unscale;

#pragma unroll
      for (int step = 0; step < kDownStepsPerBlock; ++step) {
        uint4 wv[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          wv[b] = load_evict_u4(w_base + b * kDownBlockBytes +
                                (step * kWarpSize + lane) * kVecBytes);
        }
        const uint4 xv = *reinterpret_cast<const uint4*>(x + k_off[step]);
        const auto* xp = reinterpret_cast<const uint16_t*>(&xv);
        __half2 xh[kVecBytes / 2];
#pragma unroll
        for (int i = 0; i < kVecBytes / 2; ++i) {
          xh[i] = __hmul2(unpack_fp8_h2(xp[i]), prescale_h2);
        }
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          const auto* wp = reinterpret_cast<const uint16_t*>(&wv[b]);
          __half2 d0 = zero_h2, d1 = zero_h2;
#pragma unroll
          for (int i = 0; i < kVecBytes / 4; ++i) {
            d0 = __hfma2(xh[2 * i], unpack_fp8_h2(wp[2 * i]), d0);
            d1 = __hfma2(xh[2 * i + 1], unpack_fp8_h2(wp[2 * i + 1]), d1);
          }
          const float2 df = __half22float2(__hadd2(d0, d1));
          acc[b][step] = fmaf(df.x + df.y, scale, acc[b][step]);
        }
      }
    }

    __shared__ float warp_partials[kWarps][kBlocks][kDownBlockPartials];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int step = 0; step < kDownStepsPerBlock; ++step) {
        warp_partials[warp][b][step * kWarpSize + lane] = acc[b][step];
      }
    }
    __syncwarp();
    if (lane < kRowsPerWarp) {
      const int b = lane / kDownRowsPerBlock;
      const int r = lane & (kDownRowsPerBlock - 1);
      float value = 0.f;
#pragma unroll
      for (int c = 0; c < kDownChunksPerRow; ++c) {
        value += warp_partials[warp][b][r * kDownChunksPerRow + c];
      }
      const size_t index = static_cast<size_t>(token) * kHidden + h_base + lane;
      if (shared_output != nullptr) value += __bfloat162float(shared_output[index]);
      out[index] = __float2bfloat16_rn(value);
    }
  } else {
    // kSplitTopk == true: coalesced 512B/step warp-wide uint4, 8 warps parallel over top-k.
    // kBlocks consecutive 8-row blocks share the loaded/prescaled activation chunk xh[8].
    constexpr int kRowsPerCta = kBlocks * kDownRowsPerBlock;
    const int token = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int h_base = blockIdx.y * kRowsPerCta;
    const int route = token * kTopk + warp;
    const int global_expert = ids[route];
    const bool local = is_local_expert(global_expert, expert_start, num_local_experts);

    if (local) {
      const int expert = global_expert - expert_start;
      const Fp8* w_base = weight + (static_cast<size_t>(expert) * kHidden + h_base) * kInter;
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int step = 0; step < kDownStepsPerBlock; ++step) {
          prefetch_l2(w_base + b * kDownBlockBytes + (step * kWarpSize + lane) * kVecBytes);
        }
      }
    }

    const int m0 = lane % kDownChunksPerRow;
    const int m1 = m0 + kDownStep1ChunkDelta;
    const int m2 = m0 + kDownStep2ChunkDelta;
    const int k_off[kDownStepsPerBlock] = {
        m0 * kVecBytes, (m1 >= kDownChunksPerRow ? m1 - kDownChunksPerRow : m1) * kVecBytes,
        (m2 >= kDownChunksPerRow ? m2 - kDownChunksPerRow : m2) * kVecBytes};

    cudaGridDependencySynchronize();

    __shared__ float warp_tmp[kTopk][kDownBlockPartials];
    __shared__ float expert_out[kTopk][kRowsPerCta];
    float acc[kBlocks][kDownStepsPerBlock]{};
    if (local) {
      const int expert = global_expert - expert_start;
      const Fp8* w_base = weight + (static_cast<size_t>(expert) * kHidden + h_base) * kInter;
      const Fp8* x = buffer + route * kInter;
      const float scale = down_scale[expert] * route_scale[route] * kHalf2Unscale;
      const __half2 prescale_h2 = __float2half2_rn(kHalf2Prescale);
      const __half2 zero_h2 = __float2half2_rn(0.f);

#pragma unroll
      for (int step = 0; step < kDownStepsPerBlock; ++step) {
        uint4 wv[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          wv[b] = load_evict_u4(w_base + b * kDownBlockBytes +
                                (step * kWarpSize + lane) * kVecBytes);
        }
        const uint4 xv = *reinterpret_cast<const uint4*>(x + k_off[step]);
        const auto* xp = reinterpret_cast<const uint16_t*>(&xv);
        __half2 xh[kVecBytes / 2];
#pragma unroll
        for (int i = 0; i < kVecBytes / 2; ++i) {
          xh[i] = __hmul2(unpack_fp8_h2(xp[i]), prescale_h2);
        }
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          const auto* wp = reinterpret_cast<const uint16_t*>(&wv[b]);
          __half2 d0 = zero_h2, d1 = zero_h2;
#pragma unroll
          for (int i = 0; i < kVecBytes / 4; ++i) {
            d0 = __hfma2(xh[2 * i], unpack_fp8_h2(wp[2 * i]), d0);
            d1 = __hfma2(xh[2 * i + 1], unpack_fp8_h2(wp[2 * i + 1]), d1);
          }
          const float2 df = __half22float2(__hadd2(d0, d1));
          acc[b][step] = (df.x + df.y) * scale;
        }
      }
    }

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int step = 0; step < kDownStepsPerBlock; ++step) {
        warp_tmp[warp][step * kWarpSize + lane] = acc[b][step];
      }
      __syncwarp();
      if (lane < kDownRowsPerBlock) {
        float slot_val = 0.f;
#pragma unroll
        for (int c = 0; c < kDownChunksPerRow; ++c) {
          slot_val += warp_tmp[warp][lane * kDownChunksPerRow + c];
        }
        expert_out[warp][b * kDownRowsPerBlock + lane] = slot_val;
      }
      __syncwarp();
    }
    __syncthreads();

    if (threadIdx.x < kRowsPerCta) {
      float value = 0.f;
#pragma unroll
      for (int slot = 0; slot < kTopk; ++slot) {
        value += expert_out[slot][threadIdx.x];
      }
      const size_t index = static_cast<size_t>(token) * kHidden + h_base + threadIdx.x;
      if (shared_output != nullptr) value += __bfloat162float(shared_output[index]);
      out[index] = __float2bfloat16_rn(value);
    }
  }
}

template <bool kSplitTopk, int kWarps, int kPrefetchSlots = 2, int kBlocks = 1>
void launch_down_pertensor(const Fp8* buffer, const Fp8* weight, const float* down_scale,
                           const int* ids, const float* topk_scale, const Bf16* shared_output,
                           Bf16* out, int batch_size, int num_local_experts, int expert_start,
                           cudaStream_t stream) {
  constexpr int kOutTile = kSplitTopk ? kBlocks * kDownRowsPerBlock
                                      : kWarps * kBlocks * kDownRowsPerBlock;
  constexpr int kThreads = kSplitTopk ? kTopk * kWarpSize : kWarps * kWarpSize;
  static_assert(kHidden % kOutTile == 0);
  const dim3 grid(batch_size, kHidden / kOutTile);
  const dim3 block(kThreads);
  cudaLaunchAttribute attr[1];
  auto cfg = make_pdl_config(grid, block, 0, stream, attr);
  cudaLaunchKernelEx(&cfg, down_pertensor_kernel<kSplitTopk, kWarps, kPrefetchSlots, kBlocks>,
                     buffer, weight, down_scale, ids, topk_scale, shared_output, out,
                     num_local_experts, expert_start);
}

}  // namespace

// Measured SM90 H20-3e Cold-L2 batch tiers:
//   B=1:   split-topk kBlocks=1 (32 regs)
//   B=2,3: split-topk kBlocks=2 (56 regs)
//   B=4,5: serial zero-barrier 1 warp/CTA kBlocks=2, 1-slot prefetch (1024-1280 CTAs)
//   B>=6:  serial zero-barrier 2 warps/CTA kBlocks=2, 1-slot prefetch (62 regs)
void down_pertensor_async(const void* buffer, const void* weight, const float* down_scale,
                          const int* ids, const float* topk_scale, const void* shared_output,
                          void* out, int batch_size, int num_local_experts, int expert_start,
                          cudaStream_t stream) {
  if (batch_size == 0) return;
  const auto* fp8_buffer = static_cast<const Fp8*>(buffer);
  const auto* fp8_weight = static_cast<const Fp8*>(weight);
  const auto* shared = static_cast<const Bf16*>(shared_output);
  auto* output = static_cast<Bf16*>(out);
  if (batch_size == 1) {
    launch_down_pertensor<true, kTopk, 2, 1>(fp8_buffer, fp8_weight, down_scale, ids, topk_scale,
                                             shared, output, batch_size, num_local_experts,
                                             expert_start, stream);
  } else if (batch_size <= 3) {
    launch_down_pertensor<true, kTopk, 2, 2>(fp8_buffer, fp8_weight, down_scale, ids, topk_scale,
                                             shared, output, batch_size, num_local_experts,
                                             expert_start, stream);
  } else if (batch_size <= 5) {
    launch_down_pertensor<false, 1, 1, 2>(fp8_buffer, fp8_weight, down_scale, ids, topk_scale,
                                          shared, output, batch_size, num_local_experts,
                                          expert_start, stream);
  } else {
    launch_down_pertensor<false, 2, 1, 2>(fp8_buffer, fp8_weight, down_scale, ids, topk_scale,
                                          shared, output, batch_size, num_local_experts,
                                          expert_start, stream);
  }
}

}  // namespace warp_decode
}  // namespace fuse_moe
}  // namespace hpc
