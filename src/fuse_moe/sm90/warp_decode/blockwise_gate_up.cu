// Copyright (C) 2026 Tencent.
// Adapted from Religious-J/warp_decode, commit 1b3fff273d00d4cad4c9f366b0a74dbc80ee2e86.
// warp_decode: gate_up and standalone blockwise FP8 quantization kernels for SM90 H20-3e.
//   - Flat-route grid (B*topk, I/tile, 1) with L1::evict_first weight loads
//   - Software prefetch + bare #pragma unroll for small CTA counts; #pragma unroll 1 for B>=2
//   - Intra-CTA kSplitK=4 for low-CTA H=4096 B=1 shapes
//   - SM90 PDL completion trigger after the K-loop (overlap into quantize / down)

#include <cuda_bf16.h>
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
using detail::kScaleGroup;
using detail::kVecBytes;
using detail::kWarpSize;
using detail::load_evict_u4;
using detail::make_pdl_config;
using detail::silu_bf16_mul;
using detail::unpack_fp8_f2;
using detail::warp_reduce_max;
using detail::warp_reduce_sum;

constexpr int kWarpsPerCta = 4;
constexpr int kThreadsPerCta = kWarpsPerCta * kWarpSize;
constexpr int kOutsPerWarp = 2;

// Measured SM90 H20-3e Cold-L2 dispatch thresholds (base_ctas = B*topk*I/(kWarps*kOutsPerWarp)):
constexpr int kSplitKMinHidden = 4096;
constexpr int kSplitKMaxBaseCtas = 160;     // B=1 shapes needing intra-CTA Split-K=4.
constexpr int kSingleOutMaxBaseCtas = 320;  // B=1 shapes using OUTS=1 for extra CTAs.
constexpr int kPrefetchMaxBaseCtas = 320;   // B=2 shapes still latency-bound without prefetch.

static_assert(kScaleGroup % kOutsPerWarp == 0);

__global__ void quantize_fp8_blockwise_kernel(const Bf16* X,   // [rows, cols]
                                              Fp8* out,        // [rows, cols]
                                              float* scale,    // [rows, cols / kScaleGroup]
                                              int rows, int cols) {
  const int lane_id = threadIdx.x & (kWarpSize - 1);
  const size_t group = static_cast<size_t>(blockIdx.x) * kWarpsPerCta + threadIdx.x / kWarpSize;
  if (group >= static_cast<size_t>(rows) * (cols / kScaleGroup)) return;

  cudaGridDependencySynchronize();

  const size_t offset = group * kScaleGroup + lane_id * 4;
  uint2 packed = *reinterpret_cast<const uint2*>(X + offset);
  const auto* values = reinterpret_cast<const Bf16*>(&packed);
  float xf[4];
  float max_abs = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xf[i] = __bfloat162float(values[i]);
    max_abs = fmaxf(max_abs, fabsf(xf[i]));
  }

  const float group_scale = __fdiv_rn(fmaxf(warp_reduce_max(max_abs), 1.e-10f), 448.f);
  if (lane_id == 0) scale[group] = group_scale;
  const float inv_scale = __fdiv_rn(1.f, group_scale);
  __nv_fp8x2_e4m3 lo(make_float2(xf[0] * inv_scale, xf[1] * inv_scale));
  __nv_fp8x2_e4m3 hi(make_float2(xf[2] * inv_scale, xf[3] * inv_scale));
  *reinterpret_cast<uint32_t*>(out + offset) = uint32_t(lo.__x) | (uint32_t(hi.__x) << 16);
  cudaTriggerProgrammaticLaunchCompletion();
}

template <bool kPrefetchNext, int kOuts = kOutsPerWarp, int kGateWarps = kWarpsPerCta,
          int kStaticHidden = 0, int kStaticInter = 0, int kStaticExperts = 0, int kStaticTopk = 0,
          bool kFlatRoutes = (kStaticTopk != 0), bool kCacheFactors = false, int kSplitK = 1,
          bool kBf16Input = false>
__global__ void moe_gate_up_3d_batched_kernel(
    const void* X,         // [B, hidden] (FP8 e4m3 or BF16 when kBf16Input)
    const Fp8* W,          // [E, 2*inter, hidden]
    const float* x_scale,  // [B, hidden / kScaleGroup] (unused when kBf16Input)
    const float* w_scale,  // [E, 2*inter / kScaleGroup, padded K-scale columns]
    const int* topk_ids,   // [B, topk]
    Bf16* out,             // [B*topk, inter]
    int hidden, int inter, int num_experts, int topk, int expert_start) {
  static_assert(kScaleGroup % kOuts == 0);
  static_assert(!kCacheFactors || (kStaticHidden > 0 && kStaticHidden <= 4096));
  static_assert(kSplitK == 1 || (kOuts == 1 && kGateWarps % kSplitK == 0));
  static_assert(kSplitK == 1 ||
                (kStaticHidden > 0 && kStaticHidden % (kSplitK * kWarpSize * kVecBytes) == 0));
  constexpr int kRowsPerCta = kGateWarps / kSplitK;
  const int hidden_size = kStaticHidden ? kStaticHidden : hidden;
  const int inter_size = kStaticInter ? kStaticInter : inter;
  const int experts = kStaticExperts ? kStaticExperts : num_experts;
  const int route_topk = kStaticTopk ? kStaticTopk : topk;
  const int token_id = kFlatRoutes ? blockIdx.x / route_topk : blockIdx.x;
  const int flat_tok = kFlatRoutes ? blockIdx.x : token_id * route_topk + blockIdx.z;
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & (kWarpSize - 1);
  const int row_in_cta = (kSplitK > 1) ? (warp_id / kSplitK) : warp_id;
  const int k_part = (kSplitK > 1) ? (warp_id % kSplitK) : 0;
  const int neuron_n = (kSplitK > 1) ? (blockIdx.y * kRowsPerCta + row_in_cta)
                                     : ((blockIdx.y * kGateWarps + warp_id) * kOuts);
  const int global_expert_id = topk_ids[flat_tok];

  if (!is_local_expert(global_expert_id, expert_start, experts)) {
    if (lane_id == 0 && (kSplitK == 1 || k_part == 0)) {
      const size_t out_off = static_cast<size_t>(flat_tok) * inter_size + neuron_n;
      if constexpr (kOuts == 1) {
        out[out_off] = __float2bfloat16_rn(0.f);
      } else {
        const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.f, 0.f);
        auto* out2 = reinterpret_cast<__nv_bfloat162*>(out + out_off);
#pragma unroll
        for (int j = 0; j < kOuts / 2; ++j) {
          out2[j] = zero2;
        }
      }
    }
    return;
  }

  const int expert_id = global_expert_id - expert_start;
  const int weight_scale_cols = (hidden_size / kScaleGroup + 3) / 4 * 4;
  const Fp8* x_ptr =
      kBf16Input ? nullptr : static_cast<const Fp8*>(X) + static_cast<size_t>(token_id) * hidden_size;
  const Bf16* x_bf16_ptr =
      kBf16Input ? static_cast<const Bf16*>(X) + static_cast<size_t>(token_id) * hidden_size
                 : nullptr;
  const size_t expert_stride = static_cast<size_t>(2 * inter_size) * hidden_size;
  const Fp8* gate_ptr = W + static_cast<size_t>(expert_id) * expert_stride +
                        static_cast<size_t>(neuron_n) * hidden_size;
  const Fp8* up_ptr = gate_ptr + static_cast<size_t>(inter_size) * hidden_size;
  const size_t ws_row = static_cast<size_t>(expert_id) * (2 * inter_size / kScaleGroup) +
                        neuron_n / kScaleGroup;
  const float* gate_scale = w_scale + ws_row * weight_scale_cols;
  const float* up_scale = gate_scale + (inter_size / kScaleGroup) * weight_scale_cols;

  float acc_gate[kOuts]{};
  float acc_up[kOuts]{};

  const int k_chunk = (kSplitK > 1) ? (hidden_size / kSplitK) : hidden_size;
  const int k_begin =
      (kSplitK > 1) ? (k_part * k_chunk + lane_id * kVecBytes) : (lane_id * kVecBytes);
  const int k_end = (kSplitK > 1) ? ((k_part + 1) * k_chunk) : hidden_size;

  uint4 pref_g, pref_u;
  if constexpr (kPrefetchNext) {
    if (k_begin < k_end) {
      pref_g = load_evict_u4(&gate_ptr[k_begin]);
      pref_u = load_evict_u4(&up_ptr[k_begin]);
    }
  }

  float cached_gate_factor = 0.f, cached_up_factor = 0.f;
  if constexpr (kCacheFactors) {
    if (lane_id < hidden_size / kScaleGroup) {
      if constexpr (kBf16Input) {
        cached_gate_factor = gate_scale[lane_id];
        cached_up_factor = up_scale[lane_id];
      } else {
        const float scale =
            x_scale[static_cast<size_t>(token_id) * (hidden_size / kScaleGroup) + lane_id];
        cached_gate_factor = scale * gate_scale[lane_id];
        cached_up_factor = scale * up_scale[lane_id];
      }
    }
  }

  auto k_step = [&](int k) {
    uint4 current_g, current_u;
    if constexpr (kPrefetchNext) {
      current_g = pref_g;
      current_u = pref_u;
    }
    float2 xf[kVecBytes / 2];
    if constexpr (kBf16Input) {
      const uint4 xv0 = *reinterpret_cast<const uint4*>(&x_bf16_ptr[k]);
      const uint4 xv1 = *reinterpret_cast<const uint4*>(&x_bf16_ptr[k + 8]);
      if constexpr (kPrefetchNext) {
        if (k + kWarpSize * kVecBytes < k_end) {
          pref_g = load_evict_u4(&gate_ptr[k + kWarpSize * kVecBytes]);
          pref_u = load_evict_u4(&up_ptr[k + kWarpSize * kVecBytes]);
        }
      }
      const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        xf[i] = __bfloat1622float2(p0[i]);
        xf[i + 4] = __bfloat1622float2(p1[i]);
      }
    } else {
      uint4 xv = *reinterpret_cast<const uint4*>(&x_ptr[k]);
      if constexpr (kPrefetchNext) {
        // Overlap the next first-output weight loads with this K block.
        if (k + kWarpSize * kVecBytes < k_end) {
          pref_g = load_evict_u4(&gate_ptr[k + kWarpSize * kVecBytes]);
          pref_u = load_evict_u4(&up_ptr[k + kWarpSize * kVecBytes]);
        }
      }
      const auto* x_pairs = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
      for (int i = 0; i < kVecBytes / 2; ++i) xf[i] = unpack_fp8_f2(x_pairs[i]);
    }
    float gate_factor, up_factor;
    if constexpr (kCacheFactors) {
      gate_factor = __shfl_sync(0xffffffff, cached_gate_factor, k / kScaleGroup);
      up_factor = __shfl_sync(0xffffffff, cached_up_factor, k / kScaleGroup);
    } else if constexpr (kBf16Input) {
      gate_factor = gate_scale[k / kScaleGroup];
      up_factor = up_scale[k / kScaleGroup];
    } else {
      const float scale =
          x_scale[static_cast<size_t>(token_id) * (hidden_size / kScaleGroup) + k / kScaleGroup];
      gate_factor = scale * gate_scale[k / kScaleGroup];
      up_factor = scale * up_scale[k / kScaleGroup];
    }

#pragma unroll
    for (int j = 0; j < kOuts; ++j) {
      uint4 gv, uv;
      if (kPrefetchNext && j == 0) {
        gv = current_g;
        uv = current_u;
      } else {
        gv = load_evict_u4(&gate_ptr[j * hidden_size + k]);
        uv = load_evict_u4(&up_ptr[j * hidden_size + k]);
      }
      const auto* g_pairs = reinterpret_cast<const uint16_t*>(&gv);
      const auto* u_pairs = reinterpret_cast<const uint16_t*>(&uv);
      float local_gate = 0.f;
      float local_up = 0.f;

#pragma unroll
      for (int i = 0; i < kVecBytes / 2; ++i) {
        const float2 gf = unpack_fp8_f2(g_pairs[i]);
        const float2 uf = unpack_fp8_f2(u_pairs[i]);
        local_gate = fmaf(xf[i].x, gf.x, local_gate);
        local_gate = fmaf(xf[i].y, gf.y, local_gate);
        local_up = fmaf(xf[i].x, uf.x, local_up);
        local_up = fmaf(xf[i].y, uf.y, local_up);
      }
      acc_gate[j] = fmaf(local_gate, gate_factor, acc_gate[j]);
      acc_up[j] = fmaf(local_up, up_factor, acc_up[j]);
    }
  };
  if constexpr (kPrefetchNext || kCacheFactors) {
#pragma unroll
    for (int k = k_begin; k < k_end; k += kWarpSize * kVecBytes) k_step(k);
  } else {
#pragma unroll 1
    for (int k = k_begin; k < k_end; k += kWarpSize * kVecBytes) k_step(k);
  }

  cudaTriggerProgrammaticLaunchCompletion();
#pragma unroll
  for (int j = 0; j < kOuts; ++j) {
    acc_gate[j] = warp_reduce_sum(acc_gate[j]);
    acc_up[j] = warp_reduce_sum(acc_up[j]);
  }

  const size_t out_off = static_cast<size_t>(flat_tok) * inter_size + neuron_n;
  if constexpr (kSplitK > 1) {
    __shared__ float smem_gate[kRowsPerCta][kSplitK];
    __shared__ float smem_up[kRowsPerCta][kSplitK];
    if (lane_id == 0) {
      smem_gate[row_in_cta][k_part] = acc_gate[0];
      smem_up[row_in_cta][k_part] = acc_up[0];
    }
    __syncthreads();
    if (lane_id == 0 && k_part == 0) {
      float g_sum = 0.f;
      float u_sum = 0.f;
#pragma unroll
      for (int p = 0; p < kSplitK; ++p) {
        g_sum += smem_gate[row_in_cta][p];
        u_sum += smem_up[row_in_cta][p];
      }
      out[out_off] = __float2bfloat16_rn(silu_bf16_mul(g_sum, u_sum));
    }
  } else if (lane_id == 0) {
    if constexpr (kOuts == 1) {
      out[out_off] = __float2bfloat16_rn(silu_bf16_mul(acc_gate[0], acc_up[0]));
    } else {
      static_assert(kOuts % 2 == 0);
      auto* out2 = reinterpret_cast<__nv_bfloat162*>(out + out_off);
#pragma unroll
      for (int j = 0; j < kOuts / 2; ++j) {
        out2[j] = __floats2bfloat162_rn(silu_bf16_mul(acc_gate[2 * j], acc_up[2 * j]),
                                        silu_bf16_mul(acc_gate[2 * j + 1], acc_up[2 * j + 1]));
      }
    }
  }
}

// Fused gate_up + SiLU*mul for blockwise FP8 decode.
template <int kStaticHidden, int kStaticInter = 0, int kStaticExperts = 0, int kStaticTopk = 0,
          bool kFlatRoutes = (kStaticTopk != 0), bool kCacheFactors = false, bool kBf16Input = false>
void launch_gate_for_shape(const void* X, const void* W, const float* x_scale, const float* w_scale,
                           const int* topk_ids, void* out, int batch_size, int hidden, int inter,
                           int num_experts, int topk, int expert_start, cudaStream_t stream) {
  const auto* weights = static_cast<const Fp8*>(W);
  auto* output = static_cast<Bf16*>(out);
  cudaLaunchAttribute attr[1];

  const int base_ctas = batch_size * topk * (inter / (kWarpsPerCta * kOutsPerWarp));
  if constexpr (kStaticHidden == kSplitKMinHidden) {
    if (batch_size == 1 && base_ctas <= kSplitKMaxBaseCtas) {
      const dim3 grid(kFlatRoutes ? batch_size * kStaticTopk : batch_size, inter,
                      kFlatRoutes ? 1 : topk);
      auto cfg = make_pdl_config(grid, dim3(kThreadsPerCta), 0, stream, attr);
      cudaLaunchKernelEx(
          &cfg,
          moe_gate_up_3d_batched_kernel<true, 1, kWarpsPerCta, kStaticHidden, kStaticInter,
                                        kStaticExperts, kStaticTopk, kFlatRoutes, kCacheFactors, 4,
                                        kBf16Input>,
          X, weights, x_scale, w_scale, topk_ids, output, hidden, inter, num_experts, topk,
          expert_start);
      return;
    }
  }
  if (batch_size == 1 && base_ctas <= kSingleOutMaxBaseCtas) {
    const dim3 grid(kFlatRoutes ? batch_size * kStaticTopk : batch_size, inter / kWarpsPerCta,
                    kFlatRoutes ? 1 : topk);
    auto cfg = make_pdl_config(grid, dim3(kThreadsPerCta), 0, stream, attr);
    cudaLaunchKernelEx(
        &cfg,
        moe_gate_up_3d_batched_kernel<true, 1, kWarpsPerCta, kStaticHidden, kStaticInter,
                                      kStaticExperts, kStaticTopk, kFlatRoutes, kCacheFactors, 1,
                                      kBf16Input>,
        X, weights, x_scale, w_scale, topk_ids, output, hidden, inter, num_experts, topk,
        expert_start);
    return;
  }
  const dim3 grid(kFlatRoutes ? batch_size * kStaticTopk : batch_size,
                  inter / (kWarpsPerCta * kOutsPerWarp), kFlatRoutes ? 1 : topk);
  if (batch_size == 1 || (batch_size <= 2 && base_ctas <= kPrefetchMaxBaseCtas)) {
    auto cfg = make_pdl_config(grid, dim3(kThreadsPerCta), 0, stream, attr);
    cudaLaunchKernelEx(
        &cfg,
        moe_gate_up_3d_batched_kernel<true, kOutsPerWarp, kWarpsPerCta, kStaticHidden, kStaticInter,
                                      kStaticExperts, kStaticTopk, kFlatRoutes, kCacheFactors, 1,
                                      kBf16Input>,
        X, weights, x_scale, w_scale, topk_ids, output, hidden, inter, num_experts, topk,
        expert_start);
  } else {
    // High-CTA B>=2 paths disable software prefetch and factor caching to stay at 54 regs
    // and use #pragma unroll 1.
    auto cfg = make_pdl_config(grid, dim3(kThreadsPerCta), 0, stream, attr);
    cudaLaunchKernelEx(
        &cfg,
        moe_gate_up_3d_batched_kernel<false, kOutsPerWarp, kWarpsPerCta, kStaticHidden,
                                      kStaticInter, kStaticExperts, kStaticTopk, kFlatRoutes, false,
                                      1, kBf16Input>,
        X, weights, x_scale, w_scale, topk_ids, output, hidden, inter, num_experts, topk,
        expert_start);
  }
}

template <bool kBf16Input>
void dispatch_gate_up(const void* X, const void* W, const float* x_scale, const float* w_scale,
                      const int* topk_ids, void* out, int batch_size, int hidden, int inter,
                      int num_experts, int topk, int expert_start, cudaStream_t stream) {
  if (!batch_size) return;

  if (hidden == 2048 && inter == 512 && num_experts == 256 && topk == 8) {
    launch_gate_for_shape<2048, 512, 256, 8, true, false, kBf16Input>(
        X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
        expert_start, stream);
  } else if (batch_size <= 8 && hidden == 3072 && num_experts == 256 && topk == 8 &&
             (inter == 512 || inter == 256)) {
    if (inter == 512) {
      launch_gate_for_shape<3072, 512, 256, 8, true, false, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    } else {
      launch_gate_for_shape<3072, 256, 256, 8, true, false, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    }
  } else if (batch_size <= 8 && hidden == 2048 && inter == 256 && num_experts == 256 && topk == 8) {
    launch_gate_for_shape<2048, 256, 256, 8, true, false, kBf16Input>(
        X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
        expert_start, stream);
  } else if (batch_size <= 8 && hidden == 6144 && inter == 256 && num_experts == 256 && topk == 8) {
    launch_gate_for_shape<6144, 256, 256, 8, true, false, kBf16Input>(
        X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
        expert_start, stream);
  } else if (batch_size <= 8 && hidden == 2048 && num_experts == 512 && topk == 10 &&
             (inter == 256 || inter == 512)) {
    if (inter == 512) {
      launch_gate_for_shape<2048, 512, 512, 10, true, false, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    } else {
      launch_gate_for_shape<2048, 256, 512, 10, true, false, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    }
  } else if (batch_size <= 8 && hidden == 4096 && num_experts == 512 && topk == 10 &&
             (inter == 128 || inter == 256)) {
    if (inter == 128) {
      launch_gate_for_shape<4096, 128, 512, 10, true, true, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    } else {
      launch_gate_for_shape<4096, 256, 512, 10, true, true, kBf16Input>(
          X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
          expert_start, stream);
    }
  } else {
    switch (hidden) {
      case 2048:
        launch_gate_for_shape<2048, 0, 0, 0, false, false, kBf16Input>(
            X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
            expert_start, stream);
        break;
      case 3072:
        launch_gate_for_shape<3072, 0, 0, 0, false, false, kBf16Input>(
            X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
            expert_start, stream);
        break;
      case 4096:
        launch_gate_for_shape<4096, 0, 0, 0, false, false, kBf16Input>(
            X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
            expert_start, stream);
        break;
      default:
        launch_gate_for_shape<0, 0, 0, 0, false, false, kBf16Input>(
            X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter, num_experts, topk,
            expert_start, stream);
    }
  }
}

}  // namespace

void quantize_async(const void* X, void* out, float* scale, int rows, int cols,
                    cudaStream_t stream) {
  if (!rows || !cols) return;
  const size_t total_groups = static_cast<size_t>(rows) * (cols / kScaleGroup);
  dim3 grid((total_groups + kWarpsPerCta - 1) / kWarpsPerCta);
  dim3 block(kThreadsPerCta);
  cudaLaunchAttribute attr[1];
  auto cfg = make_pdl_config(grid, block, 0, stream, attr);
  cudaLaunchKernelEx(&cfg, quantize_fp8_blockwise_kernel, static_cast<const Bf16*>(X),
                     static_cast<Fp8*>(out), scale, rows, cols);
}

// To add a new decode shape: add an explicit branch below (with kCacheFactors=true only for
// H=4096 shapes where compile-time K-scale shuffles pay off) and update is_warp_decode_shape.
void gate_up_async(const void* X, const void* W, const float* x_scale, const float* w_scale,
                   const int* topk_ids, void* out, int batch_size, int hidden, int inter,
                   int num_experts, int topk, int expert_start, cudaStream_t stream) {
  dispatch_gate_up<false>(X, W, x_scale, w_scale, topk_ids, out, batch_size, hidden, inter,
                          num_experts, topk, expert_start, stream);
}

void gate_up_bf16_async(const void* X, const void* W, const float* w_scale, const int* topk_ids,
                        void* out, int batch_size, int hidden, int inter, int num_experts, int topk,
                        int expert_start, cudaStream_t stream) {
  dispatch_gate_up<true>(X, W, nullptr, w_scale, topk_ids, out, batch_size, hidden, inter,
                         num_experts, topk, expert_start, stream);
}

}  // namespace warp_decode
}  // namespace fuse_moe
}  // namespace hpc
