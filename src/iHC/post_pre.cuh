// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#ifndef SRC_IHC_POST_PRE_CUH_
#define SRC_IHC_POST_PRE_CUH_

#include <cooperative_groups.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "cute/arch/simd_sm100.hpp"
#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

// CuTe uses scalar FP32 fallbacks before SM100.
__device__ __forceinline__ float2 ihc_fma2(float2 lhs, float2 rhs, float2 addend) {
  float2 result;
  cute::fma(result, lhs, rhs, addend);
  return result;
}

__device__ __forceinline__ float2 ihc_mul2(float2 lhs, float2 rhs) {
  float2 result;
  cute::mul(result, lhs, rhs);
  return result;
}

template <bool kWeightsAligned32 = false>
__device__ __forceinline__ vec_t<float, 8> ihc_load_weight8(const float* weight_ptr) {
  vec_t<float, 8> weights;
#if defined(CUTE_ARCH_LOAD256_SM100A_ENABLED)
  if constexpr (kWeightsAligned32) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(weights[0]), "=f"(weights[1]), "=f"(weights[2]), "=f"(weights[3]),
                   "=f"(weights[4]), "=f"(weights[5]), "=f"(weights[6]), "=f"(weights[7])
                 : "l"(weight_ptr));
    return weights;
  }
#endif
  *reinterpret_cast<vec_t<float, 4>*>(&weights[0]) = load<float, 4>(weight_ptr);
  *reinterpret_cast<vec_t<float, 4>*>(&weights[4]) = load<float, 4>(weight_ptr + 4);
  return weights;
}

template <int kElementsPerThread>
__device__ __forceinline__ void ihc_dot_pair(float& acc0, float& acc1,
                                             const vec_t<float, kElementsPerThread>& values,
                                             const vec_t<float, kElementsPerThread>& weights0,
                                             const vec_t<float, kElementsPerThread>& weights1) {
  float2 acc = make_float2(acc0, acc1);
#pragma unroll
  for (int elem = 0; elem < kElementsPerThread; ++elem) {
#if defined(CUTE_ARCH_FLOAT2_MATH_ENABLED)
    const float value = values[elem];
    acc = ihc_fma2(make_float2(value, value), make_float2(weights0[elem], weights1[elem]), acc);
#else
    acc.x += values[elem] * weights0[elem];
    acc.y += values[elem] * weights1[elem];
#endif
  }
  acc0 = acc.x;
  acc1 = acc.y;
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, int kThreadsPerRow, bool kFuseRmsNorm, bool kCastBfloatForNorm>
__device__ __forceinline__ void ihc_mix_epilogue(__nv_bfloat16* z_ptr, const __nv_bfloat16* y_ptr,
                                                 const float* pre_gates_ptr, int row_base,
                                                 int first_y_row, int valid_rows,
                                                 const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                                 float* norm_partial) {
  static_assert(kThreadsPerRow % 32 == 0 && kThreadsPerBlock % kThreadsPerRow == 0,
                "each row group must contain whole warps");
  static_assert(kHiddenDim % (kThreadsPerRow * kElementsPerThread) == 0,
                "row span must divide hidden size");
  constexpr int kRowGroups = kThreadsPerBlock / kThreadsPerRow;
  constexpr int kWarpsPerRow = kThreadsPerRow / 32;
  constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerRow * kElementsPerThread);
  const auto tid = threadIdx.x;
  const int group = tid / kThreadsPerRow;
  const int row_tid = tid % kThreadsPerRow;
  const int lane = row_tid % 32;
  const int warp = row_tid / 32;

#pragma unroll 1
  for (int wave = 0; wave < (kRowsPerBlock + kRowGroups - 1) / kRowGroups; ++wave) {
    const int row_idx = wave * kRowGroups + group;
    const bool valid = row_idx < valid_rows;
    using SavedOutput =
        std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
    vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
    float output_sqsum = 0.f;
    if (valid) {
      const auto gates = load<float, kHCMult>(pre_gates_ptr + row_idx * kHCMult);
      const auto* y_row_ptr =
          y_ptr + static_cast<int64_t>(first_y_row + row_idx) * kHCMult * kHiddenDim;
      auto* z_row_ptr = z_ptr + static_cast<int64_t>(row_base + row_idx) * kHiddenDim;
#pragma unroll
      for (int ch = 0; ch < kChunksPerRow; ++ch) {
        const int col = (ch * kThreadsPerRow + row_tid) * kElementsPerThread;
        vec_t<float, kElementsPerThread> output;
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) {
          output[elem] = 0.f;
        }
        auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
#pragma unroll
        for (int channel = 0; channel < kHCMult; ++channel) {
          const auto values = to<float>(
              load<__nv_bfloat16, kElementsPerThread>(y_row_ptr + channel * kHiddenDim + col));
          const auto* input_pairs = reinterpret_cast<const float2*>(&values[0]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
            output_pairs[elem] = ihc_fma2(make_float2(gates[channel], gates[channel]),
                                          input_pairs[elem], output_pairs[elem]);
          }
        }
        if constexpr (kFuseRmsNorm) {
          if constexpr (kCastBfloatForNorm) {
            saved[ch] = to<__nv_bfloat16>(output);
            output = to<float>(saved[ch]);
          } else {
            saved[ch] = output;
          }
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            output_sqsum += output[elem] * output[elem];
          }
        } else {
          store(z_row_ptr + col, to<__nv_bfloat16>(output));
        }
      }
    }

    if constexpr (kFuseRmsNorm) {
      const float warp_sum = warp_reduce_sum_xor(output_sqsum);
      if (lane == 0 && row_idx < kRowsPerBlock) {
        norm_partial[row_idx * kWarpsPerRow + warp] = warp_sum;
      }
      __syncthreads();
      if (valid) {
        float total = 0.f;
#pragma unroll
        for (int warp_idx = 0; warp_idx < kWarpsPerRow; ++warp_idx) {
          total += norm_partial[row_idx * kWarpsPerRow + warp_idx];
        }
        const float scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
        auto* z_row_ptr = z_ptr + static_cast<int64_t>(row_base + row_idx) * kHiddenDim;
#pragma unroll
        for (int ch = 0; ch < kChunksPerRow; ++ch) {
          const int col = (ch * kThreadsPerRow + row_tid) * kElementsPerThread;
          const auto rms_weights =
              to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
          auto output = to<float>(saved[ch]);
          auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
          const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
          for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
            output_pairs[pair_idx] =
                ihc_mul2(ihc_mul2(output_pairs[pair_idx], make_float2(scale, scale)),
                         weight_pairs[pair_idx]);
          }
          store(z_row_ptr + col, to<__nv_bfloat16>(output));
        }
      }
    }
  }
}

namespace kernels {

constexpr int ihc_post_pre_cluster_size(int hidden_dim) { return hidden_dim == 3072 ? 6 : 8; }

template <int kHiddenDim, int kBlocksPerCluster, bool kFuseRmsNorm, bool kCastBfloatForNorm,
          bool kUsePDL = false>
__device__ __forceinline__ void ihc_post_pre_cluster_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, float norm_eps, float hc_eps,
    float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kElementsPerThread = 8,
                kThreadsPerBlock = kHiddenDim / (kBlocksPerCluster * kElementsPerThread),
                kHiddenPerBlock = kHiddenDim / kBlocksPerCluster,
                kWarpsPerBlock = kThreadsPerBlock / 32;
  static_assert(
      kHiddenDim % (kBlocksPerCluster * kElementsPerThread) == 0 && kThreadsPerBlock % 32 == 0,
      "shards must contain whole warps");
  static_assert(kBlocksPerCluster <= 8, "use a portable cluster size");
  const auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank(), row = blockIdx.x / kBlocksPerCluster;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32,
            col = rank * kHiddenPerBlock + tid * kElementsPerThread;
  struct SharedStorage {
    float partial[9][kWarpsPerBlock];
    float sums[9], pre_gates[4], norm[kWarpsPerBlock], norm_sum, norm_scale;
  };
  __shared__ SharedStorage smem;
  if constexpr (kUsePDL) cudaGridDependencySynchronize();
  float acc_dot[8] = {}, acc_sqsum = 0.f;
  vec_t<__nv_bfloat16, kElementsPerThread> post_output_cache[4];
  const auto xa = to<float>(load<__nv_bfloat16, kElementsPerThread>(
      xa_ptr + static_cast<int64_t>(row) * kHiddenDim + col));
  const auto gates = load<float, 4>(H_post_in_ptr + row * 4);
#pragma unroll
  for (int channel = 0; channel < 4; ++channel) {
    const int64_t flat = static_cast<int64_t>(row) * 4 * kHiddenDim + channel * kHiddenDim + col;
    const auto residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(residual_ptr + flat));
    vec_t<float, kElementsPerThread> post_output;
    auto* post_pairs = reinterpret_cast<float2*>(&post_output[0]);
    const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
    const auto* residual_pairs = reinterpret_cast<const float2*>(&residual[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
      post_pairs[elem] = ihc_fma2(make_float2(gates[channel], gates[channel]), xa_pairs[elem],
                                  residual_pairs[elem]);
    const auto bf = to<__nv_bfloat16>(post_output);
    store(y_ptr + flat, bf);
    post_output_cache[channel] = bf;
    post_output = to<float>(bf);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem)
      acc_sqsum += post_output[elem] * post_output[elem];
#pragma unroll
    for (int proj = 0; proj < 8; ++proj) {
      vec_t<float, kElementsPerThread> weights;
      const float* wp =
          w_ptr + static_cast<int64_t>(proj) * 4 * kHiddenDim + channel * kHiddenDim + col;
      *reinterpret_cast<vec_t<float, 4>*>(&weights[0]) = load<float, 4>(wp);
      *reinterpret_cast<vec_t<float, 4>*>(&weights[4]) = load<float, 4>(wp + 4);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem)
        acc_dot[proj] += post_output[elem] * weights[elem];
    }
  }
#pragma unroll
  for (int proj = 0; proj < 8; ++proj) {
    const float warp_sum = warp_reduce_sum_xor(acc_dot[proj]);
    if (lane == 0) smem.partial[proj][warp] = warp_sum;
  }
  const float warp_sum = warp_reduce_sum_xor(acc_sqsum);
  if (lane == 0) smem.partial[8][warp] = warp_sum;
  __syncthreads();
  if (tid < 9) {
    float total = 0;
#pragma unroll
    for (int partial_idx = 0; partial_idx < kWarpsPerBlock; ++partial_idx)
      total += smem.partial[tid][partial_idx];
    smem.sums[tid] = total;
  }
  // Publish all projection and input-norm partials before any DSM reads.
  cluster.sync();
  if (tid < 4) {
    float pre = 0, post = 0, total = 0;
#pragma unroll
    for (int partial_idx = 0; partial_idx < kBlocksPerCluster; ++partial_idx) {
      const auto* peer = cluster.map_shared_rank(&smem, partial_idx);
      pre += peer->sums[tid];
      post += peer->sums[tid + 4];
      total += peer->sums[8];
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (4 * kHiddenDim)) + norm_eps);
    smem.pre_gates[tid] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[tid]) + hc_eps;
    if (rank == 0)
      H_post_out_ptr[row * 4 + tid] =
          magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[tid + 4]) + hc_eps;
  }
  __syncthreads();
  vec_t<float, kElementsPerThread> out;
#pragma unroll
  for (int elem = 0; elem < kElementsPerThread; ++elem) out[elem] = 0;
  auto* o2 = reinterpret_cast<float2*>(&out[0]);
#pragma unroll
  for (int channel = 0; channel < 4; ++channel) {
    const auto in = to<float>(post_output_cache[channel]);
    const auto* i2 = reinterpret_cast<const float2*>(&in[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
      o2[elem] = ihc_fma2(make_float2(smem.pre_gates[channel], smem.pre_gates[channel]), i2[elem],
                          o2[elem]);
  }
  if constexpr (kFuseRmsNorm) {
    if constexpr (kCastBfloatForNorm) out = to<float>(to<__nv_bfloat16>(out));
    float output_sqsum = 0;
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) output_sqsum += out[elem] * out[elem];
    const float norm_warp_sum = warp_reduce_sum_xor(output_sqsum);
    if (lane == 0) smem.norm[warp] = norm_warp_sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0;
#pragma unroll
      for (int partial_idx = 0; partial_idx < kWarpsPerBlock; ++partial_idx)
        total += smem.norm[partial_idx];
      smem.norm_sum = total;
    }
    // Publish output-norm partials before reading peer CTAs.
    cluster.sync();
    if (tid == 0) {
      float total = 0;
#pragma unroll
      for (int partial_idx = 0; partial_idx < kBlocksPerCluster; ++partial_idx)
        total += cluster.map_shared_rank(&smem, partial_idx)->norm_sum;
      smem.norm_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    __syncthreads();
    // Overlap the final cluster barrier with gamma loads and stores.
    cluster.barrier_arrive();
    const auto rms_weights =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
    const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
      o2[elem] = ihc_mul2(ihc_mul2(o2[elem], make_float2(smem.norm_scale, smem.norm_scale)),
                          weight_pairs[elem]);
  } else {
    cluster.barrier_arrive();
  }
  store(z_ptr + static_cast<int64_t>(row) * kHiddenDim + col, to<__nv_bfloat16>(out));
  // Remote DSM readers must finish before any owning CTA exits.
  cluster.barrier_wait();
  if constexpr (kUsePDL) cudaTriggerProgrammaticLaunchCompletion();
}

template <int kHiddenDim, int kThreadsPerBlock, bool kFuseRmsNorm, bool kCastBfloatForNorm,
          bool kUsePDL = false, bool kWeightsAligned32 = false, bool kUsePairFma = false,
          bool kRetainPostOutput = true>
__device__ __forceinline__ void ihc_post_pre_single_row_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, float norm_eps, float hc_eps,
    float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kElementsPerThread = 8,
                kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread),
                kWarpsPerBlock = kThreadsPerBlock / 32;
  static_assert(
      kThreadsPerBlock % 32 == 0 && kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
      "whole warps and complete column tiles");
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  if constexpr (kUsePDL) cudaGridDependencySynchronize();
  __shared__ float smem_partial[9][kWarpsPerBlock];
  __shared__ float smem_pre_gates[4], smem_norm_partial[kWarpsPerBlock], smem_rms_inv;
  vec_t<__nv_bfloat16, kElementsPerThread> post_output_cache[kChunksPerRow][4];
  float acc_dot[8] = {}, acc_sqsum = 0;
  auto gates = load<float, 4>(H_post_in_ptr + row * 4);
#pragma unroll
  for (int ch = 0; ch < kChunksPerRow; ++ch) {
    int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
    auto xa = to<float>(load<__nv_bfloat16, kElementsPerThread>(
        xa_ptr + static_cast<int64_t>(row) * kHiddenDim + col));
#pragma unroll
    for (int channel = 0; channel < 4; ++channel) {
      auto residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          residual_ptr + static_cast<int64_t>(row) * 4 * kHiddenDim + channel * kHiddenDim + col));
      vec_t<float, kElementsPerThread> post_output;
      auto* post_pairs = reinterpret_cast<float2*>(&post_output[0]);
      const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
      const auto* residual_pairs = reinterpret_cast<const float2*>(&residual[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
        post_pairs[elem] = ihc_fma2(make_float2(gates[channel], gates[channel]), xa_pairs[elem],
                                    residual_pairs[elem]);
      auto bf = to<__nv_bfloat16>(post_output);
      if constexpr (kRetainPostOutput) {
        post_output_cache[ch][channel] = bf;
      }
      store(y_ptr + static_cast<int64_t>(row) * 4 * kHiddenDim + channel * kHiddenDim + col, bf);
      post_output = to<float>(bf);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem)
        acc_sqsum += post_output[elem] * post_output[elem];
      if constexpr (kUsePairFma) {
#pragma unroll
        for (int proj = 0; proj < 8; proj += 2) {
          const auto* wp =
              w_ptr + static_cast<int64_t>(proj) * 4 * kHiddenDim + channel * kHiddenDim + col;
          const auto w0 = ihc_load_weight8<kWeightsAligned32>(wp);
          const auto w1 = ihc_load_weight8<kWeightsAligned32>(wp + 4 * kHiddenDim);
          auto acc = make_float2(acc_dot[proj], acc_dot[proj + 1]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem)
            acc = ihc_fma2(make_float2(post_output[elem], post_output[elem]),
                           make_float2(w0[elem], w1[elem]), acc);
          acc_dot[proj] = acc.x;
          acc_dot[proj + 1] = acc.y;
        }
      } else {
#pragma unroll
        for (int proj = 0; proj < 8; ++proj) {
          vec_t<float, kElementsPerThread> ww;
          auto wp =
              w_ptr + static_cast<int64_t>(proj) * 4 * kHiddenDim + channel * kHiddenDim + col;
          ww = ihc_load_weight8<kWeightsAligned32>(wp);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem)
            acc_dot[proj] += post_output[elem] * ww[elem];
        }
      }
    }
  }
#pragma unroll
  for (int proj = 0; proj < 8; ++proj) {
    float warp_sum = warp_reduce_sum_xor(acc_dot[proj]);
    if (lane == 0) smem_partial[proj][warp] = warp_sum;
  }
  float warp_sum = warp_reduce_sum_xor(acc_sqsum);
  if (lane == 0) smem_partial[8][warp] = warp_sum;
  __syncthreads();
  if (tid < 4) {
    float pre = 0, post = 0, total = 0;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      pre += smem_partial[tid][warp_idx];
      post += smem_partial[tid + 4][warp_idx];
      total += smem_partial[8][warp_idx];
    }
    float inv_rms = rsqrtf_ftz(total * (1.f / (4 * kHiddenDim)) + norm_eps);
    smem_pre_gates[tid] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[tid]) + hc_eps;
    H_post_out_ptr[row * 4 + tid] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[tid + 4]) + hc_eps;
  }
  __syncthreads();
  using SavedOutput = std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
  vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
  float output_sqsum = 0;
#pragma unroll
  for (int ch = 0; ch < kChunksPerRow; ++ch) {
    vec_t<float, kElementsPerThread> out;
    for (int elem = 0; elem < kElementsPerThread; ++elem) out[elem] = 0;
    auto* o2 = reinterpret_cast<float2*>(&out[0]);
#pragma unroll
    for (int channel = 0; channel < 4; ++channel) {
      vec_t<__nv_bfloat16, kElementsPerThread> values;
      if constexpr (kRetainPostOutput) {
        values = post_output_cache[ch][channel];
      } else {
        const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
        values = load<__nv_bfloat16, kElementsPerThread>(
            y_ptr + static_cast<int64_t>(row) * 4 * kHiddenDim + channel * kHiddenDim + col);
      }
      auto in = to<float>(values);
      auto* i2 = reinterpret_cast<const float2*>(&in[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
        o2[elem] = ihc_fma2(make_float2(smem_pre_gates[channel], smem_pre_gates[channel]), i2[elem],
                            o2[elem]);
    }
    if constexpr (kFuseRmsNorm) {
      if constexpr (kCastBfloatForNorm) {
        saved[ch] = to<__nv_bfloat16>(out);
        out = to<float>(saved[ch]);
      } else {
        saved[ch] = out;
      }
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) output_sqsum += out[elem] * out[elem];
    } else {
      store(z_ptr + static_cast<int64_t>(row) * kHiddenDim +
                (ch * kThreadsPerBlock + tid) * kElementsPerThread,
            to<__nv_bfloat16>(out));
    }
  }
  if constexpr (kFuseRmsNorm) {
    float ss = warp_reduce_sum_xor(output_sqsum);
    if (lane == 0) smem_norm_partial[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float total = 0;
      for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx)
        total += smem_norm_partial[warp_idx];
      smem_rms_inv = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    __syncthreads();
#pragma unroll
    for (int ch = 0; ch < kChunksPerRow; ++ch) {
      int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
      auto rms_weights = to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
      auto out = to<float>(saved[ch]);
      auto* o2 = reinterpret_cast<float2*>(&out[0]);
      auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
        o2[elem] = ihc_mul2(ihc_mul2(o2[elem], make_float2(smem_rms_inv, smem_rms_inv)),
                            weight_pairs[elem]);
      store(z_ptr + static_cast<int64_t>(row) * kHiddenDim + col, to<__nv_bfloat16>(out));
    }
  }
  if constexpr (kUsePDL) cudaTriggerProgrammaticLaunchCompletion();
}

template <int kHiddenDim, int kRowsPerBlock, int kThreadsPerBlock, int kEpilogueThreadsPerRow,
          bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL = false,
          bool kWeightsAligned32 = false, bool kSharedPost = false, bool kSm90RowsMode = false>
__device__ __forceinline__ void ihc_post_pre_rows_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, float norm_eps,
    float hc_eps, float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kHCMult = 4;
  constexpr int kProjRows = 8;
  constexpr int kElementsPerThread = 8;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  constexpr bool kSm90SingleRow = kSm90RowsMode && kRowsPerBlock == 1;
  constexpr bool kFullBlock =
      kSm90SingleRow || (kRowsPerBlock == 1 && kHiddenDim == 4096 && kFuseRmsNorm);
  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "block span must divide hidden size");
  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }
  const int row_base = blockIdx.x * kRowsPerBlock;
  const int valid_rows = kFullBlock ? 1 : min(kRowsPerBlock, num_batch - row_base);
  const auto tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(16) float smem_pre_gates[kRowsPerBlock][kHCMult];
  __shared__ float norm_partial[kRowsPerBlock * (kEpilogueThreadsPerRow / 32)];
  extern __shared__ __align__(16) __nv_bfloat16 shared_post[];
  float acc_dot[kRowsPerBlock][kProjRows];
  float acc_sqsum[kRowsPerBlock];
#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
    acc_sqsum[row_idx] = 0.f;
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      acc_dot[row_idx][proj] = 0.f;
    }
  }

#pragma unroll 1
  for (int ch = 0; ch < kChunksPerRow; ++ch) {
    const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
    vec_t<__nv_bfloat16, kElementsPerThread> reg_xa[kRowsPerBlock];
#pragma unroll
    for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
      if (row_idx < valid_rows) {
        reg_xa[row_idx] = load<__nv_bfloat16, kElementsPerThread>(
            xa_ptr + static_cast<int64_t>(row_base + row_idx) * kHiddenDim + col);
      }
    }
#pragma unroll(kSm90SingleRow ? kHCMult : 1)
    for (int channel = 0; channel < kHCMult; ++channel) {
      const int flat = channel * kHiddenDim + col;
      vec_t<float, kElementsPerThread> reg_y[kRowsPerBlock];
#pragma unroll
      for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
        if (row_idx < valid_rows) {
          const int64_t row = row_base + row_idx;
          const auto xa = to<float>(reg_xa[row_idx]);
          const auto residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(
              residual_ptr + row * kHCMult * kHiddenDim + flat));
          const float gate = H_post_in_ptr[row * kHCMult + channel];
          const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
          const auto* residual_pairs = reinterpret_cast<const float2*>(&residual[0]);
          auto* y2 = reinterpret_cast<float2*>(&reg_y[row_idx][0]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
            y2[elem] = ihc_fma2(make_float2(gate, gate), xa_pairs[elem], residual_pairs[elem]);
          }
          const auto bf = to<__nv_bfloat16>(reg_y[row_idx]);
          store(y_ptr + row * kHCMult * kHiddenDim + flat, bf);
          if constexpr (kSharedPost) {
            store(shared_post + row_idx * kHCMult * kHiddenDim + flat, bf);
          }
          reg_y[row_idx] = to<float>(bf);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc_sqsum[row_idx] += reg_y[row_idx][elem] * reg_y[row_idx][elem];
          }
        }
      }
#pragma unroll
      for (int proj = 0; proj < kProjRows; proj += 2) {
        vec_t<float, kElementsPerThread> w0, w1;
        const float* p0 = w_ptr + static_cast<int64_t>(proj) * kHCMult * kHiddenDim + flat;
        const float* p1 = p0 + kHCMult * kHiddenDim;
        if constexpr (kHiddenDim != 4096) {
          w0 = ihc_load_weight8<kWeightsAligned32>(p0);
          w1 = ihc_load_weight8<kWeightsAligned32>(p1);
        } else {
          *reinterpret_cast<vec_t<float, kElementsPerThread / 2>*>(&w0[0]) =
              load<float, kElementsPerThread / 2>(p0);
          *reinterpret_cast<vec_t<float, kElementsPerThread / 2>*>(&w0[kElementsPerThread / 2]) =
              load<float, kElementsPerThread / 2>(p0 + kElementsPerThread / 2);
          *reinterpret_cast<vec_t<float, kElementsPerThread / 2>*>(&w1[0]) =
              load<float, kElementsPerThread / 2>(p1);
          *reinterpret_cast<vec_t<float, kElementsPerThread / 2>*>(&w1[kElementsPerThread / 2]) =
              load<float, kElementsPerThread / 2>(p1 + kElementsPerThread / 2);
        }
#pragma unroll
        for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
          if (row_idx < valid_rows) {
            ihc_dot_pair<kElementsPerThread>(acc_dot[row_idx][proj], acc_dot[row_idx][proj + 1],
                                             reg_y[row_idx], w0, w1);
          }
        }
      }
    }
  }

#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      const float warp_sum = warp_reduce_sum_xor(acc_dot[row_idx][proj]);
      if (lane == 0) {
        smem_partial[row_idx][proj][warp] = warp_sum;
      }
    }
    const float warp_sum = warp_reduce_sum_xor(acc_sqsum[row_idx]);
    if (lane == 0) {
      smem_partial[row_idx][kProjRows][warp] = warp_sum;
    }
  }
  __syncthreads();
  if constexpr (!kSm90RowsMode) {
    for (int idx = tid; idx < kRowsPerBlock * (kProjRows + 1); idx += kThreadsPerBlock) {
      const int row_idx = idx / (kProjRows + 1);
      const int proj = idx % (kProjRows + 1);
      float total = 0.f;
#pragma unroll
      for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
        total += smem_partial[row_idx][proj][warp_idx];
      }
      smem_partial[row_idx][proj][0] = total;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < valid_rows * kHCMult; idx += kThreadsPerBlock) {
    const int row_idx = idx / kHCMult;
    const int channel = idx % kHCMult;
    float pre = 0.f, post = 0.f, sq = 0.f;
    if constexpr (kSm90RowsMode) {
#pragma unroll
      for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
        pre += smem_partial[row_idx][channel][warp_idx];
        post += smem_partial[row_idx][kHCMult + channel][warp_idx];
        sq += smem_partial[row_idx][kProjRows][warp_idx];
      }
    } else {
      pre = smem_partial[row_idx][channel][0];
      post = smem_partial[row_idx][kHCMult + channel][0];
      sq = smem_partial[row_idx][kProjRows][0];
    }
    const float scale = rsqrtf_ftz(sq * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem_pre_gates[row_idx][channel] =
        sigmoid(hc_scale_ptr[0] * (pre * scale) + hc_base_ptr[channel]) + hc_eps;
    H_post_out_ptr[(row_base + row_idx) * kHCMult + channel] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * scale) + hc_base_ptr[kHCMult + channel]) +
        hc_eps;
  }
  __syncthreads();
  ihc_mix_epilogue<kHCMult, kHiddenDim, kElementsPerThread, kRowsPerBlock, kThreadsPerBlock,
                   kEpilogueThreadsPerRow, kFuseRmsNorm, kCastBfloatForNorm>(
      z_ptr, kSharedPost ? shared_post : y_ptr, &smem_pre_gates[0][0], row_base,
      kSharedPost ? 0 : row_base, valid_rows, rms_weight_ptr, rms_eps, norm_partial);
  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock,
          int kRowsPerBlock, bool kUsePDL = false, bool kFuseRmsNorm = false,
          bool kCastBfloatForNorm = false, bool kWeightsAligned32 = true>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_post_pre_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                             const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                             const float* H_post_in_ptr, const float* w_ptr,
                             const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                             float norm_eps, float hc_eps, float magnitude,
                             const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f) {
  static_assert(kHCMult == 4 && kElementsPerThread == 8, "supported fused layout");
  static_assert(kHiddenDim == 3072 || kHiddenDim == 4096 || kHiddenDim == 6144,
                "supported hidden dimensions");
  ihc_post_pre_rows_device<kHiddenDim, kRowsPerBlock, kThreadsPerBlock, kThreadsPerBlock,
                           kFuseRmsNorm, kCastBfloatForNorm, kUsePDL, kWeightsAligned32>(
      y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
      hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kBlocksPerCluster,
          int kThreadsPerBlock, bool kUsePDL = false, bool kFuseRmsNorm = false,
          bool kCastBfloatForNorm = false>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_post_pre_cluster_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                     float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                     const float* w_ptr, const float* hc_scale_ptr,
                                     const float* hc_base_ptr, int num_batch, float norm_eps,
                                     float hc_eps, float magnitude,
                                     const __nv_bfloat16* rms_weight_ptr = nullptr,
                                     float rms_eps = 0.f) {
  static_assert(kHCMult == 4 && kElementsPerThread == 8, "supported fused layout");
  static_assert(kThreadsPerBlock * kElementsPerThread * kBlocksPerCluster == kHiddenDim,
                "cluster blocks must cover the hidden dimension");
  ihc_post_pre_cluster_device<kHiddenDim, kBlocksPerCluster, kFuseRmsNorm, kCastBfloatForNorm,
                              kUsePDL>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                       H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, norm_eps,
                                       hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock,
          bool kUsePDL = false, bool kFuseRmsNorm = false, bool kCastBfloatForNorm = false,
          bool kWeightsAligned32 = true, bool kUsePairFma = false, int kMinBlocksPerSm = 0>
__global__ void __launch_bounds__(kThreadsPerBlock, kMinBlocksPerSm)
    fuse_ihc_post_pre_retained_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                      float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                      const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                      const float* w_ptr, const float* hc_scale_ptr,
                                      const float* hc_base_ptr, int num_batch, float norm_eps,
                                      float hc_eps, float magnitude,
                                      const __nv_bfloat16* rms_weight_ptr = nullptr,
                                      float rms_eps = 0.f) {
  static_assert(kHCMult == 4 && kElementsPerThread == 8, "supported fused layout");
  ihc_post_pre_single_row_device<kHiddenDim, kThreadsPerBlock, kFuseRmsNorm, kCastBfloatForNorm,
                                 kUsePDL, kWeightsAligned32, kUsePairFma>(
      y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
      hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

}  // namespace kernels

inline constexpr int kPostPreElementsPerThread = 8;
inline constexpr int kPostPre6144NonClusterBatchMin = 80;

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
inline cudaError_t launch_fuse_ihc_post_pre_generic(
    int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
    float* H_post_out_ptr, const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
    const float* H_post_in_ptr, const float* w_ptr, const float* hc_scale_ptr,
    const float* hc_base_ptr, float norm_eps, float hc_eps, float magnitude,
    const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  if (num_batch == 0) {
    return cudaSuccess;
  }
  constexpr int kThreads = kHiddenDim == 3072 ? 192 : 256;
  // Cluster and specialized single-row kernels vectorize the four input gates.
  const bool post_gates_aligned =
      reinterpret_cast<uintptr_t>(H_post_in_ptr) % (4 * sizeof(float)) == 0;
  const int kRows2BatchMin = 2 * get_sm_count() + 1;
  const bool weights_aligned32 = (reinterpret_cast<uintptr_t>(w_ptr) & 31) == 0;

  cudaLaunchConfig_t config{};
  config.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  config.attrs = attrs;
  if constexpr (kUsePDL) {
    attrs[config.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[config.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
  }

  if constexpr (kHiddenDim == 6144) {
    if (num_batch < kPostPre6144NonClusterBatchMin && post_gates_aligned) {
      constexpr int kBlocks = kernels::ihc_post_pre_cluster_size(kHiddenDim);
      constexpr int kClusterThreads = kHiddenDim / (kBlocks * kPostPreElementsPerThread);
      config.gridDim = dim3(num_batch * kBlocks);
      config.blockDim = dim3(kClusterThreads);
      auto& cattr = attrs[config.numAttrs++];
      cattr.id = cudaLaunchAttributeClusterDimension;
      cattr.val.clusterDim = {kBlocks, 1, 1};
      auto kernel =
          kernels::fuse_ihc_post_pre_cluster_kernel<4, kHiddenDim, kPostPreElementsPerThread,
                                                    kBlocks, kClusterThreads, kUsePDL, kFuseRmsNorm,
                                                    kCastBfloatForNorm>;
      return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
    }
    if (num_batch < kRows2BatchMin && post_gates_aligned) {
      constexpr int kRetainedThreads = kHiddenDim / kPostPreElementsPerThread;
      config.gridDim = dim3(num_batch);
      config.blockDim = dim3(kRetainedThreads);
      auto launch = [&](auto aligned32_tag) {
        constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
        auto kernel =
            kernels::fuse_ihc_post_pre_retained_kernel<4, kHiddenDim, kPostPreElementsPerThread,
                                                       kRetainedThreads, kUsePDL, kFuseRmsNorm,
                                                       kCastBfloatForNorm, kWeightsAligned32>;
        return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr,
                                  residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                  num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
      };
      return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
    }
    constexpr int kRowsPerBlock = 2;
    constexpr int kRowsThreads = 384;
    config.gridDim = dim3((num_batch + kRowsPerBlock - 1) / kRowsPerBlock);
    config.blockDim = dim3(kRowsThreads);
    auto launch = [&](auto aligned32_tag) {
      constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
      auto kernel =
          kernels::fuse_ihc_post_pre_kernel<4, kHiddenDim, kPostPreElementsPerThread, kRowsThreads,
                                            kRowsPerBlock, kUsePDL, kFuseRmsNorm,
                                            kCastBfloatForNorm, kWeightsAligned32>;
      return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
    };
    return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
  } else {
    static_assert(kHiddenDim == 4096 || kHiddenDim == 3072, "supported hidden dimensions");
    constexpr int kClusterBlocks = kernels::ihc_post_pre_cluster_size(kHiddenDim);
    constexpr int kClusterThreads = kHiddenDim / (kClusterBlocks * kPostPreElementsPerThread);
    if (num_batch <= 128 && post_gates_aligned) {
      config.gridDim = dim3(num_batch * kClusterBlocks);
      config.blockDim = dim3(kClusterThreads);
      auto& cattr = attrs[config.numAttrs++];
      cattr.id = cudaLaunchAttributeClusterDimension;
      cattr.val.clusterDim = {kClusterBlocks, 1, 1};
      auto kernel =
          kernels::fuse_ihc_post_pre_cluster_kernel<4, kHiddenDim, kPostPreElementsPerThread,
                                                    kClusterBlocks, kClusterThreads, kUsePDL,
                                                    kFuseRmsNorm, kCastBfloatForNorm>;
      return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
    }
    const int rows = num_batch >= kRows2BatchMin ? 2 : 1;
    config.gridDim = dim3((num_batch + rows - 1) / rows);
    config.blockDim = dim3(kThreads);
    if (rows == 2) {
      auto launch = [&](auto aligned32_tag) {
        constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
        auto kernel =
            kernels::fuse_ihc_post_pre_kernel<4, kHiddenDim, 8, kThreads, 2, kUsePDL, kFuseRmsNorm,
                                              kCastBfloatForNorm, kWeightsAligned32>;
        return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr,
                                  residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                  num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
      };
      if constexpr (kHiddenDim == 4096) {
        return launch(std::false_type{});
      } else {
        return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
      }
    }
    auto launch = [&](auto aligned32_tag) {
      constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
      auto kernel =
          kernels::fuse_ihc_post_pre_kernel<4, kHiddenDim, 8, kThreads, 1, kUsePDL, kFuseRmsNorm,
                                            kCastBfloatForNorm, kWeightsAligned32>;
      return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
    };
    if constexpr (kHiddenDim == 4096) {
      return launch(std::false_type{});
    } else {
      return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
    }
  }
}

template <typename LaunchFn>
inline cudaError_t dispatch_fuse_ihc_post_pre(
    LaunchFn launch_fn, __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
    const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
    const float* w_ptr, const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
    int hc_mult, int hidden_dim, float norm_eps, float hc_eps, float magnitude, cudaStream_t stream,
    const __nv_bfloat16* rms_weight_ptr, float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  auto by_pdl = [&](auto hidden_tag, auto fuse_norm_tag, auto cast_bf_tag, auto pdl_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    constexpr bool kFuseRmsNorm = decltype(fuse_norm_tag)::value;
    constexpr bool kCastBfloatForNorm = decltype(cast_bf_tag)::value;
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    return launch_fn.template operator()<kHidden, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>(
        num_batch, stream, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr,
        hc_scale_ptr, hc_base_ptr, norm_eps, hc_eps, magnitude,
        kFuseRmsNorm ? rms_weight_ptr : nullptr, kFuseRmsNorm ? rms_eps : 0.f);
  };
  auto by_norm = [&](auto hidden_tag, auto fuse_norm_tag, auto cast_bf_tag) {
    return use_pdl ? by_pdl(hidden_tag, fuse_norm_tag, cast_bf_tag, std::true_type{})
                   : by_pdl(hidden_tag, fuse_norm_tag, cast_bf_tag, std::false_type{});
  };
  auto by_hidden = [&](auto hidden_tag) {
    if (rms_weight_ptr == nullptr) {
      return by_norm(hidden_tag, std::false_type{}, std::false_type{});
    } else if (cast_bfloat_for_norm) {
      return by_norm(hidden_tag, std::true_type{}, std::true_type{});
    } else {
      return by_norm(hidden_tag, std::true_type{}, std::false_type{});
    }
  };

  if (hidden_dim == 6144) {
    return by_hidden(std::integral_constant<int, 6144>{});
  } else if (hidden_dim == 4096) {
    return by_hidden(std::integral_constant<int, 4096>{});
  } else if (hidden_dim == 3072) {
    return by_hidden(std::integral_constant<int, 3072>{});
  } else {
    return cudaErrorInvalidValue;
  }
}

}  // namespace iHC
}  // namespace hpc

#endif  // SRC_IHC_POST_PRE_CUH_
