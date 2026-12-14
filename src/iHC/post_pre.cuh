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

inline constexpr int kPostPreHCMult = 4;
inline constexpr int kPostPreProjRows = 2 * kPostPreHCMult;
inline constexpr int kPostPreElementsPerThread = 8;
inline constexpr int kPostPre6144NonClusterBatchMin = 80;

constexpr int ihc_post_pre_cluster_size(int hidden_dim) { return hidden_dim == 3072 ? 6 : 8; }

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

// ============================================================================
// Portable PostPre Kernel Configs
// ============================================================================

template <int kHiddenDim_, int kClusterX_, bool kFuseRmsNorm_, bool kCastBfloatForNorm_,
          bool kUsePDL_ = false, int kMinBlocksPerSm_ = 0>
struct PostPreClusterConfig {
  static constexpr int kHCMult = kPostPreHCMult;
  static constexpr int kProjRows = kPostPreProjRows;
  static constexpr int kHiddenDim = kHiddenDim_;
  static constexpr int kClusterX = kClusterX_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kHiddenPerBlock = kHiddenDim / kClusterX;
  static constexpr int kThreadsPerBlock = kHiddenPerBlock / kElementsPerThread;
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;

  static_assert(kHiddenDim % (kClusterX * kElementsPerThread) == 0 && kThreadsPerBlock % 32 == 0,
                "shards must contain whole warps");
  static_assert(kClusterX <= 8, "use a portable cluster size");

  template <typename T>
  __device__ __forceinline__ static T* row_ptr(T* base, int irow, int icol) {
    return base + static_cast<int64_t>(irow) * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* channel_ptr(T* base, int irow, int ichannel, int icol) {
    return base + static_cast<int64_t>(irow) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* weight_ptr(T* base, int iproj, int ichannel, int icol) {
    return base + static_cast<int64_t>(iproj) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
};

template <int kHiddenDim_, int kThreadsPerBlock_, bool kFuseRmsNorm_, bool kCastBfloatForNorm_,
          bool kUsePDL_ = false, bool kWeightsAligned32_ = false, bool kUsePairFma_ = false,
          bool kRetainPostOutput_ = true, int kMinBlocksPerSm_ = 0>
struct PostPreSingleRowConfig {
  static constexpr int kHCMult = kPostPreHCMult;
  static constexpr int kProjRows = kPostPreProjRows;
  static constexpr int kHiddenDim = kHiddenDim_;
  static constexpr int kThreadsPerBlock = kThreadsPerBlock_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;
  static constexpr bool kWeightsAligned32 = kWeightsAligned32_;
  static constexpr bool kUsePairFma = kUsePairFma_;
  static constexpr bool kRetainPostOutput = kRetainPostOutput_;

  static_assert(kThreadsPerBlock % 32 == 0 &&
                    kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "whole warps and complete column tiles");

  template <typename T>
  __device__ __forceinline__ static T* row_ptr(T* base, int irow, int icol) {
    return base + static_cast<int64_t>(irow) * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* channel_ptr(T* base, int irow, int ichannel, int icol) {
    return base + static_cast<int64_t>(irow) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* weight_ptr(T* base, int iproj, int ichannel, int icol) {
    return base + static_cast<int64_t>(iproj) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
};

template <int kHiddenDim_, int kRowsPerBlock_, int kThreadsPerBlock_, int kEpilogueThreadsPerRow_,
          bool kFuseRmsNorm_, bool kCastBfloatForNorm_, bool kUsePDL_ = false,
          bool kWeightsAligned32_ = false, bool kSharedPost_ = false, bool kSm90RowsMode_ = false,
          int kMinBlocksPerSm_ = 0>
struct PostPreRowsConfig {
  static constexpr int kHCMult = kPostPreHCMult;
  static constexpr int kProjRows = kPostPreProjRows;
  static constexpr int kHiddenDim = kHiddenDim_;
  static constexpr int kRowsPerBlock = kRowsPerBlock_;
  static constexpr int kThreadsPerBlock = kThreadsPerBlock_;
  static constexpr int kEpilogueThreadsPerRow = kEpilogueThreadsPerRow_;
  static constexpr int kElementsPerThread = kPostPreElementsPerThread;
  static constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
  static constexpr int kChunksPerRow = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  static constexpr int kRowGroups = kThreadsPerBlock / kEpilogueThreadsPerRow;
  static constexpr int kEpilogueWarpsPerRow = kEpilogueThreadsPerRow / 32;
  static constexpr int kEpilogueChunksPerRow =
      kHiddenDim / (kEpilogueThreadsPerRow * kElementsPerThread);
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr bool kUsePDL = kUsePDL_;
  static constexpr bool kWeightsAligned32 = kWeightsAligned32_;
  static constexpr bool kSharedPost = kSharedPost_;
  static constexpr bool kSm90RowsMode = kSm90RowsMode_;
  static constexpr bool kSm90SingleRow = kSm90RowsMode && kRowsPerBlock == 1;
  static constexpr bool kFullBlock =
      kSm90SingleRow || (kRowsPerBlock == 1 && kHiddenDim == 4096 && kFuseRmsNorm);

  static_assert(kHiddenDim == 3072 || kHiddenDim == 4096 || kHiddenDim == 6144,
                "supported hidden dimensions");
  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "block span must divide hidden size");
  static_assert(kEpilogueThreadsPerRow % 32 == 0 && kThreadsPerBlock % kEpilogueThreadsPerRow == 0,
                "each row group must contain whole warps");
  static_assert(kHiddenDim % (kEpilogueThreadsPerRow * kElementsPerThread) == 0,
                "row span must divide hidden size");

  template <typename T>
  __device__ __forceinline__ static T* row_ptr(T* base, int irow, int icol) {
    return base + static_cast<int64_t>(irow) * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* channel_ptr(T* base, int irow, int ichannel, int icol) {
    return base + static_cast<int64_t>(irow) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
  template <typename T>
  __device__ __forceinline__ static T* weight_ptr(T* base, int iproj, int ichannel, int icol) {
    return base + static_cast<int64_t>(iproj) * kHCMult * kHiddenDim + ichannel * kHiddenDim + icol;
  }
};

namespace kernels {

template <typename Config>
__device__ __forceinline__ void ihc_mix_epilogue(__nv_bfloat16* z_ptr, const __nv_bfloat16* y_ptr,
                                                 const float* pre_gates_ptr, int row_base,
                                                 int first_y_row, int valid_rows,
                                                 const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                                 float* norm_partial) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kRowsPerBlock = Config::kRowsPerBlock;
  constexpr int kThreadsPerRow = Config::kEpilogueThreadsPerRow;
  constexpr int kRowGroups = Config::kRowGroups;
  constexpr int kWarpsPerRow = Config::kEpilogueWarpsPerRow;
  constexpr int kChunksPerRow = Config::kEpilogueChunksPerRow;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;

  const int idx = threadIdx.x;
  const int igroup = idx / kThreadsPerRow;
  const int idx_in_row = idx % kThreadsPerRow;
  const int ilane = idx_in_row % 32;
  const int iwarp = idx_in_row / 32;

#pragma unroll 1
  for (int iwave = 0; iwave < (kRowsPerBlock + kRowGroups - 1) / kRowGroups; ++iwave) {
    const int irow_local = iwave * kRowGroups + igroup;
    const bool is_valid = irow_local < valid_rows;
    using SavedOutput =
        std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
    vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
    float output_sqsum = 0.f;

    if (is_valid) {
      const auto gates = load<float, kHCMult>(pre_gates_ptr + irow_local * kHCMult);
      const int y_row = first_y_row + irow_local;
      const int z_row = row_base + irow_local;
#pragma unroll
      for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
        const int icol = (ichunk * kThreadsPerRow + idx_in_row) * kElementsPerThread;
        vec_t<float, kElementsPerThread> rOut;
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) {
          rOut[elem] = 0.f;
        }
        auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
#pragma unroll
        for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
          const auto values = to<float>(load<__nv_bfloat16, kElementsPerThread>(
              Config::channel_ptr(y_ptr, y_row, ichannel, icol)));
          const auto* in_pairs = reinterpret_cast<const float2*>(&values[0]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
            out_pairs[elem] = ihc_fma2(make_float2(gates[ichannel], gates[ichannel]),
                                       in_pairs[elem], out_pairs[elem]);
          }
        }
        if constexpr (kFuseRmsNorm) {
          if constexpr (kCastBfloatForNorm) {
            saved[ichunk] = to<__nv_bfloat16>(rOut);
            rOut = to<float>(saved[ichunk]);
          } else {
            saved[ichunk] = rOut;
          }
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            output_sqsum += rOut[elem] * rOut[elem];
          }
        } else {
          store(Config::row_ptr(z_ptr, z_row, icol), to<__nv_bfloat16>(rOut));
        }
      }
    }

    if constexpr (kFuseRmsNorm) {
      const float warp_sum = warp_reduce_sum_xor(output_sqsum);
      if (ilane == 0 && irow_local < kRowsPerBlock) {
        norm_partial[irow_local * kWarpsPerRow + iwarp] = warp_sum;
      }
      __syncthreads();
      if (is_valid) {
        float total = 0.f;
#pragma unroll
        for (int iw = 0; iw < kWarpsPerRow; ++iw) {
          total += norm_partial[irow_local * kWarpsPerRow + iw];
        }
        const float rms_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
        const int z_row = row_base + irow_local;
#pragma unroll
        for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
          const int icol = (ichunk * kThreadsPerRow + idx_in_row) * kElementsPerThread;
          const auto rms_weights =
              to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
          auto rOut = to<float>(saved[ichunk]);
          auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
          const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
          for (int ipair = 0; ipair < kElementsPerThread / 2; ++ipair) {
            out_pairs[ipair] = ihc_mul2(
                ihc_mul2(out_pairs[ipair], make_float2(rms_scale, rms_scale)), weight_pairs[ipair]);
          }
          store(Config::row_ptr(z_ptr, z_row, icol), to<__nv_bfloat16>(rOut));
        }
      }
    }
  }
}

template <typename Config>
__device__ __forceinline__ void ihc_post_pre_cluster_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, float norm_eps, float hc_eps,
    float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kClusterX = Config::kClusterX;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kHiddenPerBlock = Config::kHiddenPerBlock;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;
  constexpr bool kUsePDL = Config::kUsePDL;

  const auto cluster = cooperative_groups::this_cluster();
  const int icta_in_cluster = cluster.block_rank();
  const int irow = blockIdx.x / kClusterX;
  const int idx = threadIdx.x;
  const int ilane = idx % 32;
  const int iwarp = idx / 32;
  const int icol = icta_in_cluster * kHiddenPerBlock + idx * kElementsPerThread;

  struct SharedStorage {
    float partial[kProjRows + 1][kWarpsPerBlock];
    float sums[kProjRows + 1];
    float pre_gates[kHCMult];
    float norm[kWarpsPerBlock];
    float norm_sum;
    float norm_scale;
  };
  __shared__ SharedStorage smem;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  // Stage 1: Fused post + local projection/sqsum accumulation.
  float acc_dot[kProjRows] = {};
  float acc_sqsum = 0.f;
  vec_t<__nv_bfloat16, kElementsPerThread> rPostCache[kHCMult];

  const auto rXa =
      to<float>(load<__nv_bfloat16, kElementsPerThread>(Config::row_ptr(xa_ptr, irow, icol)));
  const auto gates = load<float, kHCMult>(H_post_in_ptr + irow * kHCMult);

#pragma unroll
  for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
    const auto rRes = to<float>(load<__nv_bfloat16, kElementsPerThread>(
        Config::channel_ptr(residual_ptr, irow, ichannel, icol)));
    vec_t<float, kElementsPerThread> rPost;
    auto* post_pairs = reinterpret_cast<float2*>(&rPost[0]);
    const auto* xa_pairs = reinterpret_cast<const float2*>(&rXa[0]);
    const auto* res_pairs = reinterpret_cast<const float2*>(&rRes[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
      post_pairs[elem] =
          ihc_fma2(make_float2(gates[ichannel], gates[ichannel]), xa_pairs[elem], res_pairs[elem]);
    }
    const auto rPostBf16 = to<__nv_bfloat16>(rPost);
    store(Config::channel_ptr(y_ptr, irow, ichannel, icol), rPostBf16);
    rPostCache[ichannel] = rPostBf16;
    rPost = to<float>(rPostBf16);

#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      acc_sqsum += rPost[elem] * rPost[elem];
    }
#pragma unroll
    for (int iproj = 0; iproj < kProjRows; ++iproj) {
      vec_t<float, kElementsPerThread> rW;
      const float* wp = Config::weight_ptr(w_ptr, iproj, ichannel, icol);
      *reinterpret_cast<vec_t<float, 4>*>(&rW[0]) = load<float, 4>(wp);
      *reinterpret_cast<vec_t<float, 4>*>(&rW[4]) = load<float, 4>(wp + 4);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) {
        acc_dot[iproj] += rPost[elem] * rW[elem];
      }
    }
  }

  // Stage 2: CTA + cluster gate reduction.
#pragma unroll
  for (int iproj = 0; iproj < kProjRows; ++iproj) {
    const float warp_sum = warp_reduce_sum_xor(acc_dot[iproj]);
    if (ilane == 0) {
      smem.partial[iproj][iwarp] = warp_sum;
    }
  }
  const float sq_warp_sum = warp_reduce_sum_xor(acc_sqsum);
  if (ilane == 0) {
    smem.partial[kProjRows][iwarp] = sq_warp_sum;
  }
  __syncthreads();

  if (idx < kProjRows + 1) {
    float total = 0.f;
#pragma unroll
    for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
      total += smem.partial[idx][iw];
    }
    smem.sums[idx] = total;
  }
  // Publish all projection and input-norm partials before any DSM reads.
  cluster.sync();

  if (idx < kHCMult) {
    float pre = 0.f;
    float post = 0.f;
    float total = 0.f;
#pragma unroll
    for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
      const auto* peer = cluster.map_shared_rank(&smem, ipeer);
      pre += peer->sums[idx];
      post += peer->sums[idx + kHCMult];
      total += peer->sums[kProjRows];
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem.pre_gates[idx] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[idx]) + hc_eps;
    if (icta_in_cluster == 0) {
      H_post_out_ptr[irow * kHCMult + idx] =
          magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[idx + kHCMult]) +
          hc_eps;
    }
  }
  __syncthreads();

  // Stage 3: Mix epilogue & optional cluster RMSNorm.
  vec_t<float, kElementsPerThread> rOut;
#pragma unroll
  for (int elem = 0; elem < kElementsPerThread; ++elem) {
    rOut[elem] = 0.f;
  }
  auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
#pragma unroll
  for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
    const auto rIn = to<float>(rPostCache[ichannel]);
    const auto* in_pairs = reinterpret_cast<const float2*>(&rIn[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
      out_pairs[elem] = ihc_fma2(make_float2(smem.pre_gates[ichannel], smem.pre_gates[ichannel]),
                                 in_pairs[elem], out_pairs[elem]);
    }
  }

  if constexpr (kFuseRmsNorm) {
    if constexpr (kCastBfloatForNorm) {
      rOut = to<float>(to<__nv_bfloat16>(rOut));
    }
    float output_sqsum = 0.f;
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      output_sqsum += rOut[elem] * rOut[elem];
    }
    const float norm_warp_sum = warp_reduce_sum_xor(output_sqsum);
    if (ilane == 0) {
      smem.norm[iwarp] = norm_warp_sum;
    }
    __syncthreads();

    if (idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        total += smem.norm[iw];
      }
      smem.norm_sum = total;
    }
    // Publish output-norm partials before reading peer CTAs.
    cluster.sync();

    if (idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int ipeer = 0; ipeer < kClusterX; ++ipeer) {
        total += cluster.map_shared_rank(&smem, ipeer)->norm_sum;
      }
      smem.norm_scale = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    __syncthreads();

    // Overlap the final cluster barrier with gamma loads and stores.
    cluster.barrier_arrive();
    const auto rms_weights =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
    const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
      out_pairs[elem] =
          ihc_mul2(ihc_mul2(out_pairs[elem], make_float2(smem.norm_scale, smem.norm_scale)),
                   weight_pairs[elem]);
    }
  } else {
    cluster.barrier_arrive();
  }

  store(Config::row_ptr(z_ptr, irow, icol), to<__nv_bfloat16>(rOut));
  // Remote DSM readers must finish before any owning CTA exits.
  cluster.barrier_wait();

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__device__ __forceinline__ void ihc_post_pre_single_row_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, float norm_eps, float hc_eps,
    float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kChunksPerRow = Config::kChunksPerRow;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kWeightsAligned32 = Config::kWeightsAligned32;
  constexpr bool kUsePairFma = Config::kUsePairFma;
  constexpr bool kRetainPostOutput = Config::kRetainPostOutput;

  const int irow = blockIdx.x;
  const int idx = threadIdx.x;
  const int ilane = idx % 32;
  const int iwarp = idx / 32;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  __shared__ float smem_partial[kProjRows + 1][kWarpsPerBlock];
  __shared__ float smem_pre_gates[kHCMult];
  __shared__ float smem_norm_partial[kWarpsPerBlock];
  __shared__ float smem_rms_inv;

  // Stage 1: Fused post + projection/sqsum accumulation.
  vec_t<__nv_bfloat16, kElementsPerThread> rPostCache[kChunksPerRow][kHCMult];
  float acc_dot[kProjRows] = {};
  float acc_sqsum = 0.f;
  const auto gates = load<float, kHCMult>(H_post_in_ptr + irow * kHCMult);

#pragma unroll
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    const auto rXa =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(Config::row_ptr(xa_ptr, irow, icol)));
#pragma unroll
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      const auto rRes = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          Config::channel_ptr(residual_ptr, irow, ichannel, icol)));
      vec_t<float, kElementsPerThread> rPost;
      auto* post_pairs = reinterpret_cast<float2*>(&rPost[0]);
      const auto* xa_pairs = reinterpret_cast<const float2*>(&rXa[0]);
      const auto* res_pairs = reinterpret_cast<const float2*>(&rRes[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
        post_pairs[elem] = ihc_fma2(make_float2(gates[ichannel], gates[ichannel]), xa_pairs[elem],
                                    res_pairs[elem]);
      }
      const auto rPostBf16 = to<__nv_bfloat16>(rPost);
      if constexpr (kRetainPostOutput) {
        rPostCache[ichunk][ichannel] = rPostBf16;
      }
      store(Config::channel_ptr(y_ptr, irow, ichannel, icol), rPostBf16);
      rPost = to<float>(rPostBf16);

#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) {
        acc_sqsum += rPost[elem] * rPost[elem];
      }
      if constexpr (kUsePairFma) {
#pragma unroll
        for (int iproj = 0; iproj < kProjRows; iproj += 2) {
          const auto w0 =
              ihc_load_weight8<kWeightsAligned32>(Config::weight_ptr(w_ptr, iproj, ichannel, icol));
          const auto w1 = ihc_load_weight8<kWeightsAligned32>(
              Config::weight_ptr(w_ptr, iproj + 1, ichannel, icol));
          auto acc = make_float2(acc_dot[iproj], acc_dot[iproj + 1]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc = ihc_fma2(make_float2(rPost[elem], rPost[elem]), make_float2(w0[elem], w1[elem]),
                           acc);
          }
          acc_dot[iproj] = acc.x;
          acc_dot[iproj + 1] = acc.y;
        }
      } else {
#pragma unroll
        for (int iproj = 0; iproj < kProjRows; ++iproj) {
          const auto rW =
              ihc_load_weight8<kWeightsAligned32>(Config::weight_ptr(w_ptr, iproj, ichannel, icol));
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc_dot[iproj] += rPost[elem] * rW[elem];
          }
        }
      }
    }
  }

  // Stage 2: CTA gate reduction.
#pragma unroll
  for (int iproj = 0; iproj < kProjRows; ++iproj) {
    const float warp_sum = warp_reduce_sum_xor(acc_dot[iproj]);
    if (ilane == 0) {
      smem_partial[iproj][iwarp] = warp_sum;
    }
  }
  const float sq_warp_sum = warp_reduce_sum_xor(acc_sqsum);
  if (ilane == 0) {
    smem_partial[kProjRows][iwarp] = sq_warp_sum;
  }
  __syncthreads();

  if (idx < kHCMult) {
    float pre = 0.f;
    float post = 0.f;
    float total = 0.f;
#pragma unroll
    for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
      pre += smem_partial[idx][iw];
      post += smem_partial[idx + kHCMult][iw];
      total += smem_partial[kProjRows][iw];
    }
    const float inv_rms = rsqrtf_ftz(total * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem_pre_gates[idx] = sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[idx]) + hc_eps;
    H_post_out_ptr[irow * kHCMult + idx] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[idx + kHCMult]) +
        hc_eps;
  }
  __syncthreads();

  // Stage 3: Mix epilogue & optional RMSNorm.
  using SavedOutput = std::conditional_t<kFuseRmsNorm && kCastBfloatForNorm, __nv_bfloat16, float>;
  vec_t<SavedOutput, kElementsPerThread> saved[kChunksPerRow];
  float output_sqsum = 0.f;

#pragma unroll
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    vec_t<float, kElementsPerThread> rOut;
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      rOut[elem] = 0.f;
    }
    auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
#pragma unroll
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      vec_t<__nv_bfloat16, kElementsPerThread> values;
      if constexpr (kRetainPostOutput) {
        values = rPostCache[ichunk][ichannel];
      } else {
        values = load<__nv_bfloat16, kElementsPerThread>(
            Config::channel_ptr(y_ptr, irow, ichannel, icol));
      }
      const auto rIn = to<float>(values);
      const auto* in_pairs = reinterpret_cast<const float2*>(&rIn[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
        out_pairs[elem] = ihc_fma2(make_float2(smem_pre_gates[ichannel], smem_pre_gates[ichannel]),
                                   in_pairs[elem], out_pairs[elem]);
      }
    }
    if constexpr (kFuseRmsNorm) {
      if constexpr (kCastBfloatForNorm) {
        saved[ichunk] = to<__nv_bfloat16>(rOut);
        rOut = to<float>(saved[ichunk]);
      } else {
        saved[ichunk] = rOut;
      }
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) {
        output_sqsum += rOut[elem] * rOut[elem];
      }
    } else {
      store(Config::row_ptr(z_ptr, irow, icol), to<__nv_bfloat16>(rOut));
    }
  }

  if constexpr (kFuseRmsNorm) {
    const float norm_warp_sum = warp_reduce_sum_xor(output_sqsum);
    if (ilane == 0) {
      smem_norm_partial[iwarp] = norm_warp_sum;
    }
    __syncthreads();

    if (idx == 0) {
      float total = 0.f;
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        total += smem_norm_partial[iw];
      }
      smem_rms_inv = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    __syncthreads();

#pragma unroll
    for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
      const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
      const auto rms_weights =
          to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + icol));
      auto rOut = to<float>(saved[ichunk]);
      auto* out_pairs = reinterpret_cast<float2*>(&rOut[0]);
      const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
      for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
        out_pairs[elem] = ihc_mul2(
            ihc_mul2(out_pairs[elem], make_float2(smem_rms_inv, smem_rms_inv)), weight_pairs[elem]);
      }
      store(Config::row_ptr(z_ptr, irow, icol), to<__nv_bfloat16>(rOut));
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__device__ __forceinline__ void ihc_post_pre_rows_device(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, float norm_eps,
    float hc_eps, float magnitude, const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kHCMult = Config::kHCMult;
  constexpr int kProjRows = Config::kProjRows;
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kRowsPerBlock = Config::kRowsPerBlock;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr int kEpilogueThreadsPerRow = Config::kEpilogueThreadsPerRow;
  constexpr int kElementsPerThread = Config::kElementsPerThread;
  constexpr int kWarpsPerBlock = Config::kWarpsPerBlock;
  constexpr int kChunksPerRow = Config::kChunksPerRow;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kWeightsAligned32 = Config::kWeightsAligned32;
  constexpr bool kSharedPost = Config::kSharedPost;
  constexpr bool kSm90RowsMode = Config::kSm90RowsMode;
  constexpr bool kSm90SingleRow = Config::kSm90SingleRow;
  constexpr bool kFullBlock = Config::kFullBlock;

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int row_base = blockIdx.x * kRowsPerBlock;
  const int valid_rows = kFullBlock ? 1 : min(kRowsPerBlock, num_batch - row_base);
  const int idx = threadIdx.x;
  const int iwarp = idx / 32;
  const int ilane = idx % 32;

  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(16) float smem_pre_gates[kRowsPerBlock][kHCMult];
  __shared__ float smem_norm_partial[kRowsPerBlock * (kEpilogueThreadsPerRow / 32)];
  extern __shared__ __align__(16) __nv_bfloat16 shm_post[];

  // Stage 1: Fused post + projection/sqsum accumulation across rows.
  float acc_dot[kRowsPerBlock][kProjRows];
  float acc_sqsum[kRowsPerBlock];
#pragma unroll
  for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
    acc_sqsum[irow_local] = 0.f;
#pragma unroll
    for (int iproj = 0; iproj < kProjRows; ++iproj) {
      acc_dot[irow_local][iproj] = 0.f;
    }
  }

#pragma unroll 1
  for (int ichunk = 0; ichunk < kChunksPerRow; ++ichunk) {
    const int icol = (ichunk * kThreadsPerBlock + idx) * kElementsPerThread;
    vec_t<__nv_bfloat16, kElementsPerThread> rXa[kRowsPerBlock];
#pragma unroll
    for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
      if (irow_local < valid_rows) {
        rXa[irow_local] = load<__nv_bfloat16, kElementsPerThread>(
            Config::row_ptr(xa_ptr, row_base + irow_local, icol));
      }
    }
#pragma unroll(kSm90SingleRow ? kHCMult : 1)
    for (int ichannel = 0; ichannel < kHCMult; ++ichannel) {
      vec_t<float, kElementsPerThread> rY[kRowsPerBlock];
#pragma unroll
      for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
        if (irow_local < valid_rows) {
          const int irow = row_base + irow_local;
          const auto xa = to<float>(rXa[irow_local]);
          const auto res = to<float>(load<__nv_bfloat16, kElementsPerThread>(
              Config::channel_ptr(residual_ptr, irow, ichannel, icol)));
          const float gate = H_post_in_ptr[irow * kHCMult + ichannel];
          const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
          const auto* res_pairs = reinterpret_cast<const float2*>(&res[0]);
          auto* y_pairs = reinterpret_cast<float2*>(&rY[irow_local][0]);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
            y_pairs[elem] = ihc_fma2(make_float2(gate, gate), xa_pairs[elem], res_pairs[elem]);
          }
          const auto rPostBf16 = to<__nv_bfloat16>(rY[irow_local]);
          store(Config::channel_ptr(y_ptr, irow, ichannel, icol), rPostBf16);
          if constexpr (kSharedPost) {
            store(Config::channel_ptr(shm_post, irow_local, ichannel, icol), rPostBf16);
          }
          rY[irow_local] = to<float>(rPostBf16);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc_sqsum[irow_local] += rY[irow_local][elem] * rY[irow_local][elem];
          }
        }
      }
#pragma unroll
      for (int iproj = 0; iproj < kProjRows; iproj += 2) {
        vec_t<float, kElementsPerThread> w0;
        vec_t<float, kElementsPerThread> w1;
        const float* p0 = Config::weight_ptr(w_ptr, iproj, ichannel, icol);
        const float* p1 = Config::weight_ptr(w_ptr, iproj + 1, ichannel, icol);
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
        for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
          if (irow_local < valid_rows) {
            ihc_dot_pair<kElementsPerThread>(
                acc_dot[irow_local][iproj], acc_dot[irow_local][iproj + 1], rY[irow_local], w0, w1);
          }
        }
      }
    }
  }

  // Stage 2: CTA gate reduction.
#pragma unroll
  for (int irow_local = 0; irow_local < kRowsPerBlock; ++irow_local) {
#pragma unroll
    for (int iproj = 0; iproj < kProjRows; ++iproj) {
      const float warp_sum = warp_reduce_sum_xor(acc_dot[irow_local][iproj]);
      if (ilane == 0) {
        smem_partial[irow_local][iproj][iwarp] = warp_sum;
      }
    }
    const float sq_warp_sum = warp_reduce_sum_xor(acc_sqsum[irow_local]);
    if (ilane == 0) {
      smem_partial[irow_local][kProjRows][iwarp] = sq_warp_sum;
    }
  }
  __syncthreads();

  if constexpr (!kSm90RowsMode) {
    for (int i = idx; i < kRowsPerBlock * (kProjRows + 1); i += kThreadsPerBlock) {
      const int irow_local = i / (kProjRows + 1);
      const int iproj = i % (kProjRows + 1);
      float total = 0.f;
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        total += smem_partial[irow_local][iproj][iw];
      }
      smem_partial[irow_local][iproj][0] = total;
    }
    __syncthreads();
  }

  for (int i = idx; i < valid_rows * kHCMult; i += kThreadsPerBlock) {
    const int irow_local = i / kHCMult;
    const int ichannel = i % kHCMult;
    float pre = 0.f;
    float post = 0.f;
    float sq = 0.f;
    if constexpr (kSm90RowsMode) {
#pragma unroll
      for (int iw = 0; iw < kWarpsPerBlock; ++iw) {
        pre += smem_partial[irow_local][ichannel][iw];
        post += smem_partial[irow_local][kHCMult + ichannel][iw];
        sq += smem_partial[irow_local][kProjRows][iw];
      }
    } else {
      pre = smem_partial[irow_local][ichannel][0];
      post = smem_partial[irow_local][kHCMult + ichannel][0];
      sq = smem_partial[irow_local][kProjRows][0];
    }
    const float inv_rms = rsqrtf_ftz(sq * (1.f / (kHCMult * kHiddenDim)) + norm_eps);
    smem_pre_gates[irow_local][ichannel] =
        sigmoid(hc_scale_ptr[0] * (pre * inv_rms) + hc_base_ptr[ichannel]) + hc_eps;
    H_post_out_ptr[(row_base + irow_local) * kHCMult + ichannel] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv_rms) + hc_base_ptr[kHCMult + ichannel]) +
        hc_eps;
  }
  __syncthreads();

  // Stage 3: Mix epilogue & optional RMSNorm.
  ihc_mix_epilogue<Config>(z_ptr, kSharedPost ? shm_post : y_ptr, &smem_pre_gates[0][0], row_base,
                           kSharedPost ? 0 : row_base, valid_rows, rms_weight_ptr, rms_eps,
                           smem_norm_partial);

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                             const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                             const float* H_post_in_ptr, const float* w_ptr,
                             const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                             float norm_eps, float hc_eps, float magnitude,
                             const __nv_bfloat16* rms_weight_ptr = nullptr, float rms_eps = 0.f) {
  ihc_post_pre_rows_device<Config>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                   H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                   norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_cluster_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                     float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                     const float* w_ptr, const float* hc_scale_ptr,
                                     const float* hc_base_ptr, int num_batch, float norm_eps,
                                     float hc_eps, float magnitude,
                                     const __nv_bfloat16* rms_weight_ptr = nullptr,
                                     float rms_eps = 0.f) {
  (void)num_batch;
  ihc_post_pre_cluster_device<Config>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                      H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, norm_eps,
                                      hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_retained_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                      float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                      const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                      const float* w_ptr, const float* hc_scale_ptr,
                                      const float* hc_base_ptr, int num_batch, float norm_eps,
                                      float hc_eps, float magnitude,
                                      const __nv_bfloat16* rms_weight_ptr = nullptr,
                                      float rms_eps = 0.f) {
  (void)num_batch;
  ihc_post_pre_single_row_device<Config>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                         H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, norm_eps,
                                         hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

}  // namespace kernels

// ============================================================================
// Host Launch Helpers & Shared Dispatch
// ============================================================================

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
inline cudaError_t launch_post_pre_generic(int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr,
                                           __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                           const __nv_bfloat16* xa_ptr,
                                           const __nv_bfloat16* residual_ptr,
                                           const float* H_post_in_ptr, const float* w_ptr,
                                           const float* hc_scale_ptr, const float* hc_base_ptr,
                                           float norm_eps, float hc_eps, float magnitude,
                                           const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  if (num_batch == 0) {
    return cudaSuccess;
  }
  constexpr int kThreads = kHiddenDim == 3072 ? 192 : 256;
  // Cluster and specialized single-row kernels vectorize the four input gates.
  const bool post_gates_aligned =
      reinterpret_cast<uintptr_t>(H_post_in_ptr) % (kPostPreHCMult * sizeof(float)) == 0;
  const int rows2_batch_min = 2 * get_sm_count() + 1;
  const bool weights_aligned32 = (reinterpret_cast<uintptr_t>(w_ptr) & 31) == 0;

  cudaLaunchConfig_t launch_cfg{};
  launch_cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  launch_cfg.attrs = attrs;
  if constexpr (kUsePDL) {
    attrs[launch_cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[launch_cfg.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
  }

  if constexpr (kHiddenDim == 6144) {
    if (num_batch < kPostPre6144NonClusterBatchMin && post_gates_aligned) {
      using Config = PostPreClusterConfig<kHiddenDim, ihc_post_pre_cluster_size(kHiddenDim),
                                          kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>;
      launch_cfg.gridDim = dim3(num_batch * Config::kClusterX);
      launch_cfg.blockDim = dim3(Config::kThreadsPerBlock);
      auto& cattr = attrs[launch_cfg.numAttrs++];
      cattr.id = cudaLaunchAttributeClusterDimension;
      cattr.val.clusterDim = {Config::kClusterX, 1, 1};
      return cudaLaunchKernelEx(&launch_cfg, kernels::fuse_ihc_post_pre_cluster_kernel<Config>,
                                y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr,
                                w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
                                magnitude, rms_weight_ptr, rms_eps);
    }
    if (num_batch < rows2_batch_min && post_gates_aligned) {
      constexpr int kRetainedThreads = kHiddenDim / kPostPreElementsPerThread;
      launch_cfg.gridDim = dim3(num_batch);
      launch_cfg.blockDim = dim3(kRetainedThreads);
      auto launch = [&](auto aligned32_tag) {
        constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
        using Config = PostPreSingleRowConfig<kHiddenDim, kRetainedThreads, kFuseRmsNorm,
                                              kCastBfloatForNorm, kUsePDL, kWeightsAligned32>;
        return cudaLaunchKernelEx(&launch_cfg, kernels::fuse_ihc_post_pre_retained_kernel<Config>,
                                  y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr,
                                  w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
                                  magnitude, rms_weight_ptr, rms_eps);
      };
      return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
    }
    constexpr int kRowsPerBlock = 2;
    constexpr int kRowsThreads = 384;
    launch_cfg.gridDim = dim3((num_batch + kRowsPerBlock - 1) / kRowsPerBlock);
    launch_cfg.blockDim = dim3(kRowsThreads);
    auto launch = [&](auto aligned32_tag) {
      constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
      using Config =
          PostPreRowsConfig<kHiddenDim, kRowsPerBlock, kRowsThreads, kRowsThreads, kFuseRmsNorm,
                            kCastBfloatForNorm, kUsePDL, kWeightsAligned32>;
      return cudaLaunchKernelEx(&launch_cfg, kernels::fuse_ihc_post_pre_kernel<Config>, y_ptr,
                                z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr,
                                hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude,
                                rms_weight_ptr, rms_eps);
    };
    return weights_aligned32 ? launch(std::true_type{}) : launch(std::false_type{});
  } else {
    static_assert(kHiddenDim == 4096 || kHiddenDim == 3072, "supported hidden dimensions");
    if (num_batch <= 128 && post_gates_aligned) {
      using Config = PostPreClusterConfig<kHiddenDim, ihc_post_pre_cluster_size(kHiddenDim),
                                          kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>;
      launch_cfg.gridDim = dim3(num_batch * Config::kClusterX);
      launch_cfg.blockDim = dim3(Config::kThreadsPerBlock);
      auto& cattr = attrs[launch_cfg.numAttrs++];
      cattr.id = cudaLaunchAttributeClusterDimension;
      cattr.val.clusterDim = {Config::kClusterX, 1, 1};
      return cudaLaunchKernelEx(&launch_cfg, kernels::fuse_ihc_post_pre_cluster_kernel<Config>,
                                y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr,
                                w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
                                magnitude, rms_weight_ptr, rms_eps);
    }
    const int rows = num_batch >= rows2_batch_min ? 2 : 1;
    launch_cfg.gridDim = dim3((num_batch + rows - 1) / rows);
    launch_cfg.blockDim = dim3(kThreads);
    auto launch_rows = [&](auto rows_tag, auto aligned32_tag) {
      constexpr int kRows = decltype(rows_tag)::value;
      constexpr bool kWeightsAligned32 = decltype(aligned32_tag)::value;
      using Config = PostPreRowsConfig<kHiddenDim, kRows, kThreads, kThreads, kFuseRmsNorm,
                                       kCastBfloatForNorm, kUsePDL, kWeightsAligned32>;
      return cudaLaunchKernelEx(&launch_cfg, kernels::fuse_ihc_post_pre_kernel<Config>, y_ptr,
                                z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr,
                                hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude,
                                rms_weight_ptr, rms_eps);
    };
    if (rows == 2) {
      if constexpr (kHiddenDim == 4096) {
        return launch_rows(std::integral_constant<int, 2>{}, std::false_type{});
      } else {
        return weights_aligned32 ? launch_rows(std::integral_constant<int, 2>{}, std::true_type{})
                                 : launch_rows(std::integral_constant<int, 2>{}, std::false_type{});
      }
    }
    if constexpr (kHiddenDim == 4096) {
      return launch_rows(std::integral_constant<int, 1>{}, std::false_type{});
    } else {
      return weights_aligned32 ? launch_rows(std::integral_constant<int, 1>{}, std::true_type{})
                               : launch_rows(std::integral_constant<int, 1>{}, std::false_type{});
    }
  }
}

// Per-architecture launcher implemented in sm90/post_pre.cu, sm100/post_pre.cu, sm120/post_pre.cu.
template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
cudaError_t launch_post_pre_arch(int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr,
                                 __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                 const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                 const float* H_post_in_ptr, const float* w_ptr,
                                 const float* hc_scale_ptr, const float* hc_base_ptr,
                                 float norm_eps, float hc_eps, float magnitude,
                                 const __nv_bfloat16* rms_weight_ptr, float rms_eps);

inline cudaError_t dispatch_fuse_ihc_post_pre(
    __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr, const float* w_ptr,
    const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch, int hc_mult, int hidden_dim,
    float norm_eps, float hc_eps, float magnitude, cudaStream_t stream,
    const __nv_bfloat16* rms_weight_ptr, float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != kPostPreHCMult) {
    return cudaErrorInvalidValue;
  }
  auto by_pdl = [&](auto hidden_tag, auto fuse_norm_tag, auto cast_bf_tag, auto pdl_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    constexpr bool kFuseRmsNorm = decltype(fuse_norm_tag)::value;
    constexpr bool kCastBfloatForNorm = decltype(cast_bf_tag)::value;
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    return launch_post_pre_arch<kHidden, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>(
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
