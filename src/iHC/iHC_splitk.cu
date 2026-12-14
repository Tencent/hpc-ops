// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {
namespace splitk {

// Partial slot per (token, split): [sqrsum, mix...].
template <int kHCMult, bool kHasPost>
struct PartialSlot {
  static constexpr int kProjRows = kHasPost ? 2 * kHCMult : kHCMult;
  static constexpr int kStride = 1 + kProjRows;
};

// One CTA per (token, K chunk); keep the projection in FP32 for gate accuracy.
template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, int kBlockK,
          bool kUsePDL = false, bool kHasPost = true>
__global__ void __launch_bounds__(kThreadsPerBlock)
    ihc_pre_or_head_stage1_splitk_kernel(float* partial_ptr, const __nv_bfloat16* x_ptr,
                                         const float* w_ptr, int num_batch) {
  constexpr int kProjRows = PartialSlot<kHCMult, kHasPost>::kProjRows;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
  constexpr int kStride = PartialSlot<kHCMult, kHasPost>::kStride;
  constexpr int kNumSplits = (kHCDim + kBlockK - 1) / kBlockK;
  constexpr int kPerIter = kThreadsPerBlock * kElementsPerThread;

  static_assert(kBlockK % kPerIter == 0, "kBlockK must be a multiple of the per-iteration span");
  static_assert(kHCDim % kBlockK == 0, "kBlockK must divide hc_mult * hidden_dim");
  static_assert(kThreadsPerBlock % kWarpSize == 0, "block must be whole warps");
  static_assert(kElementsPerThread % 2 == 0, "need pairs for float2 accumulation");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int token_idx = blockIdx.x;
  const int split_idx = blockIdx.y;
  if (token_idx >= num_batch) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;
  const int split_start = split_idx * kBlockK;

  float acc_sqsum = 0.f;
  float acc_dot[kProjRows];
#pragma unroll
  for (int proj = 0; proj < kProjRows; ++proj) {
    acc_dot[proj] = 0.f;
  }

  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(token_idx) * kHCDim;

#pragma unroll
  for (int iter = 0; iter < kBlockK / kPerIter; ++iter) {
    const int flat = split_start + iter * kPerIter + tid * kElementsPerThread;

    auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row + flat));
    const auto* input_pairs = reinterpret_cast<const float2*>(&reg_x[0]);

#pragma unroll
    for (int pair = 0; pair < kElementsPerThread / 2; ++pair) {
      acc_sqsum += input_pairs[pair].x * input_pairs[pair].x;
      acc_sqsum += input_pairs[pair].y * input_pairs[pair].y;
    }

#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      constexpr int kHalf = kElementsPerThread / 2;
      const float* w_row_ptr = w_ptr + proj * kHCDim + flat;
      vec_t<float, kElementsPerThread> reg_w;
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[0]) = load<float, kHalf>(w_row_ptr);
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[kHalf]) =
          load<float, kHalf>(w_row_ptr + kHalf);

      const auto* weight_pairs = reinterpret_cast<const float2*>(&reg_w[0]);
#pragma unroll
      for (int pair = 0; pair < kElementsPerThread / 2; ++pair) {
        acc_dot[proj] += input_pairs[pair].x * weight_pairs[pair].x;
        acc_dot[proj] += input_pairs[pair].y * weight_pairs[pair].y;
      }
    }
  }

  __shared__ float smem[kProjRows + 1][kWarpsPerBlock];
#pragma unroll
  for (int proj = 0; proj < kProjRows; ++proj) {
    const float warp_dot = warp_reduce_sum_xor(acc_dot[proj]);
    if (lane == 0) {
      smem[proj][warp] = warp_dot;
    }
  }
  const float warp_sqsum = warp_reduce_sum_xor(acc_sqsum);
  if (lane == 0) {
    smem[kProjRows][warp] = warp_sqsum;
  }
  __syncthreads();

  float* slot = partial_ptr + (static_cast<int64_t>(token_idx) * kNumSplits + split_idx) * kStride;
  if (tid < kProjRows + 1) {
    float sum = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      sum += smem[tid][warp_idx];
    }
    // Slot is [sqrsum, mix...]; smem holds [mix..., sqrsum].
    const int out_idx = tid == kProjRows ? 0 : tid + 1;
    slot[out_idx] = sum;
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, int kNumSplits,
          bool kUsePDL = false, bool kFuseRmsNorm = false, bool kCastBfloatForNorm = false,
          bool kHasPost = true>
__global__ void __launch_bounds__(kThreadsPerBlock)
    ihc_pre_or_head_stage2_splitk_kernel(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                         const __nv_bfloat16* x_ptr, const float* partial_ptr,
                                         const float* hc_scale_ptr, const float* hc_base_ptr,
                                         int num_batch, float norm_eps, float hc_eps,
                                         float magnitude,
                                         const __nv_bfloat16* rms_weight_ptr = nullptr,
                                         float rms_eps = 0.f) {
  constexpr int kProjRows = PartialSlot<kHCMult, kHasPost>::kProjRows;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kStride = PartialSlot<kHCMult, kHasPost>::kStride;
  constexpr int kBlockD = kThreadsPerBlock * kElementsPerThread;
  constexpr float kInvHCDim = 1.0f / kHCDim;
  constexpr float kInvHiddenDim = 1.0f / kHiddenDim;
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;

  static_assert(!kFuseRmsNorm || kBlockD == kHiddenDim,
                "the RMSNorm fold needs the whole row in one block, so a folded launch must "
                "size the block as kHiddenDim / kElementsPerThread");

  static_assert(kHiddenDim % kBlockD == 0,
                "kThreadsPerBlock * kElementsPerThread must divide kHiddenDim");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int token_idx = blockIdx.x;
  if (token_idx >= num_batch) {
    return;
  }

  __shared__ float smem_reduced[kProjRows + 1];
  __shared__ float smem_H_pre[kHCMult];

  const int tid = threadIdx.x;
  const float* slots = partial_ptr + static_cast<int64_t>(token_idx) * kNumSplits * kStride;
  if (tid < kProjRows + 1) {
    float sum = 0.f;
    for (int split_idx = 0; split_idx < kNumSplits; ++split_idx) {
      sum += slots[split_idx * kStride + tid];
    }
    smem_reduced[tid] = sum;
  }
  __syncthreads();

  const float rms_scale = rsqrtf_ftz(smem_reduced[0] * kInvHCDim + norm_eps);
  if (tid < kHCMult) {
    const int channel = tid;
    const float mixes_pre = smem_reduced[1 + channel] * rms_scale;
    smem_H_pre[channel] = sigmoid(hc_scale_ptr[0] * mixes_pre + hc_base_ptr[channel]) + hc_eps;

    if constexpr (kHasPost) {
      // Only slice 0 writes post gates to avoid duplicate stores.
      if (blockIdx.y == 0) {
        const float mixes_post = smem_reduced[1 + kHCMult + channel] * rms_scale;
        output_H_post_ptr[static_cast<int64_t>(token_idx) * kHCMult + channel] =
            magnitude * sigmoid(hc_scale_ptr[1] * mixes_post + hc_base_ptr[kHCMult + channel]) +
            hc_eps;
      }
    }
  }
  __syncthreads();

  float reg_H_pre[kHCMult];
#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    reg_H_pre[channel] = smem_H_pre[channel];
  }

  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(token_idx) * kHCDim;
  __nv_bfloat16* y_row = output_y_ptr + static_cast<int64_t>(token_idx) * kHiddenDim;
  const int col = blockIdx.y * kBlockD + tid * kElementsPerThread;

  vec_t<float, kElementsPerThread> acc;
#pragma unroll
  for (int elem = 0; elem < kElementsPerThread; ++elem) {
    acc[elem] = 0.f;
  }

#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    auto reg_x =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row + channel * kHiddenDim + col));
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      acc[elem] += reg_H_pre[channel] * reg_x[elem];
    }
  }

  if constexpr (!kFuseRmsNorm) {
    store<__nv_bfloat16, kElementsPerThread>(y_row + col, to<__nv_bfloat16>(acc));
  } else {
    // BF16 rounding before squaring matches the unfused path.
    float y_sqsum = 0.f;
    if constexpr (kCastBfloatForNorm) {
      auto acc_bf = to<__nv_bfloat16>(acc);
      acc = to<float>(acc_bf);
    }
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      y_sqsum += acc[elem] * acc[elem];
    }

    __shared__ float smem_sqsum[kWarpsPerBlock];
    const float warp_sum = warp_reduce_sum_xor(y_sqsum);
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    if (lane == 0) {
      smem_sqsum[warp] = warp_sum;
    }
    __syncthreads();

    float total = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      total += smem_sqsum[warp_idx];
    }
    const float y_scale = rsqrtf_ftz(total * kInvHiddenDim + rms_eps);

    const auto rms_weights =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
#pragma unroll
    for (int elem = 0; elem < kElementsPerThread; ++elem) {
      acc[elem] = acc[elem] * y_scale * rms_weights[elem];
    }
    store<__nv_bfloat16, kElementsPerThread>(y_row + col, to<__nv_bfloat16>(acc));
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

static constexpr int kStage1Threads = 128;
static constexpr int kStage2Threads = 256;
static constexpr int kElementsPerThread = 8;

static int pre_splitk_token_threshold(int hidden_dim, bool fuse_rms_norm) {
  constexpr float kSmPerBlockRow = 1.2f;
  constexpr float kFoldScale = 1.2f;
  constexpr int kHiddenRef = 6144;

  const int sm_count = get_sm_count();
  if (sm_count <= 0) {
    return 0;
  }
  if (hidden_dim == 3072) {
    const float fold_scale = fuse_rms_norm ? kFoldScale : 1.0f;
    return static_cast<int>(sm_count * (2.f / 3.f) * fold_scale);
  }
  const float hidden_scale = sqrtf(static_cast<float>(hidden_dim) / kHiddenRef);
  const float fold_scale = fuse_rms_norm ? kFoldScale : 1.0f;
  return static_cast<int>(sm_count * kSmPerBlockRow * hidden_scale * fold_scale);
}

static constexpr int pre_splitk_block_k(int num_batch) {
#if HPC_TARGET_ARCH == 90
  if (num_batch < 2) {
    return 1024;
  }
  if (num_batch < 48) {
    return 2048;
  }
  return 4096;
#else
  return num_batch < 48 ? 1024 : 4096;
#endif
}

static constexpr int head_splitk_block_k(int num_batch, int hidden_dim) {
#if HPC_TARGET_ARCH == 90
  (void)hidden_dim;
  if (num_batch < 2) {
    return 1024;
  }
  if (num_batch < 48) {
    return 2048;
  }
  return 4096;
#else
  if (hidden_dim == 6144) {
    if (num_batch < 16) {
      return 1024;
    }
    return num_batch < 96 ? 2048 : 4096;
  }
  if (num_batch < 48) {
    return 1024;
  }
  return num_batch < 160 ? 2048 : 4096;
#endif
}

static int head_splitk_token_threshold(int hidden_dim, bool fuse_rms_norm) {
  constexpr float kSmPerBlockRow = 0.75f;
  constexpr float kFoldScale = 0.8f;
  constexpr int kHiddenRef = 6144;

  const int sm_count = get_sm_count();
  if (sm_count <= 0) {
    return 0;
  }
  if (hidden_dim == 3072 && !fuse_rms_norm) {
    return sm_count / 3;
  }
  const float hidden_scale = static_cast<float>(hidden_dim) / kHiddenRef;
  const float fold_scale = fuse_rms_norm ? kFoldScale : 1.0f;
  return static_cast<int>(sm_count * kSmPerBlockRow * hidden_scale * fold_scale);
}

template <int kHiddenDim, int kBlockK, bool kFuseRmsNorm = false, bool kCastBfloatForNorm = false,
          bool kHasPost = true>
static cudaError_t launch_splitk(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                 const __nv_bfloat16* x_ptr, const float* w_ptr,
                                 const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                                 float norm_eps, float hc_eps, float magnitude, float* scratch_ptr,
                                 cudaStream_t stream, bool use_pdl,
                                 const __nv_bfloat16* rms_weight_ptr = nullptr,
                                 float rms_eps = 0.f) {
  if (num_batch == 0) {
    return cudaSuccess;
  }
  constexpr int kHCMult = 4;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kNumSplits = kHCDim / kBlockK;

  auto launch = [&](auto pdl_tag) {
    constexpr bool kUsePDL = decltype(pdl_tag)::value;

    auto stage1 = ihc_pre_or_head_stage1_splitk_kernel<kHCMult, kHiddenDim, kElementsPerThread,
                                                       kStage1Threads, kBlockK, kUsePDL, kHasPost>;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(num_batch, kNumSplits);
    cfg1.blockDim = dim3(kStage1Threads);
    cfg1.stream = stream;
    cudaLaunchAttribute attr1[1];
    cfg1.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr1[0].val.programmaticStreamSerializationAllowed = 1;
      cfg1.attrs = attr1;
      cfg1.numAttrs = 1;
    }
    const cudaError_t status =
        cudaLaunchKernelEx(&cfg1, stage1, scratch_ptr, x_ptr, w_ptr, num_batch);
    if (status != cudaSuccess) {
      return status;
    }

    // RMSNorm uses one CTA per token because the reduction spans the hidden row.
    constexpr int kStage2ThreadsHere = kFuseRmsNorm ? kHiddenDim / kElementsPerThread
                                       : kHiddenDim % (kStage2Threads * kElementsPerThread) == 0
                                           ? kStage2Threads
                                           : 192;
    constexpr int kBlockD = kStage2ThreadsHere * kElementsPerThread;
    constexpr int kHiddenBlocks = kHiddenDim / kBlockD;
    static_assert(kStage2ThreadsHere <= 1024, "stage2 block exceeds the CUDA limit");

    auto stage2 = ihc_pre_or_head_stage2_splitk_kernel<kHCMult, kHiddenDim, kElementsPerThread,
                                                       kStage2ThreadsHere, kNumSplits, kUsePDL,
                                                       kFuseRmsNorm, kCastBfloatForNorm, kHasPost>;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(num_batch, kHiddenBlocks);
    cfg2.blockDim = dim3(kStage2ThreadsHere);
    cfg2.stream = stream;
    cudaLaunchAttribute attr2[1];
    cfg2.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr2[0].val.programmaticStreamSerializationAllowed = 1;
      cfg2.attrs = attr2;
      cfg2.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg2, stage2, output_y_ptr, output_H_post_ptr, x_ptr,
                              const_cast<const float*>(scratch_ptr), hc_scale_ptr, hc_base_ptr,
                              num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  };

  return use_pdl ? launch(std::true_type{}) : launch(std::false_type{});
}

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kHasPost = true>
static cudaError_t launch_splitk_by_block_k(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                            const __nv_bfloat16* x_ptr, const float* w_ptr,
                                            const float* hc_scale_ptr, const float* hc_base_ptr,
                                            int num_batch, float norm_eps, float hc_eps,
                                            float magnitude, float* scratch_ptr,
                                            cudaStream_t stream, bool use_pdl,
                                            const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  auto launch = [&](auto block_k_tag) {
    return launch_splitk<kHiddenDim, decltype(block_k_tag)::value, kFuseRmsNorm, kCastBfloatForNorm,
                         kHasPost>(output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr,
                                   hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude, scratch_ptr,
                                   stream, use_pdl, rms_weight_ptr, rms_eps);
  };

  switch (kHasPost ? pre_splitk_block_k(num_batch) : head_splitk_block_k(num_batch, kHiddenDim)) {
    case 1024:
      return launch(std::integral_constant<int, 1024>{});
    case 2048:
      return launch(std::integral_constant<int, 2048>{});
    default:
      return launch(std::integral_constant<int, 4096>{});
  }
}

static bool splitk_shape_supported(int num_batch, int hc_mult, int hidden_dim, bool fuse_rms_norm) {
  if (num_batch <= 0 || hc_mult != 4) {
    return false;
  }
  // The full-row RMSNorm CTA must fit the CUDA thread limit.
  if (fuse_rms_norm && hidden_dim / kElementsPerThread > 1024) {
    return false;
  }
  return hidden_dim == 3072 || hidden_dim == 4096 || hidden_dim == 6144;
}

size_t ihc_pre_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim, bool fuse_rms_norm,
                                     DispatchMode mode) {
  if (mode == DispatchMode::kRow ||
      !splitk_shape_supported(num_batch, hc_mult, hidden_dim, fuse_rms_norm) ||
      (mode == DispatchMode::kAuto &&
       num_batch >= pre_splitk_token_threshold(hidden_dim, fuse_rms_norm))) {
    return 0;
  }
  const int num_splits = (hc_mult * hidden_dim) / pre_splitk_block_k(num_batch);
  return static_cast<size_t>(num_batch) * num_splits * (1 + 2 * hc_mult);
}

cudaError_t fuse_ihc_pre_splitk_async(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                      const __nv_bfloat16* x_ptr, const float* w_ptr,
                                      const float* hc_scale_ptr, const float* hc_base_ptr,
                                      int num_batch, int hc_mult, int hidden_dim, float norm_eps,
                                      float hc_eps, float magnitude, float* scratch_ptr,
                                      cudaStream_t stream, bool use_pdl,
                                      const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                      bool cast_bfloat_for_norm) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  auto by_hidden = [&](auto hidden_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    if (rms_weight_ptr == nullptr) {
      return launch_splitk_by_block_k<kHidden, false, false>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
    } else if (cast_bfloat_for_norm) {
      return launch_splitk_by_block_k<kHidden, true, true>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
    } else {
      return launch_splitk_by_block_k<kHidden, true, false>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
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

size_t ihc_head_splitk_scratch_floats(int num_batch, int hc_mult, int hidden_dim,
                                      bool fuse_rms_norm, DispatchMode mode) {
  if (mode == DispatchMode::kRow ||
      !splitk_shape_supported(num_batch, hc_mult, hidden_dim, fuse_rms_norm) ||
      (mode == DispatchMode::kAuto &&
       num_batch >= head_splitk_token_threshold(hidden_dim, fuse_rms_norm))) {
    return 0;
  }
  const int num_splits = (hc_mult * hidden_dim) / head_splitk_block_k(num_batch, hidden_dim);
  return static_cast<size_t>(num_batch) * num_splits * (1 + hc_mult);
}

cudaError_t fuse_ihc_head_splitk_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                       const float* w_ptr, const float* hc_scale_ptr,
                                       const float* hc_base_ptr, int num_batch, int hc_mult,
                                       int hidden_dim, float norm_eps, float hc_eps,
                                       float* scratch_ptr, cudaStream_t stream, bool use_pdl,
                                       const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                       bool cast_bfloat_for_norm) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  auto by_hidden = [&](auto hidden_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    if (rms_weight_ptr == nullptr) {
      return launch_splitk_by_block_k<kHidden, false, false, false>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
    } else if (cast_bfloat_for_norm) {
      return launch_splitk_by_block_k<kHidden, true, true, false>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
    } else {
      return launch_splitk_by_block_k<kHidden, true, false, false>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, scratch_ptr, stream, use_pdl, rms_weight_ptr, rms_eps);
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

}  // namespace splitk
}  // namespace iHC
}  // namespace hpc
