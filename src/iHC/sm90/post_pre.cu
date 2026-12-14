// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cstdint>

#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {

namespace kernels {

enum class PostPrePath { kRows, kRetained, kCluster, kReloadPostOutput, kSharedPostOutput };

// Leave Retained's minimum CTA count unspecified. The two-CTA bound makes ptxas
// increase register use and spill even though the default allocation fits two CTAs.
template <int kHiddenDim, int kThreadsPerBlock, PostPrePath kPath, int kRowsPerBlock,
          int kClusterBlocks, int kMinBlocksPerSm, bool kUsePDL, bool kFuseRmsNorm,
          bool kCastBfloatForNorm, int kEpilogueThreadsPerRow = kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock, kMinBlocksPerSm)
    fuse_ihc_post_pre_sm90_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                  const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                  const float* H_post_in_ptr, const float* w_ptr,
                                  const float* hc_scale_ptr, const float* hc_base_ptr,
                                  int num_batch, float norm_eps, float hc_eps, float magnitude,
                                  const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  if constexpr (kPath == PostPrePath::kCluster) {
    ihc_post_pre_cluster_device<kHiddenDim, kClusterBlocks, kFuseRmsNorm, kCastBfloatForNorm,
                                kUsePDL>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                         H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, norm_eps,
                                         hc_eps, magnitude, rms_weight_ptr, rms_eps);
  } else if constexpr (kPath == PostPrePath::kRetained || kPath == PostPrePath::kReloadPostOutput) {
    constexpr bool kRetainPostOutput = kPath == PostPrePath::kRetained;
    ihc_post_pre_single_row_device<kHiddenDim, kThreadsPerBlock, kFuseRmsNorm, kCastBfloatForNorm,
                                   kUsePDL, false, false, kRetainPostOutput>(
        y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
        hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  } else {
    constexpr bool kSharedPost = kPath == PostPrePath::kSharedPostOutput;
    ihc_post_pre_rows_device<kHiddenDim, kRowsPerBlock, kThreadsPerBlock, kEpilogueThreadsPerRow,
                             kFuseRmsNorm, kCastBfloatForNorm, kUsePDL, false, kSharedPost, true>(
        y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
        hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  }
}

}  // namespace kernels

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
struct Sm90PostPreLauncher {
  int num_batch;
  cudaStream_t stream;
  __nv_bfloat16* y_ptr;
  __nv_bfloat16* z_ptr;
  float* H_post_out_ptr;
  const __nv_bfloat16* xa_ptr;
  const __nv_bfloat16* residual_ptr;
  const float* H_post_in_ptr;
  const float* w_ptr;
  const float* hc_scale_ptr;
  const float* hc_base_ptr;
  float norm_eps;
  float hc_eps;
  float magnitude;
  const __nv_bfloat16* rms_weight_ptr;
  float rms_eps;

  // Zero leaves the minimum blocks per SM unspecified for ptxas.
  template <int kBlockThreads, kernels::PostPrePath kPath = kernels::PostPrePath::kRows,
            int kRowsPerBlock = 1, int kClusterBlocks = 1, int kMinBlocksPerSm = 0,
            int kEpilogueThreads = kBlockThreads>
  cudaError_t launch() const {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(((num_batch + kRowsPerBlock - 1) / kRowsPerBlock) * kClusterBlocks);
    config.blockDim = dim3(kBlockThreads);
    config.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    config.attrs = attrs;
    if constexpr (kUsePDL) {
      attrs[config.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[config.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
    }
    if constexpr (kClusterBlocks > 1) {
      auto& attr = attrs[config.numAttrs++];
      attr.id = cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim.x = kClusterBlocks;
      attr.val.clusterDim.y = 1;
      attr.val.clusterDim.z = 1;
    }
    auto kernel =
        kernels::fuse_ihc_post_pre_sm90_kernel<kHiddenDim, kBlockThreads, kPath, kRowsPerBlock,
                                               kClusterBlocks, kMinBlocksPerSm, kUsePDL,
                                               kFuseRmsNorm, kCastBfloatForNorm, kEpilogueThreads>;
    if constexpr (kPath == kernels::PostPrePath::kSharedPostOutput) {
      constexpr size_t kShared = kRowsPerBlock * 4 * kHiddenDim * sizeof(__nv_bfloat16);
      const cudaError_t setup =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared);
      if (setup != cudaSuccess) return setup;
      config.dynamicSmemBytes = kShared;
    }
    return cudaLaunchKernelEx(&config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                              H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
                              hc_eps, magnitude, rms_weight_ptr, rms_eps);
  }
};

struct LaunchPostPreSm90 {
  template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
  cudaError_t operator()(int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr,
                         __nv_bfloat16* z_ptr, float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                         const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                         const float* w_ptr, const float* hc_scale_ptr, const float* hc_base_ptr,
                         float norm_eps, float hc_eps, float magnitude,
                         const __nv_bfloat16* rms_weight_ptr, float rms_eps) const {
    if (num_batch == 0) {
      return cudaSuccess;
    }
    using kernels::PostPrePath;
    constexpr int kThreads = kHiddenDim == 3072 ? 192 : 256;
    // Cluster and specialized single-row kernels vectorize the four input gates.
    const bool post_gates_aligned =
        reinterpret_cast<uintptr_t>(H_post_in_ptr) % (4 * sizeof(float)) == 0;
    const Sm90PostPreLauncher<kHiddenDim, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL> launcher{
        num_batch,    stream,        y_ptr,          z_ptr,        H_post_out_ptr, xa_ptr,
        residual_ptr, H_post_in_ptr, w_ptr,          hc_scale_ptr, hc_base_ptr,    norm_eps,
        hc_eps,       magnitude,     rms_weight_ptr, rms_eps};

    if (!post_gates_aligned) {
      return launcher.template launch<kThreads>();
    }
    const int sm_count = get_sm_count();
    constexpr int kHiddenThreads = kHiddenDim / kPostPreElementsPerThread;
    const int waves = 1 + (num_batch - 1) / sm_count;
    if constexpr (kHiddenDim == 3072) {
      if (waves == 4 || (waves == 5 && 16 * int64_t(num_batch) <= 65 * sm_count)) {
        return launcher.template launch<kHiddenThreads, PostPrePath::kSharedPostOutput, 2, 1, 2,
                                        kHiddenThreads / 2>();
      }
      if ((waves == 6 && 2 * int64_t(num_batch) <= 11 * sm_count) || waves == 8 || waves == 16 ||
          num_batch >= 3072) {
        return launcher.template launch<128, PostPrePath::kSharedPostOutput, 2, 1, 3, 64>();
      }
    } else if constexpr (kHiddenDim == 4096) {
      if (num_batch >= 3 * sm_count && waves <= 4) {
        return launcher.template launch<kThreads, PostPrePath::kSharedPostOutput, 2, 1, 2, 128>();
      }
    } else if (waves == 4 &&
               ((kFuseRmsNorm && !kCastBfloatForNorm) || 8 * num_batch >= 31 * sm_count)) {
      return launcher.template launch<kThreads, PostPrePath::kSharedPostOutput, 2, 1, 2, 128>();
    }
    if constexpr (kHiddenDim != 3072) {
      // Split the hidden dimension across CTAs when there are few tokens to schedule.
      const int cluster_limit = kHiddenDim == 6144 ? 3 * sm_count / 5 : sm_count / 2;
      if (num_batch <= cluster_limit) {
        constexpr int kClusterBlocks = kHiddenDim == 6144 ? 8 : 4;
        constexpr int kClusterThreads = kHiddenThreads / kClusterBlocks;
        return launcher
            .template launch<kClusterThreads, PostPrePath::kCluster, 1, kClusterBlocks>();
      }
    }
    if (num_batch <= sm_count) {
      return launcher.template launch<kHiddenThreads, PostPrePath::kRetained>();
    }
    if (waves <= 2) {
      constexpr int kMinBlocks = kHiddenDim == 6144 ? 0 : 1;
      return launcher.template launch<kHiddenThreads, PostPrePath::kRows, 2, 1, kMinBlocks>();
    }
    if constexpr (kHiddenDim == 6144) {
      if (waves <= 4) {
        return launcher.template launch<kThreads>();
      }
      if (waves == 5) {
        if constexpr (kFuseRmsNorm) {
          return launcher.template launch<96>();
        } else {
          return launcher.template launch<kThreads, PostPrePath::kRows, 2>();
        }
      }
      return launcher.template launch<kHiddenThreads / 2, PostPrePath::kRows, 1, 1, 2>();
    } else if constexpr (kHiddenDim == 4096) {
      if (waves <= 3) {
        return launcher.template launch<kThreads>();
      }
      if (waves == 5 && kFuseRmsNorm && kCastBfloatForNorm) {
        return launcher.template launch<kThreads, PostPrePath::kRows, 2>();
      }
      return launcher.template launch<kHiddenThreads / 2, PostPrePath::kRetained>();
    } else {
      static_assert(kHiddenDim == 3072);
      if (waves <= 4 || (kFuseRmsNorm && waves >= 11 && waves <= 13)) {
        return launcher.template launch<kHiddenThreads, PostPrePath::kRows, 2, 1, 2>();
      }
      if ((waves <= 6 && 2 * num_batch <= (2 * waves - 1) * sm_count) || waves == 7) {
        // Reread y with fewer registers so more CTAs can be resident.
        return launcher.template launch<128, PostPrePath::kReloadPostOutput>();
      }
      if (waves <= 5) {
        return launcher.template launch<kThreads>();
      }
      if (waves == 9) {
        return launcher.template launch<kHiddenThreads>();
      }
      return launcher.template launch<kHiddenThreads / 2, PostPrePath::kRetained>();
    }
  }
};

cudaError_t fuse_ihc_post_pre_async(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                    float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                    const float* w_ptr, const float* hc_scale_ptr,
                                    const float* hc_base_ptr, int num_batch, int hc_mult,
                                    int hidden_dim, float norm_eps, float hc_eps, float magnitude,
                                    cudaStream_t stream, const __nv_bfloat16* rms_weight_ptr,
                                    float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  return dispatch_fuse_ihc_post_pre(LaunchPostPreSm90{}, y_ptr, z_ptr, H_post_out_ptr, xa_ptr,
                                    residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                    num_batch, hc_mult, hidden_dim, norm_eps, hc_eps, magnitude,
                                    stream, rms_weight_ptr, rms_eps, cast_bfloat_for_norm, use_pdl);
}

}  // namespace iHC
}  // namespace hpc
