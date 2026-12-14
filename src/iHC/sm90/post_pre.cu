// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cstdint>

#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {

enum class Sm90PostPrePath { kRows, kRetained, kCluster, kReloadPostOutput, kSharedPostOutput };

template <int kHiddenDim_, int kThreadsPerBlock_, Sm90PostPrePath kPath_, int kRowsPerBlock_,
          int kClusterX_, int kMinBlocksPerSm_, bool kUsePDL_, bool kFuseRmsNorm_,
          bool kCastBfloatForNorm_, int kEpilogueThreadsPerRow_ = kThreadsPerBlock_>
struct Sm90PostPreConfig {
  static constexpr int kHCMult = kPostPreHCMult;
  static constexpr int kHiddenDim = kHiddenDim_;
  static constexpr int kThreadsPerBlock = kThreadsPerBlock_;
  static constexpr Sm90PostPrePath kPath = kPath_;
  static constexpr int kRowsPerBlock = kRowsPerBlock_;
  static constexpr int kClusterX = kClusterX_;
  static constexpr int kMinBlocksPerSm = kMinBlocksPerSm_;
  static constexpr bool kUsePDL = kUsePDL_;
  static constexpr bool kFuseRmsNorm = kFuseRmsNorm_;
  static constexpr bool kCastBfloatForNorm = kCastBfloatForNorm_;
  static constexpr int kEpilogueThreadsPerRow = kEpilogueThreadsPerRow_;
  static constexpr size_t kShmSize =
      kPath == Sm90PostPrePath::kSharedPostOutput
          ? static_cast<size_t>(kRowsPerBlock) * kHCMult * kHiddenDim * sizeof(__nv_bfloat16)
          : 0;
};

namespace kernels {

// Leave Retained's minimum CTA count unspecified. The two-CTA bound makes ptxas
// increase register use and spill even though the default allocation fits two CTAs.
template <typename Config>
__global__ void __launch_bounds__(Config::kThreadsPerBlock, Config::kMinBlocksPerSm)
    fuse_ihc_post_pre_sm90_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                  const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                  const float* H_post_in_ptr, const float* w_ptr,
                                  const float* hc_scale_ptr, const float* hc_base_ptr,
                                  int num_batch, float norm_eps, float hc_eps, float magnitude,
                                  const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kHiddenDim = Config::kHiddenDim;
  constexpr int kThreadsPerBlock = Config::kThreadsPerBlock;
  constexpr Sm90PostPrePath kPath = Config::kPath;
  constexpr int kRowsPerBlock = Config::kRowsPerBlock;
  constexpr int kClusterX = Config::kClusterX;
  constexpr bool kUsePDL = Config::kUsePDL;
  constexpr bool kFuseRmsNorm = Config::kFuseRmsNorm;
  constexpr bool kCastBfloatForNorm = Config::kCastBfloatForNorm;
  constexpr int kEpilogueThreadsPerRow = Config::kEpilogueThreadsPerRow;

  constexpr bool kIsSingleRow =
      kPath == Sm90PostPrePath::kRetained || kPath == Sm90PostPrePath::kReloadPostOutput;
  if constexpr (kPath == Sm90PostPrePath::kCluster) {
    using DeviceConfig =
        PostPreClusterConfig<kHiddenDim, kClusterX, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>;
    ihc_post_pre_cluster_device<DeviceConfig>(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                              H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                              norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  } else if constexpr (kIsSingleRow) {
    constexpr bool kRetainPostOutput = kPath == Sm90PostPrePath::kRetained;
    using DeviceConfig =
        PostPreSingleRowConfig<kHiddenDim, kThreadsPerBlock, kFuseRmsNorm, kCastBfloatForNorm,
                               kUsePDL, false, false, kRetainPostOutput>;
    ihc_post_pre_single_row_device<DeviceConfig>(
        y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
        hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  } else {
    constexpr bool kSharedPost = kPath == Sm90PostPrePath::kSharedPostOutput;
    using DeviceConfig =
        PostPreRowsConfig<kHiddenDim, kRowsPerBlock, kThreadsPerBlock, kEpilogueThreadsPerRow,
                          kFuseRmsNorm, kCastBfloatForNorm, kUsePDL, false, kSharedPost, true>;
    ihc_post_pre_rows_device<DeviceConfig>(
        y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
        hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
  }
}

}  // namespace kernels

// Zero leaves the minimum blocks per SM unspecified for ptxas.
template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL,
          int kBlockThreads, Sm90PostPrePath kPath = Sm90PostPrePath::kRows, int kRowsPerBlock = 1,
          int kClusterX = 1, int kMinBlocksPerSm = 0, int kEpilogueThreads = kBlockThreads>
static cudaError_t launch_sm90_post_pre_kernel(int num_batch, cudaStream_t stream,
                                               __nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                               float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                               const __nv_bfloat16* residual_ptr,
                                               const float* H_post_in_ptr, const float* w_ptr,
                                               const float* hc_scale_ptr, const float* hc_base_ptr,
                                               float norm_eps, float hc_eps, float magnitude,
                                               const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  using Config =
      Sm90PostPreConfig<kHiddenDim, kBlockThreads, kPath, kRowsPerBlock, kClusterX, kMinBlocksPerSm,
                        kUsePDL, kFuseRmsNorm, kCastBfloatForNorm, kEpilogueThreads>;
  cudaLaunchConfig_t launch_cfg{};
  launch_cfg.gridDim =
      dim3(((num_batch + Config::kRowsPerBlock - 1) / Config::kRowsPerBlock) * Config::kClusterX);
  launch_cfg.blockDim = dim3(Config::kThreadsPerBlock);
  launch_cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  launch_cfg.attrs = attrs;
  if constexpr (Config::kUsePDL) {
    attrs[launch_cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[launch_cfg.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
  }
  if constexpr (Config::kClusterX > 1) {
    auto& attr = attrs[launch_cfg.numAttrs++];
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = Config::kClusterX;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
  }
  auto kernel = kernels::fuse_ihc_post_pre_sm90_kernel<Config>;
  if constexpr (Config::kShmSize > 0) {
    const cudaError_t setup =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    if (setup != cudaSuccess) {
      return setup;
    }
    launch_cfg.dynamicSmemBytes = Config::kShmSize;
  }
  return cudaLaunchKernelEx(&launch_cfg, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                            H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps,
                            hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
cudaError_t launch_post_pre_arch(int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr,
                                 __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                 const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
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

#define LAUNCH_SM90(...)                                                                           \
  launch_sm90_post_pre_kernel<kHiddenDim, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL, __VA_ARGS__>( \
      num_batch, stream, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, \
      hc_scale_ptr, hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps)

  if (!post_gates_aligned) {
    return LAUNCH_SM90(kThreads);
  }
  const int sm_count = get_sm_count();
  constexpr int kHiddenThreads = kHiddenDim / kPostPreElementsPerThread;
  const int waves = 1 + (num_batch - 1) / sm_count;
  if constexpr (kHiddenDim == 3072) {
    if (waves == 4 || (waves == 5 && 16 * int64_t(num_batch) <= 65 * sm_count)) {
      return LAUNCH_SM90(kHiddenThreads, Sm90PostPrePath::kSharedPostOutput, 2, 1, 2,
                         kHiddenThreads / 2);
    }
    if ((waves == 6 && 2 * int64_t(num_batch) <= 11 * sm_count) || waves == 8 || waves == 16 ||
        num_batch >= 3072) {
      return LAUNCH_SM90(128, Sm90PostPrePath::kSharedPostOutput, 2, 1, 3, 64);
    }
  } else if constexpr (kHiddenDim == 4096) {
    if (num_batch >= 3 * sm_count && waves <= 4) {
      return LAUNCH_SM90(kThreads, Sm90PostPrePath::kSharedPostOutput, 2, 1, 2, 128);
    }
  } else if (waves == 4 &&
             ((kFuseRmsNorm && !kCastBfloatForNorm) || 8 * num_batch >= 31 * sm_count)) {
    return LAUNCH_SM90(kThreads, Sm90PostPrePath::kSharedPostOutput, 2, 1, 2, 128);
  }
  if constexpr (kHiddenDim != 3072) {
    // Split the hidden dimension across CTAs when there are few tokens to schedule.
    const int cluster_limit = kHiddenDim == 6144 ? 3 * sm_count / 5 : sm_count / 2;
    if (num_batch <= cluster_limit) {
      constexpr int kClusterX = kHiddenDim == 6144 ? 8 : 4;
      constexpr int kClusterThreads = kHiddenThreads / kClusterX;
      return LAUNCH_SM90(kClusterThreads, Sm90PostPrePath::kCluster, 1, kClusterX);
    }
  }
  if (num_batch <= sm_count) {
    return LAUNCH_SM90(kHiddenThreads, Sm90PostPrePath::kRetained);
  }
  if (waves <= 2) {
    constexpr int kMinBlocks = kHiddenDim == 6144 ? 0 : 1;
    return LAUNCH_SM90(kHiddenThreads, Sm90PostPrePath::kRows, 2, 1, kMinBlocks);
  }
  if constexpr (kHiddenDim == 6144) {
    if (waves <= 4) {
      return LAUNCH_SM90(kThreads);
    }
    if (waves == 5) {
      if constexpr (kFuseRmsNorm) {
        return LAUNCH_SM90(96);
      } else {
        return LAUNCH_SM90(kThreads, Sm90PostPrePath::kRows, 2);
      }
    }
    return LAUNCH_SM90(kHiddenThreads / 2, Sm90PostPrePath::kRows, 1, 1, 2);
  } else if constexpr (kHiddenDim == 4096) {
    if (waves <= 3) {
      return LAUNCH_SM90(kThreads);
    }
    if (waves == 5 && kFuseRmsNorm && kCastBfloatForNorm) {
      return LAUNCH_SM90(kThreads, Sm90PostPrePath::kRows, 2);
    }
    return LAUNCH_SM90(kHiddenThreads / 2, Sm90PostPrePath::kRetained);
  } else {
    static_assert(kHiddenDim == 3072);
    if (waves <= 4 || (kFuseRmsNorm && waves >= 11 && waves <= 13)) {
      return LAUNCH_SM90(kHiddenThreads, Sm90PostPrePath::kRows, 2, 1, 2);
    }
    if ((waves <= 6 && 2 * num_batch <= (2 * waves - 1) * sm_count) || waves == 7) {
      // Reread y with fewer registers so more CTAs can be resident.
      return LAUNCH_SM90(128, Sm90PostPrePath::kReloadPostOutput);
    }
    if (waves <= 5) {
      return LAUNCH_SM90(kThreads);
    }
    if (waves == 9) {
      return LAUNCH_SM90(kHiddenThreads);
    }
    return LAUNCH_SM90(kHiddenThreads / 2, Sm90PostPrePath::kRetained);
  }

#undef LAUNCH_SM90
}

cudaError_t fuse_ihc_post_pre_async(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                    float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                    const float* w_ptr, const float* hc_scale_ptr,
                                    const float* hc_base_ptr, int num_batch, int hc_mult,
                                    int hidden_dim, float norm_eps, float hc_eps, float magnitude,
                                    cudaStream_t stream, const __nv_bfloat16* rms_weight_ptr,
                                    float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  return dispatch_fuse_ihc_post_pre(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                    H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                    hc_mult, hidden_dim, norm_eps, hc_eps, magnitude, stream,
                                    rms_weight_ptr, rms_eps, cast_bfloat_for_norm, use_pdl);
}

}  // namespace iHC
}  // namespace hpc
