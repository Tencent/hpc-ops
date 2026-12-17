// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cuda.h>

#include <algorithm>
#include <type_traits>

#include "cutlass/fast_math.h"
#include "src/iHC/iHC.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace iHC {

namespace kernels {

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, int kProjRows, int kActiveRows>
__device__ __forceinline__ void ihc_pre_accumulate(const __nv_bfloat16* x_ptr, const float* w_ptr,
                                                   int row_base,
                                                   float (&acc_dot)[kRowsPerBlock][kProjRows],
                                                   float (&acc_sqsum)[kRowsPerBlock],
                                                   int row_offset) {
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kSpan = kThreadsPerBlock * kElementsPerThread;
  constexpr int kSteps = kHCDim / kSpan;
  constexpr int kHalf = kElementsPerThread / 2;

  static_assert(kHCDim % kSpan == 0, "the block's span must divide hc_mult * hidden_dim");

  const auto tid = threadIdx.x;
  for (int step = 0; step < kSteps; ++step) {
    const int iflat = step * kSpan + tid * kElementsPerThread;

    vec_t<float, kElementsPerThread> reg_w[kProjRows];
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      const float* w_row_ptr = w_ptr + static_cast<int64_t>(proj) * kHCDim + iflat;
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[proj][0]) = load<float, kHalf>(w_row_ptr);
      *reinterpret_cast<vec_t<float, kHalf>*>(&reg_w[proj][kHalf]) =
          load<float, kHalf>(w_row_ptr + kHalf);
    }

#pragma unroll
    for (int active_row = 0; active_row < kActiveRows; ++active_row) {
      const int row_idx = row_offset + active_row;
      auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(
          x_ptr + static_cast<int64_t>(row_base + row_idx) * kHCDim + iflat));
      const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
#pragma unroll
      for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
        acc_sqsum[row_idx] += x2[pair_idx].x * x2[pair_idx].x;
        acc_sqsum[row_idx] += x2[pair_idx].y * x2[pair_idx].y;
      }
#pragma unroll
      for (int proj = 0; proj < kProjRows; ++proj) {
        const auto* w2 = reinterpret_cast<const float2*>(&reg_w[proj][0]);
#pragma unroll
        for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
          acc_dot[row_idx][proj] += x2[pair_idx].x * w2[pair_idx].x;
          acc_dot[row_idx][proj] += x2[pair_idx].y * w2[pair_idx].y;
        }
      }
    }
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kRowsPerBlock,
          int kThreadsPerBlock, bool kHasPost, bool kUsePDL = false, bool kFuseRmsNorm = false,
          bool kCastBfloatForNorm = false>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_pre_or_head_kernel(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                const __nv_bfloat16* x_ptr, const float* w_ptr,
                                const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                                float norm_eps, float hc_eps, float magnitude,
                                const __nv_bfloat16* rms_weight_ptr = nullptr,
                                float rms_eps = 0.f) {
  constexpr int kProjRows = kHasPost ? 2 * kHCMult : kHCMult;
  constexpr int kHCDim = kHCMult * kHiddenDim;
  constexpr int kChunks = kHiddenDim / (kThreadsPerBlock * kElementsPerThread);
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
  constexpr float kInvHCDim = 1.0f / kHCDim;
  constexpr float kInvHiddenDim = 1.0f / kHiddenDim;

  static_assert(kHiddenDim % (kThreadsPerBlock * kElementsPerThread) == 0,
                "kThreadsPerBlock * kElementsPerThread must divide kHiddenDim");
  static_assert(kThreadsPerBlock % kWarpSize == 0, "block must be whole warps");

  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }

  const int row_base = blockIdx.x * kRowsPerBlock;
  const int num_valid_rows = min(kRowsPerBlock, num_batch - row_base);

  const auto tid = threadIdx.x;
  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;

  __shared__ float smem_partial[kRowsPerBlock][kProjRows + 1][kWarpsPerBlock];
  __shared__ __align__(sizeof(float) * kHCMult) float smem_H_pre[kRowsPerBlock][kHCMult];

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

  if (num_valid_rows == kRowsPerBlock) {
    ihc_pre_accumulate<kHCMult, kHiddenDim, kElementsPerThread, kRowsPerBlock, kThreadsPerBlock,
                       kProjRows, kRowsPerBlock>(x_ptr, w_ptr, row_base, acc_dot, acc_sqsum, 0);
  } else {
    for (int row_idx = 0; row_idx < num_valid_rows; ++row_idx) {
      ihc_pre_accumulate<kHCMult, kHiddenDim, kElementsPerThread, kRowsPerBlock, kThreadsPerBlock,
                         kProjRows, 1>(x_ptr, w_ptr, row_base, acc_dot, acc_sqsum, row_idx);
    }
  }

#pragma unroll
  for (int row_idx = 0; row_idx < kRowsPerBlock; ++row_idx) {
#pragma unroll
    for (int proj = 0; proj < kProjRows; ++proj) {
      float warp_sum = warp_reduce_sum_xor(acc_dot[row_idx][proj]);
      if (lane == 0) {
        smem_partial[row_idx][proj][warp] = warp_sum;
      }
    }
    float warp_sum = warp_reduce_sum_xor(acc_sqsum[row_idx]);
    if (lane == 0) {
      smem_partial[row_idx][kProjRows][warp] = warp_sum;
    }
  }
  __syncthreads();

  const cutlass::FastDivmod proj_divmod(kProjRows + 1);
  for (int idx = tid; idx < kRowsPerBlock * (kProjRows + 1); idx += kThreadsPerBlock) {
    int row_idx, proj;
    proj_divmod(row_idx, proj, idx);  // row_idx = idx / (kProjRows+1), proj = idx % (kProjRows+1)
    float sum = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
      sum += smem_partial[row_idx][proj][warp_idx];
    }
    smem_partial[row_idx][proj][0] = sum;
  }
  __syncthreads();

  const cutlass::FastDivmod hc_divmod(kHCMult);
  for (int idx = tid; idx < num_valid_rows * kHCMult; idx += kThreadsPerBlock) {
    int row_idx, channel;
    hc_divmod(row_idx, channel, idx);  // row_idx = idx / kHCMult, channel = idx % kHCMult
    const float rms_scale = rsqrtf_ftz(smem_partial[row_idx][kProjRows][0] * kInvHCDim + norm_eps);

    const float mixes_pre = smem_partial[row_idx][channel][0] * rms_scale;
    smem_H_pre[row_idx][channel] =
        sigmoid(hc_scale_ptr[0] * mixes_pre + hc_base_ptr[channel]) + hc_eps;

    if constexpr (kHasPost) {
      const float mixes_post = smem_partial[row_idx][kHCMult + channel][0] * rms_scale;
      output_H_post_ptr[(row_base + row_idx) * kHCMult + channel] =
          magnitude * sigmoid(hc_scale_ptr[1] * mixes_post + hc_base_ptr[kHCMult + channel]) +
          hc_eps;
    }
  }
  __syncthreads();

  for (int row_idx = 0; row_idx < num_valid_rows; ++row_idx) {
    vec_t<float, kHCMult> reg_H_pre = load<float, kHCMult>(&smem_H_pre[row_idx][0]);
    const __nv_bfloat16* x_row_ptr = x_ptr + (row_base + row_idx) * kHCDim;
    __nv_bfloat16* y_row_ptr = output_y_ptr + (row_base + row_idx) * kHiddenDim;

    vec_t<float, kElementsPerThread> reg_y[kChunks];
    float y_sqsum = 0.f;

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
      const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;

#pragma unroll
      for (int elem = 0; elem < kElementsPerThread; ++elem) {
        reg_y[ch][elem] = 0.f;
      }
      auto* y2 = reinterpret_cast<float2*>(&reg_y[ch][0]);

#pragma unroll
      for (int channel = 0; channel < kHCMult; ++channel) {
        auto reg_x = to<float>(
            load<__nv_bfloat16, kElementsPerThread>(x_row_ptr + channel * kHiddenDim + col));
        const float gate = reg_H_pre[channel];
        const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          y2[elem].x += gate * x2[elem].x;
          y2[elem].y += gate * x2[elem].y;
        }
      }

      if constexpr (kFuseRmsNorm) {
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          if constexpr (kCastBfloatForNorm) {
            y2[elem].x = __bfloat162float(__float2bfloat16(y2[elem].x));
            y2[elem].y = __bfloat162float(__float2bfloat16(y2[elem].y));
          }
          y_sqsum += y2[elem].x * y2[elem].x;
          y_sqsum += y2[elem].y * y2[elem].y;
        }
      } else {
        store(y_row_ptr + col, to<__nv_bfloat16>(reg_y[ch]));
      }
    }

    if constexpr (kFuseRmsNorm) {
      float warp_sum = warp_reduce_sum_xor(y_sqsum);
      if (lane == 0) {
        smem_partial[row_idx][0][warp] = warp_sum;
      }
      __syncthreads();
      float total = 0.f;
#pragma unroll
      for (int warp_idx = 0; warp_idx < kWarpsPerBlock; ++warp_idx) {
        total += smem_partial[row_idx][0][warp_idx];
      }
      const float rms_scale = rsqrtf_ftz(total * kInvHiddenDim + rms_eps);

#pragma unroll
      for (int ch = 0; ch < kChunks; ++ch) {
        const int col = (ch * kThreadsPerBlock + tid) * kElementsPerThread;
        auto reg_g = to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
        auto* y2 = reinterpret_cast<float2*>(&reg_y[ch][0]);
        const auto* g2 = reinterpret_cast<const float2*>(&reg_g[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem) {
          y2[elem].x = y2[elem].x * rms_scale * g2[elem].x;
          y2[elem].y = y2[elem].y * rms_scale * g2[elem].y;
        }
        store(y_row_ptr + col, to<__nv_bfloat16>(reg_y[ch]));
      }
    }
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock,
          bool kUsePDL = false>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fuse_ihc_post_kernel(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                         const __nv_bfloat16* residual_ptr, const float* H_post_ptr) {
  if constexpr (kUsePDL) {
    cudaGridDependencySynchronize();
  }
  const int row = blockIdx.x;
  auto reg_H_post = load<float, kHCMult>(H_post_ptr + row * kHCMult);

  const auto tid = threadIdx.x;
  const int col = (blockIdx.y * blockDim.x + tid) * kElementsPerThread;
  // The launch tiles the hidden dimension exactly; no column bounds check is needed.
  const __nv_bfloat16* x_row_ptr = x_ptr + row * kHiddenDim + col;
  const __nv_bfloat16* residual_row_ptr = residual_ptr + row * kHCMult * kHiddenDim + col;
  __nv_bfloat16* output_row_ptr = output_ptr + row * kHCMult * kHiddenDim + col;

  auto reg_x = to<float>(load<__nv_bfloat16, kElementsPerThread>(x_row_ptr));

#pragma unroll
  for (int channel = 0; channel < kHCMult; ++channel) {
    auto reg_residual =
        to<float>(load<__nv_bfloat16, kElementsPerThread>(residual_row_ptr + channel * kHiddenDim));

    vec_t<float, kElementsPerThread> reg_output;
    auto* o2 = reinterpret_cast<float2*>(&reg_output[0]);
    const auto* x2 = reinterpret_cast<const float2*>(&reg_x[0]);
    const auto* r2 = reinterpret_cast<const float2*>(&reg_residual[0]);
    const float gate = reg_H_post[channel];
#pragma unroll
    for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
      o2[pair_idx].x = gate * x2[pair_idx].x + r2[pair_idx].x;
      o2[pair_idx].y = gate * x2[pair_idx].y + r2[pair_idx].y;
    }

    store(output_row_ptr + channel * kHiddenDim, to<__nv_bfloat16>(reg_output));
  }

  if constexpr (kUsePDL) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}

}  // namespace kernels

static constexpr int kElementsPerThread = 8;
static constexpr int kPostThreadsPerBlock = 128;

struct PreConfig {
  int rows;
  int threads;
};

#if HPC_TARGET_ARCH == 90
static constexpr int pre_rows_per_block(int num_batch, bool fuse_rms_norm) {
  if (num_batch < (fuse_rms_norm ? 192 : 64)) {
    return 1;
  }
  if (num_batch < 320) {
    return 2;
  }
  return 4;
}

static constexpr int head_rows_per_block(int num_batch, int hidden_dim) {
  if (num_batch < 320) {
    return 1;
  }
  if (hidden_dim == 6144 && num_batch >= 1024) {
    return 4;
  }
  return 2;
}

static constexpr PreConfig pre_config(int num_batch, int hidden_dim) {
  if (hidden_dim == 6144) {
    if (num_batch < 192) {
      return {2, 256};
    }
    if (num_batch < 320) {
      return {4, 384};
    }
    if (num_batch < 512) {
      return {6, 256};
    }
    if (num_batch < 768) {
      return {4, 256};
    }
    if (num_batch >= 896 && num_batch < 1152) {
      return {8, 192};
    }
    if (num_batch < 12288) {
      return {6, 192};
    }
    return {8, 128};
  }
  if (num_batch < 384) {
    return {2, 256};
  }
  if (num_batch < 768) {
    return {4, 256};
  }
  if (num_batch >= 896 && num_batch < 1152) {
    return {8, 128};
  }
  if (num_batch < 12288) {
    return {6, 128};
  }
  return {4, 256};
}
#else
static constexpr PreConfig sm100_config(int num_batch, int hidden_dim, bool has_post,
                                        bool fuse_rms_norm, int sm_count) {
  if (hidden_dim == 3072) {
    if (num_batch <= sm_count) {
      return {1, 384};
    }
    if (num_batch < 320) {
      return has_post ? PreConfig{2, 384} : PreConfig{1, 384};
    }
    if (has_post) {
      return num_batch <= 8 * sm_count ? PreConfig{4, 192} : PreConfig{4, 128};
    }
    return num_batch < 1024 ? PreConfig{2, 192} : PreConfig{4, 128};
  }
  if (hidden_dim == 6144) {
    if (num_batch <= sm_count) {
      return {1, 768};
    }
    if (num_batch < 320) {
      return {2, 384};
    }
    if (num_batch < 768) {
      return has_post ? PreConfig{4, 384} : PreConfig{2, 384};
    }
    if (num_batch < 1024) {
      return {4, 256};
    }
    if (!fuse_rms_norm) {
      return {4, 256};
    }
    if (has_post) {
      return num_batch < 2048 ? PreConfig{4, 256} : PreConfig{4, 128};
    }
    return (num_batch >= 2048 && num_batch < 8192) ? PreConfig{4, 192} : PreConfig{4, 256};
  }
  // The block span (threads * 8) must divide 4096.
  if (num_batch <= sm_count) {
    return {1, 512};
  }
  if (num_batch < 320) {
    if (!has_post && fuse_rms_norm) {
      return {1, 256};
    }
    return {2, 512};
  }
  if (num_batch < 1024) {
    return has_post ? PreConfig{4, 256} : PreConfig{2, 256};
  }
  if (has_post) {
    const int narrow_from = fuse_rms_norm ? 2048 : 4096;
    return num_batch < narrow_from ? PreConfig{4, 256} : PreConfig{4, 128};
  }
  if (num_batch < 4096) {
    return {4, 128};
  }
  if (!fuse_rms_norm) {
    return {2, 256};
  }
  return num_batch < 8192 ? PreConfig{2, 128} : PreConfig{4, 128};
}
#endif  // HPC_TARGET_ARCH == 90

template <int kHiddenDim, int kRowsPerBlock, bool kHasPost, bool kFuseRmsNorm,
          bool kCastBfloatForNorm, int kThreads = 256>
static cudaError_t launch_pre_head_rows(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                        const __nv_bfloat16* x_ptr, const float* w_ptr,
                                        const float* hc_scale_ptr, const float* hc_base_ptr,
                                        int num_batch, float norm_eps, float hc_eps,
                                        float magnitude, const __nv_bfloat16* rms_weight_ptr,
                                        float rms_eps, cudaStream_t stream, bool use_pdl) {
  const int num_block = (num_batch + kRowsPerBlock - 1) / kRowsPerBlock;
  auto launch = [&](auto pdl_tag) {
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    auto kernel = kernels::fuse_ihc_pre_or_head_kernel<4, kHiddenDim, kElementsPerThread,
                                                       kRowsPerBlock, kThreads, kHasPost, kUsePDL,
                                                       kFuseRmsNorm, kCastBfloatForNorm>;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(num_block);
    config.blockDim = dim3(kThreads);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    config.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attr;
      config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, kernel, output_y_ptr, output_H_post_ptr, x_ptr, w_ptr,
                              hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude,
                              rms_weight_ptr, rms_eps);
  };
  return use_pdl ? launch(std::true_type{}) : launch(std::false_type{});
}

template <int kHiddenDim, bool kHasPost, bool kFuseRmsNorm, bool kCastBfloatForNorm>
static cudaError_t launch_pre_head(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                                   const __nv_bfloat16* x_ptr, const float* w_ptr,
                                   const float* hc_scale_ptr, const float* hc_base_ptr,
                                   int num_batch, float norm_eps, float hc_eps, float magnitude,
                                   const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                   cudaStream_t stream, bool use_pdl) {
  if (num_batch == 0) {
    return cudaSuccess;
  }
  constexpr int kRowThreads = kHiddenDim == 3072 ? 128 : 256;
  auto launch = [&](auto rows_tag, auto threads_tag) {
    return launch_pre_head_rows<kHiddenDim, decltype(rows_tag)::value, kHasPost, kFuseRmsNorm,
                                kCastBfloatForNorm, decltype(threads_tag)::value>(
        output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
        norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps, stream, use_pdl);
  };

#if HPC_TARGET_ARCH == 90
  if constexpr (kHasPost) {
    if constexpr (kHiddenDim != 3072) {
      const PreConfig cfg = pre_config(num_batch, kHiddenDim);
      if constexpr (kHiddenDim == 6144) {
        if (cfg.rows == 2 && cfg.threads == 256) {
          return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 256>{});
        }
        if (cfg.rows == 4 && cfg.threads == 384) {
          return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 384>{});
        }
        if (cfg.rows == 6 && cfg.threads == 256) {
          return launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 256>{});
        }
        if (cfg.rows == 4 && cfg.threads == 256) {
          return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
        }
        if (cfg.rows == 8 && cfg.threads == 192) {
          return launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 192>{});
        }
        if (cfg.rows == 6 && cfg.threads == 192) {
          return launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 192>{});
        }
        if (cfg.rows == 8 && cfg.threads == 128) {
          return launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
        }
      } else if constexpr (kHiddenDim == 4096) {
        if (cfg.rows == 2 && cfg.threads == 256) {
          return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 256>{});
        }
        if (cfg.rows == 4 && cfg.threads == 256) {
          return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
        }
        if (cfg.rows == 8 && cfg.threads == 128) {
          return launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
        }
        if (cfg.rows == 6 && cfg.threads == 128) {
          return launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 128>{});
        }
      }
    }  // kHiddenDim != 3072
  }  // kHasPost (pre_config path)

  if constexpr (kHasPost) {
    switch (pre_rows_per_block(num_batch, kFuseRmsNorm)) {
      case 1:
        return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, kRowThreads>{});
      case 2:
        return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, kRowThreads>{});
      default:
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, kRowThreads>{});
    }
  } else {
    switch (head_rows_per_block(num_batch, kHiddenDim)) {
      case 1:
        return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, kRowThreads>{});
      case 2:
        return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, kRowThreads>{});
      default:
        if constexpr (kHiddenDim == 6144) {
          return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
        }
        return cudaErrorInvalidValue;
    }
  }
#else
  const PreConfig cfg = sm100_config(num_batch, kHiddenDim, kHasPost, kFuseRmsNorm, get_sm_count());
  if constexpr (kHiddenDim == 6144) {
    if (cfg.rows == 1 && cfg.threads == 768) {
      return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 768>{});
    }
    if (cfg.rows == 2 && cfg.threads == 384) {
      return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 384>{});
    }
    if constexpr (kHasPost) {
      if (cfg.rows == 4 && cfg.threads == 384) {
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 384>{});
      }
      if (cfg.rows == 4 && cfg.threads == 128) {
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
      }
    }
    if (cfg.rows == 4 && cfg.threads == 256) {
      return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
    }
    if constexpr (!kHasPost) {
      if (cfg.rows == 4 && cfg.threads == 192) {
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 192>{});
      }
    }
  } else if constexpr (kHiddenDim == 3072) {
    if (cfg.rows == 1 && cfg.threads == 384) {
      return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 384>{});
    }
    if (cfg.rows == 2 && cfg.threads == 384) {
      return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 384>{});
    }
    if constexpr (kHasPost) {
      if (cfg.rows == 4 && cfg.threads == 192) {
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 192>{});
      }
    } else {
      if (cfg.rows == 2 && cfg.threads == 192) {
        return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 192>{});
      }
    }
    if (cfg.rows == 4 && cfg.threads == 128) {
      return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
    }
  } else if constexpr (kHiddenDim == 4096) {
    if (cfg.rows == 1 && cfg.threads == 512) {
      return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 512>{});
    }
    if (cfg.rows == 2 && cfg.threads == 512) {
      return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 512>{});
    }
    if (cfg.rows == 2 && cfg.threads == 256) {
      return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 256>{});
    }
    if constexpr (kHasPost) {
      if (cfg.rows == 4 && cfg.threads == 256) {
        return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
      }
    } else {
      if (cfg.rows == 1 && cfg.threads == 256) {
        return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 256>{});
      }
      if (cfg.rows == 2 && cfg.threads == 128) {
        return launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 128>{});
      }
    }
    if (cfg.rows == 4 && cfg.threads == 128) {
      return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
    }
  }
  return launch(std::integral_constant<int, 1>{}, std::integral_constant<int, kRowThreads>{});
#endif  // HPC_TARGET_ARCH == 90
}

template <int kHiddenDim, int kThreads>
static cudaError_t launch_post_shape(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                     const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                                     int num_batch, int block_per_row, cudaStream_t stream,
                                     bool use_pdl) {
  dim3 block(kThreads);
  dim3 grid(num_batch, block_per_row, 1);

  auto launch = [&](auto pdl_tag) {
    constexpr bool kUsePDL = decltype(pdl_tag)::value;
    auto kernel =
        kernels::fuse_ihc_post_kernel<4, kHiddenDim, kElementsPerThread, kThreads, kUsePDL>;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    config.numAttrs = 0;
    if constexpr (kUsePDL) {
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attr;
      config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, kernel, output_ptr, x_ptr, residual_ptr, H_post_ptr);
  };
  return use_pdl ? launch(std::true_type{}) : launch(std::false_type{});
}

struct PostConfig {
  int threads;
  int splits;
};

static constexpr PostConfig post_config(int num_batch, int hidden_dim) {
  int threads = kPostThreadsPerBlock;
#if HPC_TARGET_ARCH != 90
  if (hidden_dim == 4096 && num_batch >= 4096) {
    threads = 256;
  }
#endif

  const int max_split = hidden_dim / (threads * kElementsPerThread);
  return {threads, max_split > 1 ? max_split : 1};
}

template <int kHiddenDim>
static cudaError_t launch_post(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                               const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                               int num_batch, cudaStream_t stream, bool use_pdl) {
  if (num_batch == 0) {
    return cudaSuccess;
  }
  const PostConfig cfg = post_config(num_batch, kHiddenDim);

  auto launch_post = [&](auto threads_tag) {
    return launch_post_shape<kHiddenDim, decltype(threads_tag)::value>(
        output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, cfg.splits, stream, use_pdl);
  };

  if constexpr (kHiddenDim == 4096) {
    if (cfg.threads == 256) {
      return launch_post(std::integral_constant<int, 256>{});
    }
  }
  return launch_post(std::integral_constant<int, kPostThreadsPerBlock>{});
}

cudaError_t fuse_ihc_pre_async(__nv_bfloat16* output_y_ptr, float* output_H_post_ptr,
                               const __nv_bfloat16* x_ptr, const float* w_ptr,
                               const float* hc_scale_ptr, const float* hc_base_ptr, int num_batch,
                               int hc_mult, int hidden_dim, float norm_eps, float hc_eps,
                               float magnitude, cudaStream_t stream,
                               const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                               bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  auto by_hidden = [&](auto hidden_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    if (rms_weight_ptr == nullptr) {
      return launch_pre_head<kHidden, true, false, false>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, nullptr, 0.f, stream, use_pdl);
    } else if (cast_bfloat_for_norm) {
      return launch_pre_head<kHidden, true, true, true>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps, stream, use_pdl);
    } else {
      return launch_pre_head<kHidden, true, true, false>(
          output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
          norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps, stream, use_pdl);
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

cudaError_t fuse_ihc_post_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                const __nv_bfloat16* residual_ptr, const float* H_post_ptr,
                                int num_batch, int hc_mult, int hidden_dim, cudaStream_t stream,
                                bool use_pdl) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  if (hidden_dim == 6144) {
    return launch_post<6144>(output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, stream,
                             use_pdl);
  } else if (hidden_dim == 4096) {
    return launch_post<4096>(output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, stream,
                             use_pdl);
  } else if (hidden_dim == 3072) {
    return launch_post<3072>(output_ptr, x_ptr, residual_ptr, H_post_ptr, num_batch, stream,
                             use_pdl);
  } else {
    return cudaErrorInvalidValue;
  }
}

cudaError_t fuse_ihc_head_async(__nv_bfloat16* output_ptr, const __nv_bfloat16* x_ptr,
                                const float* w_ptr, const float* hc_scale_ptr,
                                const float* hc_base_ptr, int num_batch, int hc_mult,
                                int hidden_dim, float norm_eps, float hc_eps, cudaStream_t stream,
                                const __nv_bfloat16* rms_weight_ptr, float rms_eps,
                                bool cast_bfloat_for_norm, bool use_pdl) {
  if (hc_mult != 4) {
    return cudaErrorInvalidValue;
  }
  auto by_hidden = [&](auto hidden_tag) {
    constexpr int kHidden = decltype(hidden_tag)::value;
    if (rms_weight_ptr == nullptr) {
      return launch_pre_head<kHidden, false, false, false>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, nullptr, 0.f, stream, use_pdl);
    } else if (cast_bfloat_for_norm) {
      return launch_pre_head<kHidden, false, true, true>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, rms_weight_ptr, rms_eps, stream, use_pdl);
    } else {
      return launch_pre_head<kHidden, false, true, false>(
          output_ptr, nullptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch, norm_eps, hc_eps,
          0.f, rms_weight_ptr, rms_eps, stream, use_pdl);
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
