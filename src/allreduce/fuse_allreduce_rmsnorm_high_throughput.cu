// Copyright (C) 2026 Tencent.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "src/allreduce/fuse_allreduce_rmsnorm_high_throughput.h"
#include "src/utils/utils.cuh"
#include "src/utils/utils.h"

namespace hpc {
namespace allreduce {
namespace kernels {

constexpr int kVecSize = 8;

template <typename ElemT, int kMaxIters, bool kCheckBounds>
__global__ void fused_allreduce_rmsnorm_kernel(const ElemT *__restrict__ mc_input_ptr,
                                               const ElemT *__restrict__ in_res_ptr,
                                               const ElemT *__restrict__ weight_ptr,
                                               ElemT *__restrict__ mc_output_ptr,
                                               ElemT *__restrict__ out_res_ptr, uint32_t **signal,
                                               int rank, int world_size, const float rms_norm_eps,
                                               const int num_tokens, const int hidden_size,
                                               const float inv_hidden_size) {
  static_assert(kMaxIters >= 1, "kMaxIters must be >= 1");
  const int num_warps = blockDim.x >> 5;

  using PackedElem2 =
      std::conditional_t<std::is_same_v<ElemT, __nv_bfloat16>, __nv_bfloat162, __half2>;
  constexpr int kN = kVecSize / 2;
  constexpr bool kCacheWeights = (kMaxIters <= 2);

  __shared__ float smem_sum2[32];
  __shared__ float smem_var;

  const int ilane = threadIdx.x & 31;
  const int iwarp = threadIdx.x >> 5;
  const int idx = threadIdx.x;
  const int itoken_start = blockIdx.x;
  const int bid = blockIdx.x;

  // Sync remote blocks across all participating ranks.
  for (int target_rank = idx; target_rank < world_size; target_rank += blockDim.x) {
    put_signal_relaxed(signal[target_rank] + bid * world_size + rank);
    wait_signal_relaxed(signal[rank] + bid * world_size + target_rank);
  }
  __syncthreads();

  vec_t<float, kVecSize> cached_weight[kCacheWeights ? kMaxIters : 1];
  if constexpr (kCacheWeights) {
#pragma unroll
    for (int iter = 0; iter < kMaxIters; ++iter) {
      const int col = (iter * blockDim.x + idx) * kVecSize;
      if (!kCheckBounds || col < hidden_size) {
        cached_weight[iter] = to<float>(load<PackedElem2, kN>(weight_ptr + col));
      }
    }
  }

#pragma unroll 1
  for (int itoken = itoken_start; itoken < num_tokens; itoken += gridDim.x) {
    const size_t row_base = static_cast<size_t>(itoken) * static_cast<size_t>(hidden_size);
    vec_t<float, kVecSize> in_sum[kMaxIters];
    float sum2 = 0.f;

    // 1. Multicast reduce input + residual, accumulate variance, store residual_out.
#pragma unroll
    for (int iter = 0; iter < kMaxIters; ++iter) {
      const int col = (iter * blockDim.x + idx) * kVecSize;
      if (!kCheckBounds || col < hidden_size) {
        const size_t offset = row_base + static_cast<size_t>(col);
        in_sum[iter] = to<float>(multi_load_reduce_add<PackedElem2, kN>(mc_input_ptr + offset));
        auto res = to<float>(load<PackedElem2, kN>(in_res_ptr + offset));
#pragma unroll
        for (int i = 0; i < kVecSize; ++i) {
          in_sum[iter][i] += res[i];
          sum2 += in_sum[iter][i] * in_sum[iter][i];
        }
        store(out_res_ptr + offset, to<PackedElem2>(in_sum[iter]));
      }
    }

    // 2. Block reduce variance.
    sum2 = warp_reduce_sum_down(sum2);
    if (ilane == 0) {
      smem_sum2[iwarp] = sum2;
    }
    __syncthreads();
    if (iwarp == 0) {
      sum2 = (ilane < num_warps) ? smem_sum2[ilane] : 0.f;
      sum2 = warp_reduce_sum_down(sum2);
      if (ilane == 0) {
        smem_var = rsqrtf_ftz(sum2 * inv_hidden_size + rms_norm_eps);
      }
    }
    __syncthreads();
    const float var = smem_var;

    // 3. Normalize, apply weight, and multicast store normalized output.
#pragma unroll
    for (int iter = 0; iter < kMaxIters; ++iter) {
      const int col = (iter * blockDim.x + idx) * kVecSize;
      if (!kCheckBounds || col < hidden_size) {
        const size_t offset = row_base + static_cast<size_t>(col);
        vec_t<float, kVecSize> weight;
        if constexpr (kCacheWeights) {
          weight = cached_weight[iter];
        } else {
          weight = to<float>(load<PackedElem2, kN>(weight_ptr + col));
        }
#pragma unroll
        for (int i = 0; i < kVecSize; ++i) {
          in_sum[iter][i] = in_sum[iter][i] * var * weight[i];
        }
        multi_store(mc_output_ptr + offset, to<PackedElem2>(in_sum[iter]));
      }
    }
  }

  __syncthreads();
  // Sync remote blocks before returning so peers see completed multicast writes.
  for (int target_rank = idx; target_rank < world_size; target_rank += blockDim.x) {
    put_signal_release(signal[target_rank] + bid * world_size + rank);
    wait_signal_acquire(signal[rank] + bid * world_size + target_rank);
  }
}

template <typename ElemT>
__global__ void fused_allreduce_rmsnorm_large_hidden_kernel(
    const ElemT *__restrict__ mc_input_ptr, const ElemT *__restrict__ in_res_ptr,
    const ElemT *__restrict__ weight_ptr, ElemT *__restrict__ mc_output_ptr,
    ElemT *__restrict__ out_res_ptr, uint32_t **signal, int rank, int world_size,
    const float rms_norm_eps, const int num_tokens, const int hidden_size,
    const float inv_hidden_size) {
  const int num_warps = blockDim.x >> 5;
  using PackedElem2 =
      std::conditional_t<std::is_same_v<ElemT, __nv_bfloat16>, __nv_bfloat162, __half2>;
  constexpr int kN = kVecSize / 2;

  __shared__ float smem_sum2[32];
  __shared__ float smem_var;

  const int ilane = threadIdx.x & 31;
  const int iwarp = threadIdx.x >> 5;
  const int idx = threadIdx.x;
  const int itoken_start = blockIdx.x;
  const int bid = blockIdx.x;
  const int col_stride = blockDim.x * kVecSize;

  for (int target_rank = idx; target_rank < world_size; target_rank += blockDim.x) {
    put_signal_relaxed(signal[target_rank] + bid * world_size + rank);
    wait_signal_relaxed(signal[rank] + bid * world_size + target_rank);
  }
  __syncthreads();

#pragma unroll 1
  for (int itoken = itoken_start; itoken < num_tokens; itoken += gridDim.x) {
    const size_t row_base = static_cast<size_t>(itoken) * static_cast<size_t>(hidden_size);
    float sum2 = 0.f;

    // Pass 1: multicast ld_reduce + residual add -> store residual_out, accumulate sum2.
    for (int col = idx * kVecSize; col < hidden_size; col += col_stride) {
      const size_t offset = row_base + static_cast<size_t>(col);
      auto in_sum = to<float>(multi_load_reduce_add<PackedElem2, kN>(mc_input_ptr + offset));
      auto res = to<float>(load<PackedElem2, kN>(in_res_ptr + offset));
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        in_sum[i] += res[i];
        sum2 += in_sum[i] * in_sum[i];
      }
      store(out_res_ptr + offset, to<PackedElem2>(in_sum));
    }

    sum2 = warp_reduce_sum_down(sum2);
    if (ilane == 0) {
      smem_sum2[iwarp] = sum2;
    }
    __syncthreads();
    if (iwarp == 0) {
      sum2 = (ilane < num_warps) ? smem_sum2[ilane] : 0.f;
      sum2 = warp_reduce_sum_down(sum2);
      if (ilane == 0) {
        smem_var = rsqrtf_ftz(sum2 * inv_hidden_size + rms_norm_eps);
      }
    }
    __syncthreads();
    const float var = smem_var;

    // Pass 2: reload residual_out locally (avoid second multicast read), normalize, and store.
    for (int col = idx * kVecSize; col < hidden_size; col += col_stride) {
      const size_t offset = row_base + static_cast<size_t>(col);
      auto val = to<float>(load<PackedElem2, kN>(out_res_ptr + offset));
      auto weight = to<float>(load<PackedElem2, kN>(weight_ptr + col));
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        val[i] = val[i] * var * weight[i];
      }
      multi_store(mc_output_ptr + offset, to<PackedElem2>(val));
    }
  }

  __syncthreads();
  for (int target_rank = idx; target_rank < world_size; target_rank += blockDim.x) {
    put_signal_release(signal[target_rank] + bid * world_size + rank);
    wait_signal_acquire(signal[rank] + bid * world_size + target_rank);
  }
}

}  // namespace kernels

template <typename ElemT>
cudaError_t fuse_allreduce_rmsnorm_high_throughput_async(
    const void *input_ptr, const void *mc_input_ptr, const void *in_res_ptr, const void *weight_ptr,
    void *output_ptr, void *mc_output_ptr, void *out_res_ptr, void *signal_ptr, int64_t rank,
    int64_t world_size, int64_t num_max_blocks, double rms_norm_eps, int num_tokens,
    int hidden_size, cudaStream_t stream) {
  (void)input_ptr;
  (void)output_ptr;

  if (num_tokens <= 0) {
    return cudaSuccess;
  }
  if (hidden_size <= 0 || hidden_size % kernels::kVecSize != 0 || num_max_blocks <= 0) {
    return cudaErrorInvalidValue;
  }

  const int grid_blocks = std::min<int>(static_cast<int>(num_max_blocks), num_tokens);
  const float eps_f = static_cast<float>(rms_norm_eps);
  const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
  const int num_vecs = hidden_size / kernels::kVecSize;

  const auto *mc_in = static_cast<const ElemT *>(mc_input_ptr);
  const auto *in_res = static_cast<const ElemT *>(in_res_ptr);
  const auto *weight = static_cast<const ElemT *>(weight_ptr);
  auto *mc_out = static_cast<ElemT *>(mc_output_ptr);
  auto *out_res = static_cast<ElemT *>(out_res_ptr);
  auto **sig = reinterpret_cast<uint32_t **>(signal_ptr);
  const int r = static_cast<int>(rank);
  const int ws = static_cast<int>(world_size);

  if (num_vecs <= 1024) {
    const int threads = ((num_vecs + 31) / 32) * 32;
    const bool check_bounds = (threads != num_vecs);
    dim3 grid(grid_blocks);
    dim3 block(threads);
    if (check_bounds) {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 1, true>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    } else {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 1, false>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    }
  } else if (num_vecs <= 2048) {
    dim3 grid(grid_blocks);
    dim3 block(1024);
    const bool check_bounds = (num_vecs != 2048);
    if (check_bounds) {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 2, true>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    } else {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 2, false>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    }
  } else if (num_vecs <= 4096) {
    dim3 grid(grid_blocks);
    dim3 block(1024);
    const bool check_bounds = (num_vecs != 4096);
    if (check_bounds) {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 4, true>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    } else {
      kernels::fused_allreduce_rmsnorm_kernel<ElemT, 4, false>
          <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                       num_tokens, hidden_size, inv_hidden);
    }
  } else {
    dim3 grid(grid_blocks);
    dim3 block(1024);
    kernels::fused_allreduce_rmsnorm_large_hidden_kernel<ElemT>
        <<<grid, block, 0, stream>>>(mc_in, in_res, weight, mc_out, out_res, sig, r, ws, eps_f,
                                     num_tokens, hidden_size, inv_hidden);
  }

  return cudaPeekAtLastError();
}

template cudaError_t fuse_allreduce_rmsnorm_high_throughput_async<__nv_bfloat16>(
    const void *input_ptr, const void *mc_input_ptr, const void *in_res_ptr, const void *weight_ptr,
    void *output_ptr, void *mc_output_ptr, void *out_res_ptr, void *signal_ptr, int64_t rank,
    int64_t world_size, int64_t num_max_blocks, double rms_norm_eps, int num_tokens,
    int hidden_size, cudaStream_t stream);

template cudaError_t fuse_allreduce_rmsnorm_high_throughput_async<__half>(
    const void *input_ptr, const void *mc_input_ptr, const void *in_res_ptr, const void *weight_ptr,
    void *output_ptr, void *mc_output_ptr, void *out_res_ptr, void *signal_ptr, int64_t rank,
    int64_t world_size, int64_t num_max_blocks, double rms_norm_eps, int num_tokens,
    int hidden_size, cudaStream_t stream);

}  // namespace allreduce
}  // namespace hpc
