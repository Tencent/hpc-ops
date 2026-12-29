// Copyright (C) 2026 Tencent.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include "cute/tensor.hpp"
#include "src/fuse_moe/fuse_moe_mxfp8.h"
#include "src/fuse_moe/sm120/mxfp8/config.h"
#include "src/fuse_moe/sm120/mxfp8/down_fuse_reduce.cuh"
#include "src/utils/utils.h"

namespace hpc {
namespace fuse_moe {

using namespace cute;  // NOLINT

template <int kTileM_, typename TW, int kRowPack>
static bool launch_down(void *y_ptr, const void *a_ptr, const void *a_scale_ptr, const void *w_ptr,
                        const void *w_scale_ptr, const void *permuted_topk_scale_ptr,
                        const void *seqlens_ptr, const void *cu_seqlens_ptr, const void *tiles_ptr,
                        const void *permuted_idx_to_raw_idx_ptr, int num_group, int max_tiles,
                        int num_topk, int n, int k, TMA::CacheHintSm90 w_cache_hint,
                        TMA::CacheHintSm90 a_cache_hint, cudaStream_t stream) {
  using Config = DownConfig<kTileM_, TW>;

  using TA = typename Config::TA;
  using TB = typename Config::TB;
  using TC = typename Config::TC;
  using TSF = typename Config::TSF;

  constexpr int kTileM = Config::kTileM;
  constexpr int kTileN = Config::kTileN;
  constexpr int kTileK = Config::kTileK;
  constexpr int kSFBlockM = Config::kSFBlockM;
  constexpr int kSFBlockBytes = Config::kSFBlockBytes;

  int m_pad = max_tiles * kTileM;
  // Scales keep a full layout_128x4 block for the final 64 elements.
  int num_tile_k = (k + kTileK - 1) / kTileK;
  int num_sf_m = (m_pad + kSFBlockM - 1) / kSFBlockM;

  // a: tile-aligned (m_pad, k), w: (n, k, num_group). y is written by the epilogue's atomic add,
  // so it needs no descriptor.
  auto A = make_tensor(make_gmem_ptr(reinterpret_cast<const TA *>(a_ptr)), make_shape(m_pad, k),
                       make_stride(static_cast<int64_t>(k), Int<1>{}));
  // TMA 16U4_ALIGN16B requires globalDim[0] % 128 == 0. At K=320, rows
  // r and r+64 in each N tile form a 640-element row with a 320-byte stride.
  static_assert(kRowPack == 1 || (kRowPack == 2 && Config::kIsFp4W));
  auto W = make_tensor(
      make_gmem_ptr(reinterpret_cast<const TW *>(w_ptr)),
      make_shape(n / kRowPack, k * kRowPack, num_group),
      make_stride(static_cast<int64_t>(k) * kRowPack, Int<1>{}, static_cast<int64_t>(n) * k));
  auto SFA = make_tensor(
      make_gmem_ptr(reinterpret_cast<const TSF *>(a_scale_ptr)),
      make_shape(Int<4>{}, Int<128>{}, num_sf_m, num_tile_k),
      make_stride(Int<128>{}, Int<1>{}, static_cast<int64_t>(kSFBlockBytes) * num_tile_k,
                  Int<kSFBlockBytes>{}));
  auto SFW = make_tensor(
      make_gmem_ptr(reinterpret_cast<const TSF *>(w_scale_ptr)),
      make_shape(Int<4>{}, Int<128>{}, n / kSFBlockM, num_tile_k, num_group),
      make_stride(Int<128>{}, Int<1>{}, static_cast<int64_t>(kSFBlockBytes) * num_tile_k,
                  Int<kSFBlockBytes>{},
                  static_cast<int64_t>(kSFBlockBytes) * num_tile_k * (n / kSFBlockM)));

  auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, A, typename Config::CopyBoxA{});
  auto box_b = tile_to_shape(UMMA::Layout_K_SW128_Atom<TB>{},
                             make_shape(Int<kTileN / kRowPack>{}, Int<kTileK>{}));
  auto tma_b = make_tma_copy(SM90_TMA_LOAD{}, W, box_b);
  auto tma_sfa = make_tma_copy(SM90_TMA_LOAD{}, SFA, typename Config::CopyBoxSF{});
  auto tma_sfb = make_tma_copy(SM90_TMA_LOAD{}, SFW, typename Config::CopyBoxSF{});

  int num_tile_n = n / kTileN;
  cutlass::FastDivmod tile_n_divider(num_tile_n);
  cutlass::FastDivmod topk_divider(num_topk);

  dim3 block(Config::kNumThreads);
  int num_sm = get_sm_count();
  dim3 grid(std::min(num_sm, max_tiles * num_tile_n));

  cudaLaunchConfig_t config_launch{};
  config_launch.gridDim = grid;
  config_launch.blockDim = block;
  config_launch.dynamicSmemBytes = Config::kShmSize;
  config_launch.stream = stream;

  // PDL
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config_launch.attrs = attrs;
  config_launch.numAttrs = 1;

  auto kernel =
      kernels::mxfp8::down_fuse_reduce_kernel<Config, kRowPack, decltype(tma_a), decltype(tma_b),
                                              decltype(tma_sfa), decltype(tma_sfb)>;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize) !=
      cudaSuccess) {
    return false;
  }
  return cudaLaunchKernelEx(
             &config_launch, kernel, tma_a, tma_b, tma_sfa, tma_sfb, reinterpret_cast<TC *>(y_ptr),
             reinterpret_cast<const float *>(permuted_topk_scale_ptr),
             reinterpret_cast<const int *>(seqlens_ptr),
             reinterpret_cast<const int *>(cu_seqlens_ptr),
             reinterpret_cast<const int *>(tiles_ptr),
             reinterpret_cast<const int *>(permuted_idx_to_raw_idx_ptr), num_group, m_pad, n, k,
             tile_n_divider, topk_divider, w_cache_hint, a_cache_hint) == cudaSuccess;
}

bool down_fuse_reduce_async(void *y_ptr, const void *a_ptr, const void *a_scale_ptr,
                            const void *w_ptr, const void *w_scale_ptr,
                            const void *permuted_topk_scale_ptr, const void *seqlens_ptr,
                            const void *cu_seqlens_ptr, const void *tiles_ptr,
                            const void *permuted_idx_to_raw_idx_ptr, int num_group, int max_tiles,
                            int n, int k, int tile_m, int num_topk, bool is_fp4,
                            bool stream_weights, cudaStream_t stream) {
  auto w_cache_hint =
      stream_weights ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_NORMAL;
  auto a_cache_hint =
      stream_weights ? TMA::CacheHintSm90::EVICT_LAST : TMA::CacheHintSm90::EVICT_NORMAL;
  bool launched = false;
  dispatch_tile_m(tile_m, [&](auto kTileM) {
    dispatch_w_type(is_fp4, [&](auto tw) {
      auto launch = [&](auto pack) {
        return launch_down<decltype(kTileM)::value, decltype(tw), decltype(pack)::value>(
            y_ptr, a_ptr, a_scale_ptr, w_ptr, w_scale_ptr, permuted_topk_scale_ptr, seqlens_ptr,
            cu_seqlens_ptr, tiles_ptr, permuted_idx_to_raw_idx_ptr, num_group, max_tiles, num_topk,
            n, k, w_cache_hint, a_cache_hint, stream);
      };
      if constexpr (sizeof_bits_v<decltype(tw)> == 4 && decltype(kTileM)::value != 64) {
        if (k % 128 != 0) {
          launched = launch(Int<2>{});
          return;
        }
      }
      launched = launch(Int<1>{});
    });
  });
  return launched;
}

}  // namespace fuse_moe
}  // namespace hpc
