// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include <cooperative_groups.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>

#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "cute/atom/mma_traits_sm100.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {

namespace kernels {

__device__ __forceinline__ void ihc_tmem_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void ihc_tmem_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

template <int kBlockK, int kParts>
struct IhcPostPreUmmaStorage {
  using SmemLayoutA =
      decltype(cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<cute::bfloat16_t>{},
                                   cute::Shape<cute::_64, cute::Int<kBlockK>>{}));
  using SmemLayoutB =
      decltype(cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<cute::bfloat16_t>{},
                                   cute::Shape<cute::Int<8 * kParts>, cute::Int<kBlockK>>{}));
  __align__(1024) __nv_bfloat16 a[2][cute::cosize_v<SmemLayoutA>];
  __align__(1024) __nv_bfloat16 b[2][cute::cosize_v<SmemLayoutB>];
  __align__(8) uint64_t barrier[2];
  uint32_t tmem;
  float sq[64];
  float projection[64][8];
  float normsum[64];
  __align__(16) float gate[64][4];
};

// M64 accumulators use half the TMEM datapaths. Interleave independent
// accumulators across both halves to shorten the FP32 summation chains.
template <int kHCMult, int kHiddenDim, int kElementsPerThread, int kThreadsPerBlock, bool kUsePDL,
          bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kWeightsAligned32,
          int kAccumulatorGroups>
__global__ void __launch_bounds__(kThreadsPerBlock, 2)
    fuse_ihc_post_pre_umma_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                  const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                  const float* H_post_in_ptr, const float* w_ptr,
                                  const float* hc_scale_ptr, const float* hc_base_ptr,
                                  int num_batch, float norm_eps, float hc_eps, float magnitude,
                                  const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  static_assert((kHiddenDim == 3072 || kHiddenDim == 4096 || kHiddenDim == 6144) && kHCMult == 4 &&
                    kElementsPerThread == 8 && kThreadsPerBlock == 256 && kWeightsAligned32,
                "supported UMMA layout");
  static_assert(!kFuseRmsNorm || kCastBfloatForNorm, "RMSNorm requires BF16 intermediate");
  static_assert(kAccumulatorGroups == 8, "supported TMEM layout");
  constexpr int kBlockK = 128, kParts = 3;
  constexpr int kBlocks = ihc_post_pre_cluster_size(kHiddenDim);
  constexpr int kVecsPerTile = kBlockK / kElementsPerThread;
  constexpr int kRowsPerThread = 64 * kVecsPerTile / kThreadsPerBlock;
  constexpr int kTmemColumns = 128;
  using Storage = IhcPostPreUmmaStorage<kBlockK, kParts>;
  using SmemLayoutA = typename Storage::SmemLayoutA;
  using SmemLayoutB = typename Storage::SmemLayoutB;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& smem = *reinterpret_cast<Storage*>(storage);
  auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank();
  constexpr int kSlice = kHiddenDim / kBlocks;
  static_assert(kSlice % kBlockK == 0 && kSlice % (32 * kElementsPerThread) == 0,
                "slice must hold whole K tiles");
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, base = (blockIdx.x / kBlocks) * 64;
  const int valid = min(64, num_batch - base);
  if constexpr (kUsePDL) cudaGridDependencySynchronize();
  if (tid < 32) {
    cute::TMEM::Allocator1Sm alloc;
    alloc.allocate(kTmemColumns, &smem.tmem);
    alloc.release_allocation_lock();
    ihc_tmem_fence_before_sync();
  }
  // Only the MMA warp signals each slot's barrier.
  if (tid == 0) {
    cutlass::arch::ClusterBarrier::init(&smem.barrier[0], 1);
    cutlass::arch::ClusterBarrier::init(&smem.barrier[1], 1);
  }
  float sq[kRowsPerThread] = {};
  __syncthreads();
  ihc_tmem_fence_after_sync();
  using TiledMma = decltype(cute::make_tiled_mma(
      cute::SM100_MMA_F16BF16_SS<cute::bfloat16_t, cute::bfloat16_t, float, 64, 8 * kParts,
                                 cute::UMMA::Major::K, cute::UMMA::Major::K>{}));
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(0);
  const auto tAccTmemLayout = thr_mma
                                  .partition_fragment_C(cute::make_tensor(
                                      cute::make_gmem_ptr(static_cast<float*>(nullptr)),
                                      cute::make_shape(cute::Int<64>{}, cute::Int<8 * kParts>{}),
                                      cute::make_stride(cute::Int<8 * kParts>{}, cute::_1{})))
                                  .layout();
  auto sA0 = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<cute::bfloat16_t*>(smem.a[0])),
                               SmemLayoutA{});
  auto sA1 = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<cute::bfloat16_t*>(smem.a[1])),
                               SmemLayoutA{});
  auto sB0 = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<cute::bfloat16_t*>(smem.b[0])),
                               SmemLayoutB{});
  auto sB1 = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<cute::bfloat16_t*>(smem.b[1])),
                               SmemLayoutB{});
  constexpr uint32_t kTmemAccWidth = 8 * kParts;
  constexpr int kTmemHalfSubpartition = 16;
  // Select the lower or upper 16 datapaths within each 32-datapath subpartition.
  constexpr uint32_t kTmemPartitionStride = kTmemHalfSubpartition * cute::TMEM::DP<float>::value;
  int phase[2] = {0, 0};
  constexpr int kTilesPerChannel = kSlice / kBlockK;
  // Reuse each XA tile across channels for hidden size 6144.
#pragma unroll 1
  for (int outer = 0; outer < (kHiddenDim == 6144 ? kTilesPerChannel : 4); ++outer) {
#pragma unroll 1
    for (int inner = 0; inner < (kHiddenDim == 6144 ? 4 : kTilesPerChannel); ++inner) {
      const int ch = kHiddenDim == 6144 ? inner : outer;
      const int k0 = (kHiddenDim == 6144 ? outer : inner) * kBlockK;
      const int tile = kHiddenDim == 6144 ? outer * 4 + inner : outer * kTilesPerChannel + inner;
      const int slot = tile & 1;
      if (tile >= 2) {
        // Wait for the previous MMA to finish reading this slot before refilling it.
        if (tid < 32) cutlass::arch::ClusterBarrier::wait(&smem.barrier[slot], phase[slot]);
        phase[slot] ^= 1;
        __syncthreads();
      }
      // Select the slot outside the element loops to keep swizzled addresses static.
      auto fill_smem = [&](auto& sA, auto& sB) {
#pragma unroll
        for (int row_iter = 0; row_iter < kRowsPerThread; ++row_iter) {
          const int idx = row_iter * kThreadsPerBlock + tid, row = idx / kVecsPerTile,
                    tile_col = (idx % kVecsPerTile) * kElementsPerThread,
                    col = rank * kSlice + k0 + tile_col;
          vec_t<__nv_bfloat16, kElementsPerThread> bf{};
          if (row < valid) {
            const auto xa = to<float>(load<__nv_bfloat16, kElementsPerThread>(
                xa_ptr + int64_t(base + row) * kHiddenDim + col));
            const auto residual = to<float>(load<__nv_bfloat16, kElementsPerThread>(
                residual_ptr + int64_t(base + row) * 4 * kHiddenDim + ch * kHiddenDim + col));
            const float gate = H_post_in_ptr[(base + row) * 4 + ch];
            vec_t<float, kElementsPerThread> post_output;
            auto* post_pairs = reinterpret_cast<float2*>(&post_output[0]);
            const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
            const auto* residual_pairs = reinterpret_cast<const float2*>(&residual[0]);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
              post_pairs[elem] =
                  ihc_fma2(make_float2(gate, gate), xa_pairs[elem], residual_pairs[elem]);
            bf = to<__nv_bfloat16>(post_output);
            store(y_ptr + int64_t(base + row) * 4 * kHiddenDim + ch * kHiddenDim + col, bf);
            post_output = to<float>(bf);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread; ++elem)
              sq[row_iter] += post_output[elem] * post_output[elem];
          }
          store(reinterpret_cast<__nv_bfloat16*>(&sA(row, tile_col)), bf);
        }
        // Split FP32 weights into BF16 residual terms for UMMA.
        for (int idx = tid; idx < 8 * kVecsPerTile; idx += kThreadsPerBlock) {
          const int proj = idx / kVecsPerTile, tile_col = (idx % kVecsPerTile) * kElementsPerThread;
          auto ww = ihc_load_weight8<true>(w_ptr + int64_t(proj) * 4 * kHiddenDim +
                                           ch * kHiddenDim + rank * kSlice + k0 + tile_col);
#pragma unroll
          for (int part = 0; part < kParts; ++part) {
            const auto bf = to<__nv_bfloat16>(ww);
            store(reinterpret_cast<__nv_bfloat16*>(&sB(part * 8 + proj, tile_col)), bf);
            const auto rounded = to<float>(bf);
#pragma unroll
            for (int elem = 0; elem < kElementsPerThread; ++elem) ww[elem] -= rounded[elem];
          }
        }
      };
      if (slot == 0) {
        fill_smem(sA0, sB0);
      } else {
        fill_smem(sA1, sB1);
      }
      cutlass::arch::fence_view_async_shared();
      __syncthreads();
      if (tid < 32) {
        auto tAs = thr_mma.make_fragment_A(thr_mma.partition_A(slot == 0 ? sA0 : sA1));
        auto tBs = thr_mma.make_fragment_B(thr_mma.partition_B(slot == 0 ? sB0 : sB1));
        auto tAccTmem = cute::make_tensor(
            cute::make_tmem_ptr<float>(smem.tmem +
                                       ((tile % kAccumulatorGroups) / 2) * kTmemAccWidth +
                                       ((tile % kAccumulatorGroups) & 1) * kTmemPartitionStride),
            tAccTmemLayout);
        // The first tile in each group initializes its TMEM accumulator.
        tiled_mma.accumulate_ =
            tile < kAccumulatorGroups ? cute::UMMA::ScaleOut::Zero : cute::UMMA::ScaleOut::One;
#pragma unroll
        for (int ik = 0; ik < cute::size<2>(tAs); ++ik) {
          cute::gemm(tiled_mma, tAs(cute::_, cute::_, ik), tBs(cute::_, cute::_, ik), tAccTmem);
          tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&smem.barrier[slot]);
      }
      __syncthreads();
    }
  }
  if (tid < 32) {
    for (int slot = 0; slot < 2; ++slot)
      cutlass::arch::ClusterBarrier::wait(&smem.barrier[slot], phase[slot]);
    ihc_tmem_fence_before_sync();
  }
  __syncthreads();
  ihc_tmem_fence_after_sync();
#pragma unroll
  for (int row_iter = 0; row_iter < kRowsPerThread; ++row_iter) {
    constexpr int kWidth = kVecsPerTile < 32 ? kVecsPerTile : 32;
    float total = sq[row_iter];
#pragma unroll
    for (int mask = kWidth / 2; mask > 0; mask /= 2)
      total += __shfl_xor_sync(0xffffffff, total, mask);
    if (tid % kVecsPerTile == 0)
      smem.sq[(row_iter * kThreadsPerBlock + tid) / kVecsPerTile] = total;
  }
  __syncthreads();
  if (tid < 128) {
    // Each warp loads one 32-datapath TMEM subpartition.
    auto tAccAll = cute::make_tensor(
        cute::make_tmem_ptr<float>(smem.tmem),
        cute::make_layout(
            cute::make_shape(cute::Int<128>{}, cute::Int<kAccumulatorGroups / 2 * 8 * kParts>{}),
            cute::make_stride(cute::TMEM::DP<float>{}, cute::_1{})));
    auto tiled_t2r = cute::make_tmem_copy(cute::SM100_TMEM_LOAD_32dp32b8x{}, tAccAll);
    auto thr_t2r = tiled_t2r.get_slice(tid);
    auto tSrc = thr_t2r.partition_S(tAccAll);
    auto tDst = cute::make_fragment_like<float>(thr_t2r.partition_D(tAccAll));
    cute::copy(tiled_t2r, tSrc, tDst);
    cutlass::arch::fence_view_async_tmem_load();
    // TMEM columns repeat the eight projection channels for each part and group.
    float projection[8] = {};
#pragma unroll
    for (int group_part = 0; group_part < cute::size<2>(tDst); ++group_part) {
#pragma unroll
      for (int proj = 0; proj < 8; ++proj) {
        projection[proj] += tDst(proj, 0, group_part);
      }
    }
#pragma unroll
    for (int proj = 0; proj < 8; ++proj) {
      projection[proj] += __shfl_xor_sync(0xffffffff, projection[proj], kTmemHalfSubpartition);
    }
    const int row = warp * kTmemHalfSubpartition + lane;
    if (lane < kTmemHalfSubpartition) {
#pragma unroll
      for (int proj = 0; proj < 8; ++proj) smem.projection[row][proj] = projection[proj];
    }
    ihc_tmem_fence_before_sync();
  }
  __syncthreads();
  if (tid < 32) {
    ihc_tmem_fence_after_sync();
    cute::TMEM::Allocator1Sm alloc;
    alloc.free(smem.tmem, kTmemColumns);
  }
  cluster.sync();
  if (rank == 0 && tid < valid) {
    float projection[8] = {}, total = 0;
#pragma unroll
    for (int peer_rank = 0; peer_rank < kBlocks; ++peer_rank) {
      const auto* remote = cluster.map_shared_rank(&smem, peer_rank);
      total += remote->sq[tid];
#pragma unroll
      for (int proj = 0; proj < 8; ++proj) projection[proj] += remote->projection[tid][proj];
    }
    const float inv = rsqrtf_ftz(total * (1.f / (4 * kHiddenDim)) + norm_eps);
#pragma unroll
    for (int channel = 0; channel < 4; ++channel) {
      smem.gate[tid][channel] =
          sigmoid(hc_scale_ptr[0] * (projection[channel] * inv) + hc_base_ptr[channel]) + hc_eps;
      H_post_out_ptr[(base + tid) * 4 + channel] =
          magnitude * sigmoid(hc_scale_ptr[1] * (projection[channel + 4] * inv) +
                              hc_base_ptr[channel + 4]) +
          hc_eps;
    }
  }
  cluster.sync();
  const auto* root = cluster.map_shared_rank(&smem, 0);
#pragma unroll 1
  for (int row = warp; row < valid; row += 8) {
    constexpr int kChunks = kSlice / (32 * kElementsPerThread);
    const auto gates = load<float, 4>(&root->gate[row][0]);
    float total = 0;
#pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      const int col = rank * kSlice + (chunk * 32 + lane) * kElementsPerThread;
      vec_t<float, kElementsPerThread> output{};
      auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
#pragma unroll
      for (int channel = 0; channel < 4; ++channel) {
        const auto in = to<float>(load<__nv_bfloat16, kElementsPerThread>(
            y_ptr + int64_t(base + row) * 4 * kHiddenDim + channel * kHiddenDim + col));
        const auto* in2 = reinterpret_cast<const float2*>(&in[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
          output_pairs[elem] =
              ihc_fma2(make_float2(gates[channel], gates[channel]), in2[elem], output_pairs[elem]);
      }
      const auto bf = to<__nv_bfloat162>(output);
      store(z_ptr + int64_t(base + row) * kHiddenDim + col, bf);
      if constexpr (kFuseRmsNorm) {
        output = to<float>(bf);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) total += output[elem] * output[elem];
      }
    }
    if constexpr (kFuseRmsNorm) {
      total = warp_reduce_sum_xor(total);
      if (lane == 0) smem.normsum[row] = total;
    }
  }
  if constexpr (kFuseRmsNorm) {
    cluster.sync();
    if (rank == 0 && tid < valid) {
      float total = 0;
#pragma unroll
      for (int peer_rank = 0; peer_rank < kBlocks; ++peer_rank)
        total += cluster.map_shared_rank(&smem, peer_rank)->normsum[tid];
      smem.normsum[tid] = rsqrtf_ftz(total * (1.f / kHiddenDim) + rms_eps);
    }
    cluster.sync();
#pragma unroll 1
    for (int row = warp; row < valid; row += 8) {
      const float inv = root->normsum[row];
#pragma unroll
      for (int chunk = 0; chunk < kSlice / (32 * kElementsPerThread); ++chunk) {
        const int col = rank * kSlice + (chunk * 32 + lane) * kElementsPerThread;
        auto output = to<float>(load<__nv_bfloat16, kElementsPerThread>(
            z_ptr + int64_t(base + row) * kHiddenDim + col));
        const auto rms_weights =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(rms_weight_ptr + col));
        auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
        const auto* weight_pairs = reinterpret_cast<const float2*>(&rms_weights[0]);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread / 2; ++elem)
          output_pairs[elem] =
              ihc_mul2(ihc_mul2(output_pairs[elem], make_float2(inv, inv)), weight_pairs[elem]);
        store(z_ptr + int64_t(base + row) * kHiddenDim + col, to<__nv_bfloat16>(output));
      }
    }
  }
  cluster.sync();

  if constexpr (kUsePDL) cudaTriggerProgrammaticLaunchCompletion();
}

constexpr int kThreadsPerWarpGroup = 128;
constexpr int kThreeWarpGroupThreads = 3 * kThreadsPerWarpGroup;
constexpr int kThreeWarpGroupHiddenDim = 4096;

// Per chunk, WG0 publishes BF16 post output before WG1/WG2 read it.
// Chunks use disjoint shared-memory offsets and stay live for the final mix.
__device__ __forceinline__ void ihc_three_wg_barrier() {
  constexpr int kBarrierId = 1;
  asm volatile("barrier.sync %0, %1;" ::"n"(kBarrierId), "n"(kThreeWarpGroupThreads) : "memory");
}

struct IhcPostPreThreeWarpGroupStorage {
  __align__(16) __nv_bfloat16 post_output[4][kThreeWarpGroupHiddenDim];
  float partial[9][kThreadsPerWarpGroup / 32];
  __align__(16) float pre_gates[4];
};

template <bool kUsePDL>
__global__ void __launch_bounds__(kThreeWarpGroupThreads, 2)
    fuse_ihc_post_pre_warpgroup_pipeline_kernel(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                                float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                                const __nv_bfloat16* residual_ptr,
                                                const float* H_post_in_ptr, const float* w_ptr,
                                                const float* hc_scale_ptr, const float* hc_base_ptr,
                                                float norm_eps, float hc_eps, float magnitude) {
  constexpr int kHiddenDim = kThreeWarpGroupHiddenDim;
  constexpr int kElementsPerThread = 8;
  constexpr int kChunkSize = kThreadsPerWarpGroup * kElementsPerThread;
  constexpr int kPostRegisters = 32;
  constexpr int kProjectionRegisters = 64;
  extern __shared__ __align__(16) unsigned char three_warp_storage[];
  auto& smem = *reinterpret_cast<IhcPostPreThreeWarpGroupStorage*>(three_warp_storage);
  const auto tid = threadIdx.x;
  const int wg = tid / kThreadsPerWarpGroup, wg_tid = tid % kThreadsPerWarpGroup;
  const int lane = wg_tid % 32, warp = wg_tid / 32;
  const int row = blockIdx.x;
  const int64_t row_offset = static_cast<int64_t>(row) * kHiddenDim;
  if constexpr (kUsePDL) cudaGridDependencySynchronize();
  if (wg == 0) {
    cutlass::arch::warpgroup_reg_dealloc<kPostRegisters>();
    float sq = 0.f;
#pragma unroll 1
    for (int chunk = 0; chunk < kHiddenDim; chunk += kChunkSize) {
      const int col = chunk + wg_tid * kElementsPerThread;
      const auto xa = to<float>(load<__nv_bfloat16, kElementsPerThread>(xa_ptr + row_offset + col));
#pragma unroll 1
      for (int channel = 0; channel < 4; ++channel) {
        const int64_t flat = row_offset * 4 + channel * kHiddenDim + col;
        const auto residual =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(residual_ptr + flat));
        const float gate = H_post_in_ptr[row * 4 + channel];
        vec_t<float, kElementsPerThread> output;
        auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
        const auto* xa_pairs = reinterpret_cast<const float2*>(&xa[0]);
        const auto* residual_pairs = reinterpret_cast<const float2*>(&residual[0]);
#pragma unroll
        for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
          output_pairs[pair_idx] =
              ihc_fma2(make_float2(gate, gate), xa_pairs[pair_idx], residual_pairs[pair_idx]);
        }
        const auto rounded = to<__nv_bfloat16>(output);
        store(y_ptr + flat, rounded);
        store(&smem.post_output[channel][col], rounded);
        const auto values = to<float>(rounded);
#pragma unroll
        for (int elem = 0; elem < kElementsPerThread; ++elem) sq += values[elem] * values[elem];
      }
      ihc_three_wg_barrier();
    }
    const float sum = warp_reduce_sum_xor(sq);
    if (lane == 0) smem.partial[8][warp] = sum;
  } else {
    cutlass::arch::warpgroup_reg_alloc<kProjectionRegisters>();
    float acc_dot[4] = {};
#pragma unroll 1
    for (int chunk = 0; chunk < kHiddenDim; chunk += kChunkSize) {
      const int col = chunk + wg_tid * kElementsPerThread;
      ihc_three_wg_barrier();
#pragma unroll 1
      for (int channel = 0; channel < 4; ++channel) {
        const auto values =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(&smem.post_output[channel][col]));
#pragma unroll
        for (int proj = 0; proj < 4; ++proj) {
          const int projection = (wg - 1) * 4 + proj;
          const auto weights =
              ihc_load_weight8<true>(w_ptr + (projection * 4 + channel) * kHiddenDim + col);
#pragma unroll
          for (int elem = 0; elem < kElementsPerThread; ++elem) {
            acc_dot[proj] += values[elem] * weights[elem];
          }
        }
      }
    }
#pragma unroll
    for (int proj = 0; proj < 4; ++proj) {
      const float sum = warp_reduce_sum_xor(acc_dot[proj]);
      if (lane == 0) smem.partial[(wg - 1) * 4 + proj][warp] = sum;
    }
    cutlass::arch::warpgroup_reg_dealloc<kPostRegisters>();
  }
  __syncthreads();
  if (tid < 4) {
    const int channel = tid;
    float pre = 0.f, post = 0.f, sq = 0.f;
#pragma unroll
    for (int warp_idx = 0; warp_idx < kThreadsPerWarpGroup / 32; ++warp_idx) {
      pre += smem.partial[channel][warp_idx];
      post += smem.partial[channel + 4][warp_idx];
      sq += smem.partial[8][warp_idx];
    }
    const float inv = rsqrtf_ftz(sq * (1.f / (4 * kHiddenDim)) + norm_eps);
    smem.pre_gates[channel] =
        sigmoid(hc_scale_ptr[0] * (pre * inv) + hc_base_ptr[channel]) + hc_eps;
    H_post_out_ptr[row * 4 + channel] =
        magnitude * sigmoid(hc_scale_ptr[1] * (post * inv) + hc_base_ptr[channel + 4]) + hc_eps;
  }
  __syncthreads();
  const auto gates = load<float, 4>(smem.pre_gates);
#pragma unroll
  for (int chunk = 0; chunk < kHiddenDim; chunk += kThreeWarpGroupThreads * kElementsPerThread) {
    const int col = chunk + tid * kElementsPerThread;
    if (col < kHiddenDim) {
      vec_t<float, kElementsPerThread> output = {};
      auto* output_pairs = reinterpret_cast<float2*>(&output[0]);
#pragma unroll
      for (int channel = 0; channel < 4; ++channel) {
        const auto values =
            to<float>(load<__nv_bfloat16, kElementsPerThread>(&smem.post_output[channel][col]));
        const auto* input_pairs = reinterpret_cast<const float2*>(&values[0]);
        const float2 gate = make_float2(gates[channel], gates[channel]);
#pragma unroll
        for (int pair_idx = 0; pair_idx < kElementsPerThread / 2; ++pair_idx) {
          output_pairs[pair_idx] = ihc_fma2(gate, input_pairs[pair_idx], output_pairs[pair_idx]);
        }
      }
      store(z_ptr + row_offset + col, to<__nv_bfloat16>(output));
    }
  }
  if constexpr (kUsePDL) cudaTriggerProgrammaticLaunchCompletion();
}

}  // namespace kernels

// Raise a kernel's dynamic-smem cap once per kernel instantiation; the driver
// call is not free and sits on the per-launch hot path otherwise. Each unique
// KernelT (i.e. each template instantiation) gets its own static.
template <size_t kSmem, typename KernelT>
static cudaError_t ihc_set_dynamic_smem_once(KernelT kernel) {
  static const cudaError_t status =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  return status;
}

struct LaunchPostPreSm100 {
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
    const bool post_gates_aligned =
        reinterpret_cast<uintptr_t>(H_post_in_ptr) % (4 * sizeof(float)) == 0;
    const int kRows2BatchMin = 2 * get_sm_count() + 1;
    const bool weights_aligned32 = (reinterpret_cast<uintptr_t>(w_ptr) & 31) == 0;
    if constexpr (kUsePDL && (!kFuseRmsNorm || kCastBfloatForNorm)) {
      constexpr int kUmmaMin = kHiddenDim == 3072 ? 8960 : 8192;
      if (num_batch >= kUmmaMin && weights_aligned32) {
        constexpr int kUmmaThreads = 256;
        constexpr int kUmmaBlocks = kernels::ihc_post_pre_cluster_size(kHiddenDim);
        auto kernel =
            kernels::fuse_ihc_post_pre_umma_kernel<4, kHiddenDim, 8, kUmmaThreads, kUsePDL,
                                                   kFuseRmsNorm, kCastBfloatForNorm, true, 8>;
        constexpr size_t kShared = sizeof(kernels::IhcPostPreUmmaStorage<128, 3>);
        const cudaError_t setup = ihc_set_dynamic_smem_once<kShared>(kernel);
        if (setup != cudaSuccess) return setup;
        cudaLaunchConfig_t umma_config{};
        umma_config.gridDim = dim3(((num_batch + 63) / 64) * kUmmaBlocks);
        umma_config.blockDim = dim3(kUmmaThreads);
        umma_config.dynamicSmemBytes = kShared;
        umma_config.stream = stream;
        cudaLaunchAttribute umma_attrs[2]{};
        umma_attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        umma_attrs[0].val.programmaticStreamSerializationAllowed = 1;
        umma_attrs[1].id = cudaLaunchAttributeClusterDimension;
        umma_attrs[1].val.clusterDim.x = kUmmaBlocks;
        umma_attrs[1].val.clusterDim.y = 1;
        umma_attrs[1].val.clusterDim.z = 1;
        umma_config.attrs = umma_attrs;
        umma_config.numAttrs = 2;
        return cudaLaunchKernelEx(&umma_config, kernel, y_ptr, z_ptr, H_post_out_ptr, xa_ptr,
                                  residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                  num_batch, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
      }
      if constexpr (kHiddenDim != 4096 || !kFuseRmsNorm) {
        constexpr int kMidBatchMin = kHiddenDim == 6144   ? kPostPre6144NonClusterBatchMin
                                     : kHiddenDim == 3072 ? (kFuseRmsNorm ? 48 : 72)
                                                          : 149;
        const int mid_batch_max = kHiddenDim == 3072 ? 4 * get_sm_count() : kRows2BatchMin - 1;
        if (num_batch >= kMidBatchMin && num_batch <= mid_batch_max && weights_aligned32 &&
            (kHiddenDim == kernels::kThreeWarpGroupHiddenDim || post_gates_aligned)) {
          constexpr int kMidBatchThreads = 384;
          cudaLaunchConfig_t mid_batch_config{};
          mid_batch_config.gridDim = dim3(num_batch);
          mid_batch_config.blockDim = dim3(kMidBatchThreads);
          mid_batch_config.stream = stream;
          cudaLaunchAttribute attr{};
          attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attr.val.programmaticStreamSerializationAllowed = 1;
          mid_batch_config.attrs = &attr;
          mid_batch_config.numAttrs = 1;
          if constexpr (kHiddenDim == kernels::kThreeWarpGroupHiddenDim) {
            static_assert(kMidBatchThreads == kernels::kThreeWarpGroupThreads);
            auto kernel = kernels::fuse_ihc_post_pre_warpgroup_pipeline_kernel<kUsePDL>;
            constexpr size_t kShared = sizeof(kernels::IhcPostPreThreeWarpGroupStorage);
            const cudaError_t setup = ihc_set_dynamic_smem_once<kShared>(kernel);
            if (setup != cudaSuccess) return setup;
            mid_batch_config.dynamicSmemBytes = kShared;
            return cudaLaunchKernelEx(&mid_batch_config, kernel, y_ptr, z_ptr, H_post_out_ptr,
                                      xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
                                      hc_base_ptr, norm_eps, hc_eps, magnitude);
          } else {
            constexpr int kMinBlocksPerSm = kHiddenDim == 6144 ? 1 : 2;
            auto kernel = kernels::fuse_ihc_post_pre_retained_kernel<
                4, kHiddenDim, kPostPreElementsPerThread, kMidBatchThreads, kUsePDL, kFuseRmsNorm,
                kCastBfloatForNorm, true, true, kMinBlocksPerSm>;
            return cudaLaunchKernelEx(&mid_batch_config, kernel, y_ptr, z_ptr, H_post_out_ptr,
                                      xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr,
                                      hc_base_ptr, num_batch, norm_eps, hc_eps, magnitude,
                                      rms_weight_ptr, rms_eps);
          }
        }
      }
    }
    return launch_fuse_ihc_post_pre_generic<kHiddenDim, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL>(
        num_batch, stream, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr,
        hc_scale_ptr, hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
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
  return dispatch_fuse_ihc_post_pre(LaunchPostPreSm100{}, y_ptr, z_ptr, H_post_out_ptr, xa_ptr,
                                    residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr,
                                    num_batch, hc_mult, hidden_dim, norm_eps, hc_eps, magnitude,
                                    stream, rms_weight_ptr, rms_eps, cast_bfloat_for_norm, use_pdl);
}

}  // namespace iHC
}  // namespace hpc
