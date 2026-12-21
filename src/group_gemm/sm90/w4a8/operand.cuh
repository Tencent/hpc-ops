// Copyright (C) 2026 Tencent.
// decode_fp4x8 is adapted from vllm-project/humming bb9f595d3,
// include/humming/datatype/dequant_fused.cuh (Apache-2.0).
// Only the local MXFP4-to-E4M3 LUT decode is retained; no Humming runtime is used.

#ifndef SRC_GROUP_GEMM_SM90_W4A8_OPERAND_CUH_
#define SRC_GROUP_GEMM_SM90_W4A8_OPERAND_CUH_

#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "src/group_gemm/sm90/cp_async/common.cuh"
#include "src/group_gemm/sm90/w4a8/config.h"
#include "src/utils/tma.cuh"

namespace hpc {
namespace group_gemm_cp_async {
namespace w4a8_detail {

__device__ __forceinline__ void copy_weight_16(void *destination, const void *source) {
  const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(destination));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(shared), "l"(source) : "memory");
}

// Global W: int32[E,K/64,8*N], relative: uint8[E,K/32,N]. n_base and
// k_base are element coordinates. Tile N/K have no tails in the H20 contract.
// Paired gate/up uses n_base=tile_n*TileN/2 and virtual [gate(TileN/2),up(TileN/2)];
// only global loads are remapped. Shared layout and local decode are unchanged.
// Shared W: [2][TileN/64][128][uint4]. Relative physical layout is
// [E,K128,N64,warp4,lane_group8,K32_4,rowpair2]; shared keeps one K128 tile.
// The caller commits/waits cp.async together with its activation/AS stage.
template <class Config, bool kPairedGateUp>
__device__ __forceinline__ void issue_weight_stage(uint8_t *shared_weight, uint8_t *shared_relative,
                                                   const int32_t *weight, const uint8_t *relative,
                                                   int expert, int n_base, int k_base, int n, int k,
                                                   int thread) {
  static_assert(!kPairedGateUp || Config::kTileN == 256 || Config::kTileN == 512);
  const int local_thread = thread % 128;
  const int warpgroup = thread / 128;
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
#pragma unroll
    for (int panel = 0; panel < Config::kPanelsPerWarpGroup; ++panel) {
      const int tile = warpgroup + panel * Config::kWarpGroups;
      const int64_t row = static_cast<int64_t>(expert) * (k / 64) + k_base / 64 + plane;
      int column = tile * 64;
      if constexpr (kPairedGateUp)
        column = (tile % (Config::kTileN / 128)) * 64 + (tile / (Config::kTileN / 128)) * (n / 2);
      const auto *source =
          weight + row * n * 8 + static_cast<int64_t>(n_base + column) * 8 + local_thread * 4;
      const int offset = ((plane * (Config::kTileN / 64) + tile) * 128 + local_thread) * 16;
      copy_weight_16(shared_weight + offset, source);
    }
  }
#pragma unroll
  for (int unit = thread; unit < Config::kRelativeStageBytes / 16; unit += Config::kThreads) {
    const int byte = unit * 16;
    int64_t source_byte = byte;
    if constexpr (kPairedGateUp) {
      constexpr int kHalfTileBytes = 2 * Config::kTileN;
      source_byte = byte % kHalfTileBytes + static_cast<int64_t>(byte / kHalfTileBytes) * n * 2;
    }
    const int64_t row = static_cast<int64_t>(expert) * (k / 128) + k_base / 128;
    copy_weight_16(shared_relative + byte,
                   relative + row * n * 4 + static_cast<int64_t>(n_base) * 4 + source_byte);
  }
}

// Variant of issue_weight_stage using pre-hoisted per-task weight/scale base pointers.
// Keeps K-loop address arithmetic minimal (no expert/n_base multiply or k_base shift) so
// tight-register M=8 W13 kernels remain spill-free and preserve 4-5 CTAs/SM occupancy.
template <class Config, bool kPairedGateUp>
__device__ __forceinline__ void issue_weight_stage_hoisted(uint8_t *shared_weight,
                                                           uint8_t *shared_relative,
                                                           const int32_t *weight_task_base,
                                                           const uint8_t *relative_task_base,
                                                           int tile, int n, int thread) {
  static_assert(!kPairedGateUp || Config::kTileN == 256 || Config::kTileN == 512);
  const int local_thread = thread % 128;
  const int warpgroup = thread / 128;
  const int64_t plane_stride = static_cast<int64_t>(n) * 8;
  const int32_t *k_weight =
      weight_task_base + static_cast<int64_t>(tile * 2) * plane_stride + local_thread * 4;
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
    const int32_t *plane_ptr = k_weight + plane * plane_stride;
#pragma unroll
    for (int panel = 0; panel < Config::kPanelsPerWarpGroup; ++panel) {
      const int col_tile = warpgroup + panel * Config::kWarpGroups;
      int column = col_tile * 64;
      if constexpr (kPairedGateUp)
        column = (col_tile % (Config::kTileN / 128)) * 64 +
                 (col_tile / (Config::kTileN / 128)) * (n / 2);
      const int offset = ((plane * (Config::kTileN / 64) + col_tile) * 128 + local_thread) * 16;
      copy_weight_16(shared_weight + offset, plane_ptr + static_cast<int64_t>(column) * 8);
    }
  }
  const uint8_t *k_rel = relative_task_base + static_cast<int64_t>(tile) * n * 4;
#pragma unroll
  for (int unit = thread; unit < Config::kRelativeStageBytes / 16; unit += Config::kThreads) {
    const int byte = unit * 16;
    int64_t source_byte = byte;
    if constexpr (kPairedGateUp) {
      constexpr int kHalfTileBytes = 2 * Config::kTileN;
      source_byte = byte % kHalfTileBytes + static_cast<int64_t>(byte / kHalfTileBytes) * n * 2;
    }
    copy_weight_16(shared_relative + byte, k_rel + source_byte);
  }
}

// The magnitude nibbles remain in fragment order. Their signs were interleaved
// offline so two PRMT and two sign merges form eight E4M3 values, including
// signed zero. exponent is the strict relative E8M0 byte in [1,12].
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t res;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(s));
  return res;
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ uint2 decode_fp4x8(uint32_t packed, uint32_t exponent) {
  const uint32_t table_lo = exponent * 0x08080800u + 0x0c080000u;
  const uint32_t table_hi = exponent * 0x08080808u + 0x1c181410u;
  const uint32_t selectors = packed & 0x77777777u;
  uint32_t sel256;
  asm("mov.u32 %0, 0x100;" : "=r"(sel256));
  uint32_t selectors_hi;
  asm("dp2a.lo.u32.u32 %0, %1, %2, 0;" : "=r"(selectors_hi) : "r"(selectors), "r"(sel256));
  const uint32_t mag_lo = prmt_b32(table_lo, table_hi, selectors);
  const uint32_t mag_hi = prmt_b32(table_lo, table_hi, selectors_hi);
  return {lop3_and_or(packed << 4, 0x80808080u, mag_lo),
          lop3_and_or(packed, 0x80808080u, mag_hi)};
}

// One logical N64 panel for the calling warpgroup, across the complete K128.
// Fragment shape is (16,1,4), so each K32 slice is a rank-2 MMA A operand.
// kPanel is the compile-time fragment repetition, not the physical N64 index.
template <class Config, int kPanel, bool kCached, class Fragment, class Issue = decltype(nullptr)>
__device__ __forceinline__ void decode_weight_panel(const uint8_t *shared_weight,
                                                    const uint8_t *shared_relative,
                                                    Fragment &fragment, int thread,
                                                    const uint32_t *cached,
                                                    const Issue &issue = nullptr) {
  static_assert(kPanel >= 0 && kPanel < Config::kPanelsPerWarpGroup);
  constexpr bool kIssuePerSlice = !std::is_same_v<Issue, decltype(nullptr)>;
  constexpr bool kVectorScales = Config::kTileM == 40 || (kIssuePerSlice && Config::kTileM < 64);
  auto registers = cute::recast<uint32_t>(fragment);
  const int local_thread = thread % 128;
  const int tile = thread / 128 + kPanel * Config::kWarpGroups;
  const int scale_pair = (local_thread / 32) * 8 + (local_thread % 32) / 4;
  const uint32_t scale_address = static_cast<uint32_t>(
      __cvta_generic_to_shared(shared_relative + tile * 256 + scale_pair * 8));
  [[maybe_unused]] uint2 scale_words;
  if constexpr (kVectorScales) {
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                 : "=r"(scale_words.x), "=r"(scale_words.y)
                 : "r"(scale_address)
                 : "memory");
  }
  auto decode_plane = [&](auto plane_index) {
    const int plane = plane_index;
    uint4 packed;
    if constexpr (kCached)
      packed = {cached[plane * 4], cached[plane * 4 + 1], cached[plane * 4 + 2],
                cached[plane * 4 + 3]};
    else
      packed = reinterpret_cast<const uint4 *>(
          shared_weight)[(plane * (Config::kTileN / 64) + tile) * 128 + local_thread];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    auto decode_slice = [&](auto half_index) {
      constexpr int half = decltype(half_index)::value;
      const int ik = plane * 2 + half;
      uint32_t scale0, scale1;
      if constexpr (kVectorScales) {
        const uint32_t word = (plane == 0 ? scale_words.x : scale_words.y);
        if constexpr (half == 0) {
          scale0 = __dp4a(word, 0x00000001u, 0u);
          scale1 = __dp4a(word, 0x00000100u, 0u);
        } else {
          scale0 = __dp4a(word, 0x00010000u, 0u);
          scale1 = __dp4a(word, 0x01000000u, 0u);
        }
      } else {
        // Keep the scale lifetime local to this K32 slice.
        uint16_t scale_pair_value;
        asm volatile("ld.shared.u16 %0, [%1];"
                     : "=h"(scale_pair_value)
                     : "r"(scale_address + ik * 2)
                     : "memory");
        const uint32_t pair_u32 = scale_pair_value;
        scale0 = __dp4a(pair_u32, 0x00000001u, 0u);
        scale1 = __dp4a(pair_u32, 0x00000100u, 0u);
      }
      const uint2 first = decode_fp4x8(words[half * 2], scale0);
      const uint2 second = decode_fp4x8(words[half * 2 + 1], scale1);
      registers(0, 0, ik) = first.x;
      registers(1, 0, ik) = second.x;
      registers(2, 0, ik) = first.y;
      registers(3, 0, ik) = second.y;
      if constexpr (kIssuePerSlice) {
        issue(cute::Int<decltype(plane_index)::value * 2 + half>{});
      }
    };
    cute::for_each(cute::make_seq<2>{}, decode_slice);
  };
  cute::for_each(cute::make_seq<2>{}, decode_plane);
}

// Small-M activation paths move four adjacent FP32 scales per 16-byte copy.
template <int kGroups, bool kExplicitSourceSize>
__device__ __forceinline__ void issue_activation_scale_vector(float *shared_scale,
                                                              const float *x_scale, int row,
                                                              int source_row, int group,
                                                              int source_bytes = 16) {
  static_assert(kGroups % 4 == 0);
  const auto *src = x_scale + static_cast<int64_t>(source_row) * kGroups + group;
  const auto dst =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_scale + row * kGroups + group));
  if constexpr (kExplicitSourceSize) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(dst), "l"(src), "r"(source_bytes)
                 : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(src) : "memory");
  }
}

// This is the existing hpc scatter-copy geometry, with source rows cached once
// per output tile and one co-staged FP32 g128 scale for each activation row.
// Weight loading/decoding is the only new arithmetic operand policy.
template <class Config, int kScalesPerRow = 0, bool kZeroFill = true, class ActivationCopy,
          class SourceRows>
__device__ __forceinline__ void issue_w4a8_activation(ActivationCopy &destination,
                                                      float *shared_scale, const uint8_t *x,
                                                      const float *x_scale,
                                                      const SourceRows &sources, int scale_source,
                                                      int k_base, int k, int stage) {
  constexpr int kThreadsPerRow = Config::kTileK / 16;
  constexpr int kRowsPerIteration = 128 / kThreadsPerRow;
  constexpr int kIterations = (Config::kTileM + kRowsPerIteration - 1) / kRowsPerIteration;
  const int local_row = threadIdx.x / kThreadsPerRow;
  const int local_k = threadIdx.x % kThreadsPerRow * 16;
#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int row = iteration * kRowsPerIteration + local_row;
    if (row < Config::kTileM) {
      const int source = sources(iteration);
      const int valid_bytes = !kZeroFill || source >= 0 ? 16 : 0;
      const int source_row = !kZeroFill || source >= 0 ? source : 0;
      const int64_t offset = static_cast<int64_t>(source_row) * k + k_base + local_k;
      void *target = &destination(cute::Int<0>{}, iteration, cute::Int<0>{}, stage);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :
                   : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(target))), "l"(x + offset),
                     "r"(valid_bytes)
                   : "memory");
    }
  }
  if (threadIdx.x < Config::kTileM) {
    const int row = threadIdx.x;
    const int source = scale_source;
    if constexpr (kScalesPerRow != 0) {
      if (k_base == 0) {
        // Stage 0 gathers the whole g128 scale row. Padded routes copy zeros.
#pragma unroll
        for (int group = 0; group < kScalesPerRow; group += 4) {
          issue_activation_scale_vector<kScalesPerRow, true>(
              shared_scale, x_scale, row, !kZeroFill || source >= 0 ? source : 0, group,
              !kZeroFill || source >= 0 ? 16 : 0);
        }
      }
    } else {
      const int64_t offset =
          static_cast<int64_t>(source >= 0 ? source : 0) * (k / 128) + k_base / 128;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                   :
                   : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared_scale + row))),
                     "l"(x_scale + offset), "r"(source >= 0 ? 4 : 0)
                   : "memory");
    }
  }
}

template <class Config, int kWidth, class Copy>
__device__ __forceinline__ void issue_warp_gather_activation(Copy &destination, float *shared_scale,
                                                             const uint8_t *x, const float *x_scale,
                                                             int source, int tile, int stage) {
  constexpr int kLanesPerRow = Config::kTileK / 16;
  constexpr int kScaleGroups = kWidth / 128;
  constexpr int kScaleVectors = kScaleGroups / 4;
  static_assert(Config::kTileM * kLanesPerRow <= 128 && Config::kTileK == 128);
  static_assert(kWidth % 512 == 0 && kScaleVectors <= kLanesPerRow);
  if (threadIdx.x < Config::kTileM * kLanesPerRow) {
    const int lane = threadIdx.x % kLanesPerRow;
    const int safe_source = source >= 0 ? source : 0;
    const int source_bytes = source >= 0 ? 16 : 0;
    const int64_t offset =
        static_cast<int64_t>(safe_source) * kWidth + tile * Config::kTileK + lane * 16;
    void *target = &destination(cute::Int<0>{}, cute::Int<0>{}, cute::Int<0>{}, stage);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(target))), "l"(x + offset),
                   "r"(source_bytes)
                 : "memory");
    // The first lanes of each row load all activation scales in the initial group.
    if (tile == 0 && lane < kScaleVectors) {
      const int row = threadIdx.x / kLanesPerRow;
      issue_activation_scale_vector<kScaleGroups, true>(shared_scale, x_scale, row, safe_source,
                                                        lane * 4, source_bytes);
    }
  }
}

// Copy only the rows consumed by MMA and load their scales alongside the first K tile.
template <class Config, int kMathM, int kWidth, class Copy>
__device__ __forceinline__ void issue_grouped_math_rows_activation(
    Copy &destination, float *shared_scale, const uint8_t *x, const float *x_scale, int source,
    int row_base, int remaining_rows, int tile, int stage) {
  constexpr int kM = Config::kTileM;
  constexpr int kK = Config::kTileK;
  constexpr int kLanesPerRow = kK / 16;
  constexpr int kScaleGroups = kWidth / 128;
  constexpr int kScaleVectors = kScaleGroups / 4;
  static_assert((kMathM == 8 || kMathM == 16) && kMathM <= kM);
  static_assert(kK == 128 && kWidth % 512 == 0);
  // The A destination still uses the planned CTA tile and its stage stride.
  if (threadIdx.x < kMathM * kLanesPerRow) {
    const int column = threadIdx.x % kLanesPerRow * 16;
    const int64_t offset = static_cast<int64_t>(source) * kWidth + tile * kK + column;
    void *target = &destination(cute::Int<0>{}, 0, cute::Int<0>{}, stage);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(target))), "l"(x + offset)
                 : "memory");
  }
  if (tile == 0 && threadIdx.x < kMathM * kScaleVectors) {
    const int row = threadIdx.x % kMathM;
    const int group = threadIdx.x / kMathM * 4;
    const int scale_row = row_base + min(row, remaining_rows - 1);
    issue_activation_scale_vector<kScaleGroups, false>(shared_scale, x_scale, row, scale_row,
                                                       group);
  }
}

}  // namespace w4a8_detail

namespace kernels {

// cp.async stages for gathered W13 and contiguous W2 operands.
template <class Config, bool kGather, KernelSchedule Schedule>
struct W4A8CpAsyncPipeline {
  static constexpr int kM = Config::kTileM;
  static constexpr int kN = Config::kTileN;
  static constexpr int kK = Config::kTileK;
  static constexpr bool kPairedGateUp = kGather && kN >= 256;
  static constexpr bool kPrefetchCommon = Schedule.prefetch_common_scale;
  static constexpr bool kVectorAS = Schedule.activation == ActivationLoad::kGroupedRowScales;
  static constexpr bool kGroupedMathRows = Schedule.activation == ActivationLoad::kGroupedMathRows;
  static constexpr bool kIndexedRowScales =
      Schedule.activation == ActivationLoad::kIndexedRowScales;
  static constexpr bool kWarpGather = Schedule.activation == ActivationLoad::kWarpGatherRowScales;
  static constexpr int kScaleGroups = Schedule.fixed_k / 128;

  template <class Sources>
  __device__ __forceinline__ static void map_rows(Sources &activation_sources, int &scale_source,
                                                  int *shared_sources,
                                                  const int *__restrict__ row_indices,
                                                  int source_rows, int row_base, int tile_m,
                                                  int valid_rows) {
    using namespace cute;  // NOLINT
    constexpr int kRowsPerCopy = 128 / (kK / 16);
    constexpr int kSourceIterations = (kM + kRowsPerCopy - 1) / kRowsPerCopy;
    if constexpr (!kGather && (kM == 8 || ((kVectorAS || kGroupedMathRows) && kM == 16))) {
      // W2 rows are already grouped, so each copy thread can derive its source.
      static_assert(kSourceIterations == 1 && Config::kThreads == 128);
      const int remaining_rows = valid_rows - tile_m * kM;
      const auto source_for_row = [&](int row) {
        // Real tasks have a nonempty M tile. Only padded rows are redirected.
        if constexpr (kVectorAS || kGroupedMathRows) return row_base + min(row, remaining_rows - 1);
        const int source = row_base + row;
        return row < kM && row < remaining_rows && source >= 0 && source < source_rows ? source
                                                                                       : -1;
      };
      activation_sources(Int<0>{}) = source_for_row(threadIdx.x / (kK / 16));
      scale_source = source_for_row(threadIdx.x);
    } else if constexpr (kWarpGather) {
      constexpr int kLanesPerRow = kK / 16;
      constexpr int kRowsPerWarp = 32 / kLanesPerRow;
      static_assert(kSourceIterations == 1 && kM % kRowsPerWarp == 0);
      int copy_source = -1;
      if (threadIdx.x < kM * kLanesPerRow) {
        const int lane = threadIdx.x % 32;
        const int row = threadIdx.x / 32 * kRowsPerWarp + lane;
        int gathered = -1;
        if (lane < kRowsPerWarp && tile_m * kM + row < valid_rows) {
          const int source = row_indices[row_base + row];
          if (source >= 0 && source < source_rows) gathered = source;
        }
        // Each copy warp broadcasts four row indices to its eight-lane K128 groups.
        copy_source = __shfl_sync(0xffffffffu, gathered, lane / kLanesPerRow);
      }
      activation_sources(Int<0>{}) = copy_source;
    } else {
      for (int row = threadIdx.x; row < kM; row += Config::kThreads) {
        const bool valid = tile_m * kM + row < valid_rows;
        int source = valid ? row_base + row : -1;
        if constexpr (kGather) source = valid ? row_indices[source] : -1;
        shared_sources[row] = source >= 0 && source < source_rows ? source : -1;
      }
      __syncthreads();
      if (threadIdx.x < 128) {
#pragma unroll
        for (int iteration = 0; iteration < kSourceIterations; ++iteration) {
          const int row = iteration * kRowsPerCopy + threadIdx.x / (kK / 16);
          activation_sources(iteration) = row < kM ? shared_sources[row] : -1;
        }
      }
      scale_source = threadIdx.x < kM ? shared_sources[threadIdx.x] : -1;
    }
  }

  template <int kMathM, bool kHoistWeightBase = false, class Destination, class Sources>
  __device__ __forceinline__ static void prefetch(
      Destination &a_destination, Sources &activation_sources, int scale_source,
      const uint8_t *__restrict__ input, const float *__restrict__ input_scale,
      const int32_t *__restrict__ weight, const uint8_t *__restrict__ relative,
      const float *__restrict__ common_scale, uint8_t *shared_w, uint8_t *shared_relative,
      float *shared_scales, int *shared_sources, int expert, int row_base, int remaining_rows,
      int n_base, int n, int k, int num_k, int tile, int stage) {
    using namespace cute;  // NOLINT
    auto *tile_common = reinterpret_cast<float *>(shared_sources + kM);
    if (tile < num_k) {
      // The activation copy layout is the original 128-thread hpc layout.
      if (threadIdx.x < 128) {
        if constexpr (kGroupedMathRows) {
          w4a8_detail::issue_grouped_math_rows_activation<Config, kMathM, Schedule.fixed_k>(
              a_destination, shared_scales, input, input_scale, activation_sources(Int<0>{}),
              row_base, remaining_rows, tile, stage);
        } else if constexpr (kVectorAS) {
          w4a8_detail::issue_w4a8_activation<Config, kScaleGroups, false>(
              a_destination, shared_scales, input, input_scale, activation_sources, scale_source,
              tile * kK, k, stage);
        } else if constexpr (kWarpGather) {
          w4a8_detail::issue_warp_gather_activation<Config, Schedule.fixed_k>(
              a_destination, shared_scales, input, input_scale, activation_sources(Int<0>{}), tile,
              stage);
        } else if constexpr (kIndexedRowScales) {
          w4a8_detail::issue_w4a8_activation<Config, kScaleGroups>(
              a_destination, shared_scales, input, input_scale, activation_sources, scale_source,
              tile * kK, k, stage);
        } else {
          w4a8_detail::issue_w4a8_activation<Config>(a_destination, shared_scales + stage * kM,
                                                     input, input_scale, activation_sources,
                                                     scale_source, tile * kK, k, stage);
        }
      }
      if constexpr (kHoistWeightBase) {
        w4a8_detail::issue_weight_stage_hoisted<Config, kPairedGateUp>(
            shared_w + stage * Config::kPackedStageBytes,
            shared_relative + stage * Config::kRelativeStageBytes, weight, relative, tile, n,
            threadIdx.x);
      } else {
        w4a8_detail::issue_weight_stage<Config, kPairedGateUp>(
            shared_w + stage * Config::kPackedStageBytes,
            shared_relative + stage * Config::kRelativeStageBytes, weight, relative, expert, n_base,
            tile * kK, n, k, threadIdx.x);
      }
    }
    if constexpr (kPrefetchCommon) {
      const int column = threadIdx.x;
      if (tile == 0 && column < kN) {
        int weight_column = column;
        if constexpr (kPairedGateUp) {
          constexpr int kHalfN = kN / 2;
          weight_column = column % kHalfN + (column / kHalfN) * (n / 2);
        }
        const float *src = common_scale + static_cast<int64_t>(expert) * n + n_base + weight_column;
        const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(tile_common + column));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(dst), "l"(src) : "memory");
      }
    }
    // Empty commits keep the same group count in the final pipeline drain.
    cp_async_fence();
  }
};

// TMA loads contiguous activation and its scales. The packed weights and
// relative exponents join the same stage barrier through cp.async bulk copies.
template <class Config, KernelSchedule Schedule, class TmaA, class TmaAS,
          bool kPairedGateUp = false>
struct W4A8TmaPipeline {
  using Tin = typename Config::Tin;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  static constexpr int kM = Config::kTileM;
  static constexpr int kN = Config::kTileN;
  static constexpr int kK = Config::kTileK;
  static constexpr int kStages = Config::kStage;
  static constexpr int kScaleGroups = Schedule.fixed_k / 128;
  static constexpr bool kRingChunk4 = Schedule.activation == ActivationLoad::kTmaRingChunk4;
  static constexpr bool kRing = Schedule.activation == ActivationLoad::kTmaRing || kRingChunk4;
  // At M<64, each expert usually spans 1 M-tile (streaming weights, reused A);
  // at M==64, experts span 2-4 M-tiles so weights benefit from L2 retention and tight reg count.
  static constexpr bool kStreamWeights = kM < 64;

  const TmaA &tma_a;
  const TmaAS &tma_as;
  Tin *shared_a;
  uint8_t *shared_w;
  uint8_t *shared_relative;
  float *shared_scales;
  uint64_t *ready;
  const int32_t *weight;
  const uint8_t *relative;
  int source_rows;
  int n;
  int k;
  int num_k;
  int phase = 0;

  __device__ __forceinline__ void initialize() const {
    if (threadIdx.x < kStages) {
      Barrier::init(ready + threadIdx.x, 1);
      cutlass::arch::fence_view_async_shared();
    }
    __syncthreads();
  }

  __device__ __forceinline__ void prefetch_task(const int4 *task_map, const int *cu_seqlens,
                                                int task_map_len, int task_id, int begin,
                                                int end) const {
    if constexpr (kStreamWeights) {
      if (threadIdx.x >= 32 || !cute::elect_one_sync() || task_id >= task_map_len) return;
      const int4 task = task_map[task_id];
      if (task.x < 0) return;
      const int expert = task.x;
      const int col = task.z * (kPairedGateUp ? kN / 2 : kN);
      const int32_t *w_base =
          weight + static_cast<int64_t>(expert) * (k / 64) * n * 8 + static_cast<int64_t>(col) * 8;
      const uint8_t *r_base =
          relative + static_cast<int64_t>(expert) * num_k * n * 4 + static_cast<int64_t>(col) * 4;
      load_tiles(expert, cu_seqlens[expert] + task.y * kM, col, w_base, r_base, begin, end);
    } else {
      if (threadIdx.x != 0 || task_id >= task_map_len) return;
      const int4 task = task_map[task_id];
      if (task.x < 0) return;
      const int col = task.z * (kPairedGateUp ? kN / 2 : kN);
      load_tiles(task.x, cu_seqlens[task.x] + task.y * kM, col, nullptr, nullptr, begin, end);
    }
  }

  __device__ __forceinline__ void wait(int stage) const { Barrier::wait(ready + stage, phase); }

  __device__ __forceinline__ void finish_stage(int expert, int row, int col,
                                               const int32_t *w_base, const uint8_t *r_base,
                                               int tile, int stage) {
    if constexpr (kRing) {
      if (tile + kStages < num_k) {
        // All warpgroups completed LDS and WGMMA reads of this stage.
        __syncthreads();
        if constexpr (kStreamWeights) {
          if (threadIdx.x < 32 && cute::elect_one_sync())
            load_tiles(expert, row, col, w_base, r_base, tile + kStages, tile + kStages + 1);
        } else {
          if (threadIdx.x == 0)
            load_tiles(expert, row, col, nullptr, nullptr, tile + kStages, tile + kStages + 1);
        }
      }
      phase ^= stage == kStages - 1;
    }
  }

  __device__ __forceinline__ void finish_task() {
    if constexpr (!kRing) phase ^= 1;
  }

 private:
  __device__ __forceinline__ static void bulk_copy_weight(void *smem_ptr, const void *gmem_ptr,
                                                          int bytes, const uint64_t *bar_ptr) {
    if constexpr (kStreamWeights) {
      constexpr auto kWeightHint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
      cp_async_g2s_hint(smem_ptr, gmem_ptr, bytes, bar_ptr, kWeightHint);
    } else {
      cp_async_g2s(smem_ptr, gmem_ptr, bytes, bar_ptr);
    }
  }

  __device__ __forceinline__ void load_tiles(int expert, int row, int col, const int32_t *w_base,
                                             const uint8_t *r_base, int begin, int end) const {
    using namespace cute;  // NOLINT
    constexpr int kABytes = kM * kK * sizeof(Tin);
    constexpr int kASBytes = (kRingChunk4 ? kStages : kScaleGroups) * kM * sizeof(float);
    constexpr int kPlaneBytes = Config::kPackedStageBytes / 2;
    constexpr auto kActHint = static_cast<uint64_t>(
        kStreamWeights ? TMA::CacheHintSm90::EVICT_LAST : TMA::CacheHintSm90::EVICT_NORMAL);
    static_assert(cosize(typename Config::SmemLayoutA{}) == kABytes * kStages);
    static_assert(kStages * sizeof(uint64_t) <= kM * sizeof(int));
    if constexpr (kRing) {
      // The tensor-map copies target 128-byte-aligned shared addresses.
      static_assert(kABytes % 128 == 0 && kPlaneBytes % 128 == 0 &&
                    Config::kRelativeStageBytes % 128 == 0);
      static_assert((cosize(typename Config::SmemLayoutA{}) +
                     kStages * (Config::kPackedStageBytes + Config::kRelativeStageBytes)) %
                        128 ==
                    0);
      if constexpr (kRingChunk4) {
        static_assert(kStages == 4 && kASBytes % 128 == 0);
      } else {
        static_assert(kScaleGroups <= 256 && kM <= 256 && kScaleGroups * sizeof(float) % 16 == 0);
      }
    }
    auto a_coords = [&]() {
      if constexpr (Schedule.fixed_k != 0)
        return tma_a.get_tma_tensor(make_shape(source_rows, Int<Schedule.fixed_k>{}));
      else
        return tma_a.get_tma_tensor(make_shape(source_rows, k));
    }();
    for (int tile = begin; tile < end; ++tile) {
      const int stage = kRing ? tile % kStages : tile;
      auto *barrier = ready + stage;
      const bool load_scales = kRingChunk4 ? (stage == 0) : (tile == 0);
      Barrier::arrive_and_expect_tx(barrier, kABytes + Config::kPackedStageBytes +
                                                 Config::kRelativeStageBytes +
                                                 (load_scales ? kASBytes : 0));
      // The epilogue drops expert padding, including rows copied from the next expert.
      cute::apply(a_coords(row, tile * kK), [&](auto... coords) {
        SM90_TMA_LOAD::copy(tma_a.get_tma_descriptor(), barrier, kActHint,
                            shared_a + stage * kABytes / sizeof(Tin), coords...);
      });
      if (load_scales) {
        if constexpr (kRingChunk4) {
          auto as_coords = tma_as.get_tma_tensor(make_shape(num_k, source_rows));
          float *scale_dst = shared_scales + ((tile / kStages) & 1) * (kStages * kM);
          cute::apply(as_coords(tile, row), [&](auto... coords) {
            static_assert(sizeof...(coords) == 2);
            SM90_TMA_LOAD::copy(tma_as.get_tma_descriptor(), barrier, kActHint, scale_dst,
                                coords...);
          });
        } else if constexpr (kRing) {
          auto as_coords = tma_as.get_tma_tensor(make_shape(Int<kScaleGroups>{}, source_rows));
          cute::apply(as_coords(0, row), [&](auto... coords) {
            static_assert(sizeof...(coords) == 2);
            SM90_TMA_LOAD::copy(tma_as.get_tma_descriptor(), barrier, kActHint, shared_scales,
                                coords...);
          });
        } else {
          SM90_TMA_LOAD_1D::copy(tma_as.get_tma_descriptor(), barrier, kActHint, shared_scales,
                                 row * num_k);
        }
      }
      auto *packed = shared_w + stage * Config::kPackedStageBytes;
      auto *rel_dst = shared_relative + stage * Config::kRelativeStageBytes;
      const int32_t *weight_plane = [&]() {
        if constexpr (kStreamWeights)
          return w_base + static_cast<int64_t>(tile * 2) * n * 8;
        else
          return weight + (static_cast<int64_t>(expert) * (k / 64) + tile * 2) * n * 8 +
                 static_cast<int64_t>(col) * 8;
      }();
      if constexpr (kPairedGateUp) {
        constexpr int kHalfPlaneBytes = Config::kPackedStageBytes / 4;
        bulk_copy_weight(packed, weight_plane, kHalfPlaneBytes, barrier);
        bulk_copy_weight(packed + kHalfPlaneBytes, weight_plane + static_cast<int64_t>(n / 2) * 8,
                         kHalfPlaneBytes, barrier);
        bulk_copy_weight(packed + kPlaneBytes, weight_plane + static_cast<int64_t>(n) * 8,
                         kHalfPlaneBytes, barrier);
        bulk_copy_weight(packed + kPlaneBytes + kHalfPlaneBytes,
                         weight_plane + static_cast<int64_t>(n + n / 2) * 8, kHalfPlaneBytes,
                         barrier);
      } else {
        bulk_copy_weight(packed, weight_plane, kPlaneBytes, barrier);
        bulk_copy_weight(packed + kPlaneBytes, weight_plane + n * 8, kPlaneBytes, barrier);
      }
      // Compute relative-scale pointer after packed-weight copies to avoid extending register life.
      const uint8_t *weight_scale = [&]() {
        if constexpr (kStreamWeights)
          return r_base + static_cast<int64_t>(tile) * n * 4;
        else
          return relative + ((static_cast<int64_t>(expert) * num_k + tile) * n + col) * 4;
      }();
      if constexpr (kPairedGateUp) {
        constexpr int kHalfRelBytes = Config::kRelativeStageBytes / 2;
        bulk_copy_weight(rel_dst, weight_scale, kHalfRelBytes, barrier);
        bulk_copy_weight(rel_dst + kHalfRelBytes, weight_scale + static_cast<int64_t>(n) * 2,
                         kHalfRelBytes, barrier);
      } else {
        bulk_copy_weight(rel_dst, weight_scale, Config::kRelativeStageBytes, barrier);
      }
    }
  }
};

}  // namespace kernels
}  // namespace group_gemm_cp_async
}  // namespace hpc

#endif  // SRC_GROUP_GEMM_SM90_W4A8_OPERAND_CUH_
