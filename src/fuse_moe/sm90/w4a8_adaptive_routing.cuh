// Copyright (C) 2026 Tencent.

#ifndef SRC_FUSE_MOE_SM90_W4A8_ADAPTIVE_ROUTING_CUH_
#define SRC_FUSE_MOE_SM90_W4A8_ADAPTIVE_ROUTING_CUH_

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <type_traits>

#include "src/fuse_moe/fuse_moe_w4a8.h"

namespace hpc::fuse_moe::w4a8_kernels {

constexpr int kAdaptiveBaseTile = 16;
constexpr int kAdaptiveWideTile = 40;
constexpr int kAdaptiveLargeTile = 48;
constexpr int kAdaptiveNarrowGateTile = 8;
constexpr int kAdaptiveMaxExperts = 512;
constexpr int kAdaptiveMinRoutes = 1536;
constexpr int kAdaptiveMinRoutesPerExpert = 12;
constexpr int kRoutingThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kExpertsPerMapBlock = kRoutingThreads / kWarpSize;
constexpr unsigned kGatePrefixRadix = group_gemm_cp_async::w4a8_detail::kAdaptiveTileCountRadix;
constexpr int kNarrowMaxRoutesPerExpert = 4;
static_assert(kAdaptiveMaxExperts * (kNarrowMaxRoutesPerExpert + kAdaptiveNarrowGateTile - 1) /
                  kAdaptiveNarrowGateTile <
              kGatePrefixRadix);
static_assert(kAdaptiveMaxExperts * kNarrowMaxRoutesPerExpert < (1u << 12));

inline bool can_adapt_narrow_gate(const W4A8MoeShape &shape, int routes,
                                  const group_gemm_cp_async::W4A8GemmPlan &gate,
                                  const group_gemm_cp_async::W4A8GemmPlan &down) {
  using Tile = group_gemm_cp_async::W4A8GemmPlan::Tile;
  constexpr int kTwelveScaleWidth = 12 * 128;
  return shape.num_experts <= kAdaptiveMaxExperts &&
         routes <= shape.num_experts * kNarrowMaxRoutesPerExpert &&
         shape.hidden_size == kTwelveScaleWidth && shape.intermediate_size == kTwelveScaleWidth &&
         gate.tile == Tile::kGateM16 && down.tile == Tile::kDownM16;
}

inline bool can_adapt_large_tiles(const W4A8MoeShape &shape, int total_num_seq,
                                  const group_gemm_cp_async::W4A8GemmPlan &gate,
                                  const group_gemm_cp_async::W4A8GemmPlan &down) {
  constexpr int kTwelveScaleWidth = 12 * 128;
  return shape.hidden_size == kTwelveScaleWidth && shape.intermediate_size == kTwelveScaleWidth &&
         gate.tile_m == kAdaptiveLargeTile && down.tile_m == kAdaptiveLargeTile &&
         total_num_seq < shape.num_experts * 24;
}

inline bool can_adapt_tile(const W4A8MoeShape &shape, const W4A8MoePlan &plan) {
  if (can_adapt_large_tiles(shape, plan.total_num_seq, plan.gate_up, plan.down)) return true;
  // Require enough average rows per expert for the M40 alternative to offset dual-launch overhead.
  return shape.num_experts <= kAdaptiveMaxExperts && plan.total_num_seq >= kAdaptiveMinRoutes &&
         plan.total_num_seq >= shape.num_experts * kAdaptiveMinRoutesPerExpert &&
         plan.gate_up.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kGateM16 &&
         plan.down.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kDownM16;
}

__global__ void count_adaptive_routes(const int *ids, int *positions, int *counts, int routes,
                                      int experts) {
  __shared__ int local[kAdaptiveMaxExperts];
  for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) local[expert] = 0;
  __syncthreads();
  cudaGridDependencySynchronize();
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route < routes) {
    const int expert = ids[route];
    if (static_cast<unsigned>(expert) < static_cast<unsigned>(experts))
      atomicAdd(local + expert, 1);
    positions[route] = -1;
  }
  __syncthreads();
  for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) {
    const int count = local[expert];
    if (count != 0) atomicAdd(counts + expert, count);
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

template <int kThreads, int kBaseTile, int kAlternateTile>
__global__ void choose_adaptive_route_tile(int *counts, int *row_offsets, int *tiles,
                                           int *tile_offsets, int experts, int base_gate_columns,
                                           int alternate_gate_columns) {
  constexpr bool kSeparateGate = kAlternateTile < kBaseTile;
  constexpr bool kLargeTiles = kAlternateTile == kAdaptiveLargeTile;
  using Packed = std::conditional_t<kLargeTiles, uint64_t, uint32_t>;
  using Reduce = cub::BlockReduce<Packed, kThreads>;
  using Scan = cub::BlockScan<Packed, kThreads>;
  constexpr Packed kTileRadix =
      kSeparateGate ? kGatePrefixRadix : Packed{1} << (kLargeTiles ? 32 : 16);
  constexpr Packed kRowRadix = kSeparateGate ? kTileRadix * kTileRadix : kTileRadix;
  __shared__ typename Reduce::TempStorage sum_storage;
  __shared__ typename Scan::TempStorage scan_storage;
  __shared__ bool use_alternate;

  const int expert = threadIdx.x;
  cudaGridDependencySynchronize();
  const unsigned rows = expert < experts ? counts[expert] : 0;
  const unsigned base_tiles = (rows + kBaseTile - 1) / kBaseTile;
  const unsigned alternate_tiles = (rows + kAlternateTile - 1) / kAlternateTile;
  const Packed total = Reduce(sum_storage).Sum(base_tiles * kTileRadix + alternate_tiles);
  if (expert == 0) {
    const unsigned total_base = total / kTileRadix;
    const unsigned total_alternate = total % kTileRadix;
    if constexpr (kSeparateGate) {
      use_alternate = total_alternate != 0 && total_alternate <= total_base + total_base / 16;
    } else if constexpr (kLargeTiles) {
      // TMA copies full tiles. Allow up to 1/16 more copied rows for M48.
      use_alternate = total_alternate != 0 &&
                      16 * kAlternateTile * total_alternate <= 17 * kBaseTile * total_base;
    } else {
      // Switch to M40 when M16 causes at least 25% redundant weight reads.
      use_alternate = total_alternate != 0 && 5 * total_alternate <= 4 * total_base;
    }
  }
  __syncthreads();
  const unsigned gate_tiles = use_alternate ? alternate_tiles : base_tiles;
  // A separate gate plan stores unchanged W2 tiles next to the selected W13 tiles.
  const Packed selected_tiles = kSeparateGate ? base_tiles * kTileRadix + gate_tiles : gate_tiles;
  Packed prefix, aggregate;
  Scan(scan_storage).ExclusiveSum(rows * kRowRadix + selected_tiles, prefix, aggregate);
  if (expert < experts) {
    counts[expert] = 0;
    row_offsets[expert] = prefix / kRowRadix;
    tiles[expert] = selected_tiles;
    tile_offsets[expert] = prefix % kRowRadix;
  }
  if (expert == 0) {
    row_offsets[experts] = aggregate / kRowRadix;
    const int num_tiles = aggregate % kRowRadix;
    tile_offsets[experts] = use_alternate ? -num_tiles : num_tiles;
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

struct AdaptiveTaskMaps {
  int4 *gate;
  int4 *down;
  int base_gate_columns;
  int base_down_columns;
  int wide_gate_columns;
  int wide_down_columns;
  int down_capacity;
};

template <bool kSeparateGate>
__global__ void build_adaptive_route_indices(const int *ids, int *row_indices, int *positions,
                                             int *counts, const int *row_offsets, const int *tiles,
                                             const int *tile_offsets, AdaptiveTaskMaps maps,
                                             int routes, int experts, int top_k,
                                             int num_route_blocks) {
  cudaGridDependencySynchronize();
  if (blockIdx.x < num_route_blocks) {
    __shared__ int local[kAdaptiveMaxExperts];
    for (int expert = threadIdx.x; expert < experts; expert += blockDim.x) local[expert] = 0;
    __syncthreads();
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    const int expert = route < routes ? ids[route] : -1;
    const bool valid = static_cast<unsigned>(expert) < static_cast<unsigned>(experts);
    const int rank = valid ? atomicAdd(local + expert, 1) : -1;
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
      const int count = local[e];
      if (count != 0) local[e] = atomicAdd(counts + e, count);
    }
    __syncthreads();
    if (valid) {
      const int position = row_offsets[expert] + local[expert] + rank;
      row_indices[position] = route / top_k;
      positions[route] = position;
    }
  } else {
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int map_block = blockIdx.x - num_route_blocks;
    const int expert = map_block * kExpertsPerMapBlock + warp;
    const int selected_tiles = tile_offsets[experts];
    const bool use_alternate = selected_tiles < 0;
    if (expert < experts) {
      const int start = tile_offsets[expert];
      const int tile_count = tiles[expert];
      const auto fill = [&](int4 *map, int columns, int first, int count) {
        for (int i = lane; i < count * columns; i += kWarpSize)
          map[first * columns + i] = {expert, i / columns, i % columns, 0};
      };
      const int gate_columns = use_alternate ? maps.wide_gate_columns : maps.base_gate_columns;
      if constexpr (kSeparateGate) {
        fill(maps.gate, gate_columns, start % kGatePrefixRadix, tile_count % kGatePrefixRadix);
        fill(maps.down, maps.base_down_columns, start / kGatePrefixRadix,
             tile_count / kGatePrefixRadix);
      } else {
        fill(maps.gate, gate_columns, start, tile_count);
        fill(maps.down, use_alternate ? maps.wide_down_columns : maps.base_down_columns, start,
             tile_count);
      }
    }
    if constexpr (kSeparateGate) {
      // W2 uses the ordinary kernel, which needs the inactive suffix initialized.
      const int down_tiles = (use_alternate ? -selected_tiles : selected_tiles) / kGatePrefixRadix;
      const int used = down_tiles * maps.base_down_columns;
      const int step = (gridDim.x - num_route_blocks) * blockDim.x;
      for (int i = used + map_block * blockDim.x + threadIdx.x; i < maps.down_capacity; i += step)
        maps.down[i] = {-1, 0, 0, 0};
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

inline bool launch_adaptive_routes(const int *ids, const W4A8MoeWorkspace &workspace,
                                   const W4A8MoeShape &shape, const W4A8MoePlan &plan,
                                   bool separate_gate, cudaStream_t stream) {
  const int experts = shape.num_experts;
  const int routes = plan.total_num_seq;
  const int route_blocks = (routes + kRoutingThreads - 1) / kRoutingThreads;
  const AdaptiveTaskMaps maps{static_cast<int4 *>(workspace.gate_up_task_map),
                              static_cast<int4 *>(workspace.down_task_map),
                              plan.gate_up_num_tile_n,
                              plan.down_num_tile_n,
                              2 * shape.intermediate_size / 256,
                              shape.hidden_size / 256,
                              plan.down_task_map_len};
  cudaLaunchAttribute pdl{};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  const auto config = [&](int blocks, int threads) {
    return cudaLaunchConfig_t{dim3(blocks), dim3(threads), 0, stream, &pdl, 1};
  };
  const auto count_cfg = config(route_blocks, kRoutingThreads);
  if (cudaLaunchKernelEx(&count_cfg, count_adaptive_routes, ids, workspace.topk_pos,
                         workspace.seqlens, routes, experts) != cudaSuccess)
    return false;
  const auto count_and_scan = [&](auto thread_count) {
    constexpr int kThreads = decltype(thread_count)::value;
    const auto scan_cfg = config(1, kThreads);
    auto select = choose_adaptive_route_tile<kThreads, kAdaptiveBaseTile, kAdaptiveWideTile>;
    if (separate_gate)
      select = choose_adaptive_route_tile<kThreads, kAdaptiveBaseTile, kAdaptiveNarrowGateTile>;
    else if (can_adapt_large_tiles(shape, routes, plan.gate_up, plan.down))
      select = choose_adaptive_route_tile<kThreads, kAdaptiveWideTile, kAdaptiveLargeTile>;
    return cudaLaunchKernelEx(&scan_cfg, select, workspace.seqlens, workspace.cu_seqlens,
                              workspace.tiles, workspace.cu_tiles, experts, maps.base_gate_columns,
                              maps.wide_gate_columns) == cudaSuccess;
  };
  if (!(experts <= kRoutingThreads
            ? count_and_scan(std::integral_constant<int, kRoutingThreads>{})
            : count_and_scan(std::integral_constant<int, kAdaptiveMaxExperts>{})))
    return false;
  const int map_blocks = (experts + kExpertsPerMapBlock - 1) / kExpertsPerMapBlock;
  const auto build_cfg = config(route_blocks + map_blocks, kRoutingThreads);
  const auto build =
      separate_gate ? build_adaptive_route_indices<true> : build_adaptive_route_indices<false>;
  return cudaLaunchKernelEx(&build_cfg, build, ids, workspace.row_indices, workspace.topk_pos,
                            workspace.seqlens, static_cast<const int *>(workspace.cu_seqlens),
                            static_cast<const int *>(workspace.tiles),
                            static_cast<const int *>(workspace.cu_tiles), maps, routes, experts,
                            shape.top_k, route_blocks) == cudaSuccess;
}

}  // namespace hpc::fuse_moe::w4a8_kernels

#endif  // SRC_FUSE_MOE_SM90_W4A8_ADAPTIVE_ROUTING_CUH_
