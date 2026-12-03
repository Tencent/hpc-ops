// Copyright (C) 2026 Tencent.

#ifndef SRC_FUSE_MOE_SM90_W4A8_PREPARE_CUH_
#define SRC_FUSE_MOE_SM90_W4A8_PREPARE_CUH_

#include <cub/block/block_scan.cuh>

#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"

namespace hpc::fuse_moe::w4a8_kernels {

constexpr int kPrepareMaxExperts = 512;
constexpr int kPrepareValuesPerLane = 4;
constexpr int kPrepareMaxRoutes = 1024;
constexpr int kPrepareSmallRoutes = 96;

struct PrepareMaps {
  int4 *gate_up;
  int4 *down;
  int gate_columns;
  int down_columns;
  int gate_capacity;
  int down_capacity;
};

template <int kThreads, int kRouteBlocks, int kRoutesPerThread>
__global__ void prepare_w4a8_kernel(const __nv_bfloat16 *input, __nv_fp8_e4m3 *activation,
                                    float *scales, const int *ids, int *indices, int *positions,
                                    int *lengths, int *row_offsets, PrepareMaps maps, int elements,
                                    int routes, int experts, int tile_m,
                                    cutlass::FastDivmod top_k) {
  cudaGridDependencySynchronize();
  const int lane_index = threadIdx.x;
  if (blockIdx.x >= kRouteBlocks) {
    const int element =
        ((blockIdx.x - kRouteBlocks) * kThreads + lane_index) * kPrepareValuesPerLane;
    // All 32 lanes of a scale group are either in-bounds or outside the last CTA.
    if (element < elements) {
      const auto values =
          to<float>(load<__nv_bfloat162, kPrepareValuesPerLane / 2>(input + element));
      quantize_w4a8_group(values, activation + element, scales + element / kQuantGroupSize);
    }
    cudaTriggerProgrammaticLaunchCompletion();
    return;
  }

  // Routing CTAs compute the same prefixes. Only CTA 0 assigns routed rows,
  // and the routing CTAs fill disjoint task-map ranges.
  __shared__ int starts[kThreads + 1];
  starts[lane_index] = 0;
  __syncthreads();
  int route_experts[kRoutesPerThread], ranks[kRoutesPerThread];
#pragma unroll
  for (int slot = 0; slot < kRoutesPerThread; ++slot) {
    const int route = lane_index + slot * kThreads;
    const int expert = route < routes ? ids[route] : -1;
    route_experts[slot] = expert;
    ranks[slot] = static_cast<unsigned>(expert) < static_cast<unsigned>(experts)
                      ? atomicAdd(starts + expert, 1)
                      : -1;
  }
  __syncthreads();

  const int count = starts[lane_index];
  const int tiles = tile_m == 8 ? (count + 7) / 8 : (count + 15) / 16;
  // Route and tile sums both fit in 16 bits, so one scan gives both prefixes.
  constexpr unsigned kRadix = 1u << 16;
  static_assert(kPrepareMaxRoutes < kRadix);
  using Scan = cub::BlockScan<unsigned, kThreads>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int tile_prefix[kRouteBlocks == 1 ? 1 : kThreads + 1];
  unsigned prefix, total;
  Scan(scratch).ExclusiveSum(count * kRadix + tiles, prefix, total);
  const int row_start = prefix / kRadix;
  const int tile_start = prefix % kRadix;
  const int active_tiles = total % kRadix;
  starts[lane_index] = row_start;
  if constexpr (kRouteBlocks > 1) {
    tile_prefix[lane_index] = tile_start;
    if (lane_index == 0) {
      starts[kThreads] = total / kRadix;
      tile_prefix[kThreads] = active_tiles;
    }
  }
  if (blockIdx.x == 0) {
    if (lane_index < experts) {
      lengths[lane_index] = count;
      row_offsets[lane_index] = row_start;
    }
    if (lane_index == 0) row_offsets[experts] = total / kRadix;
  }
  __syncthreads();

  if (blockIdx.x == 0) {
#pragma unroll
    for (int slot = 0; slot < kRoutesPerThread; ++slot) {
      const int route = lane_index + slot * kThreads;
      if (route < routes) {
        const int rank = ranks[slot];
        const int pos = rank >= 0 ? starts[route_experts[slot]] + rank : -1;
        positions[route] = pos;
        if (pos >= 0) indices[pos] = top_k.div(route);
      }
    }
  }

  auto fill_tasks = [&](int4 *map, int columns, int capacity, bool encode_bounds) {
    using group_gemm_cp_async::w4a8_detail::pack_down_task_rows;
    if constexpr (kRouteBlocks == 1) {
      const int bounds = encode_bounds ? pack_down_task_rows(row_start, count) : 0;
      for (int m = 0; m < tiles; ++m) {
        for (int col = 0; col < columns; ++col)
          map[(tile_start + m) * columns + col] = {lane_index, m, col, bounds};
      }
    } else {
      constexpr int kWarp = 32, kWarpsPerBlock = kThreads / kWarp;
      const int warp = lane_index / kWarp;
      for (int expert = blockIdx.x * kWarpsPerBlock + warp; expert < experts;
           expert += kRouteBlocks * kWarpsPerBlock) {
        const int first = tile_prefix[expert];
        const int num_tiles = tile_prefix[expert + 1] - first;
        const int row = starts[expert];
        const int bounds = encode_bounds ? pack_down_task_rows(row, starts[expert + 1] - row) : 0;
        const cutlass::FastDivmod column_div(columns);
        for (int i = lane_index % kWarp; i < num_tiles * columns; i += kWarp) {
          int m, col;
          column_div(m, col, i);
          map[first * columns + i] = {expert, m, col, bounds};
        }
      }
    }
    const int linear_thread = blockIdx.x * kThreads + lane_index;
    for (int i = active_tiles * columns + linear_thread; i < capacity; i += kRouteBlocks * kThreads)
      map[i] = {-1, 0, 0, 0};
  };
  fill_tasks(maps.gate_up, maps.gate_columns, maps.gate_capacity, false);
  fill_tasks(maps.down, maps.down_columns, maps.down_capacity, tile_m == 8);
  cudaTriggerProgrammaticLaunchCompletion();
}

inline bool can_fuse_prepare(const W4A8MoeShape &shape, const W4A8MoePlan &plan) {
  return shape.num_experts <= kPrepareMaxExperts && shape.num_seq <= 128 &&
         plan.total_num_seq <= kPrepareMaxRoutes &&
         (plan.gate_up.tile_m == 8 || plan.gate_up.tile_m == 16);
}

template <int kThreads>
inline bool launch_prepare_for_block(const void *input, const int *ids,
                                     const W4A8MoeWorkspace &workspace, const W4A8MoeShape &shape,
                                     const W4A8MoePlan &plan, cudaStream_t stream) {
  constexpr int kSmallBlocks = 1, kExtendedBlocks = 8;
  const int routes = plan.total_num_seq;
  const bool small = routes <= kPrepareSmallRoutes;
  auto kernel = routes <= kThreads ? prepare_w4a8_kernel<kThreads, kExtendedBlocks, 1>
                                   : prepare_w4a8_kernel<kThreads, kExtendedBlocks, 2>;
  if (small) kernel = prepare_w4a8_kernel<kThreads, kSmallBlocks, 1>;
  if constexpr (kThreads == 256) {
    if (routes > 2 * kThreads) kernel = prepare_w4a8_kernel<kThreads, kExtendedBlocks, 4>;
  }
  const int elements = shape.num_seq * shape.hidden_size;
  constexpr int kValuesPerBlock = kThreads * kPrepareValuesPerLane;
  const unsigned quant_blocks = 1 + (elements - 1) / kValuesPerBlock;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  const auto cfg = cudaLaunchConfig_t{dim3(quant_blocks + (small ? kSmallBlocks : kExtendedBlocks)),
                                      dim3(kThreads),
                                      0,
                                      stream,
                                      &attribute,
                                      1};
  const PrepareMaps maps{static_cast<int4 *>(workspace.gate_up_task_map),
                         static_cast<int4 *>(workspace.down_task_map),
                         plan.gate_up_num_tile_n,
                         plan.down_num_tile_n,
                         plan.gate_up_task_map_len,
                         plan.down_task_map_len};
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<const __nv_bfloat16 *>(input),
                            static_cast<__nv_fp8_e4m3 *>(workspace.gate_up_input),
                            workspace.gate_up_input_scale, ids, workspace.row_indices,
                            workspace.topk_pos, workspace.seqlens, workspace.cu_seqlens, maps,
                            elements, routes, shape.num_experts, plan.gate_up.tile_m,
                            cutlass::FastDivmod(shape.top_k)) == cudaSuccess;
}

inline bool launch_prepare(const void *input, const int *ids, const W4A8MoeWorkspace &workspace,
                           const W4A8MoeShape &shape, const W4A8MoePlan &plan,
                           cudaStream_t stream) {
  if (shape.num_experts <= 256)
    return launch_prepare_for_block<256>(input, ids, workspace, shape, plan, stream);
  return launch_prepare_for_block<512>(input, ids, workspace, shape, plan, stream);
}

}  // namespace hpc::fuse_moe::w4a8_kernels

#endif  // SRC_FUSE_MOE_SM90_W4A8_PREPARE_CUH_
