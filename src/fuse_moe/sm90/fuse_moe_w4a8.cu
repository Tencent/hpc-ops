// Copyright (C) 2026 Tencent.

#include <cub/block/block_scan.cuh>

#include "src/fuse_moe/fuse_moe.h"
#include "src/fuse_moe/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/fuse_moe/sm90/w4a8_adaptive_routing.cuh"
#include "src/fuse_moe/sm90/w4a8_prepare.cuh"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"
#include "src/group_gemm/build_task_map.h"

namespace hpc {
namespace fuse_moe {

namespace {

constexpr int kReduceThreads = 64, kReduceValues = 2;
constexpr int kSmallTopK = 8;
constexpr int kSmallReduceMaxTokens = 8;

__global__ __launch_bounds__(kReduceThreads) void reduce_small_top8_kernel(
    __nv_bfloat16 *output, const __nv_bfloat16 *values, const int *positions, const float *weights,
    int hidden) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int token = blockIdx.y;
  const int column = (blockIdx.x * kReduceThreads + threadIdx.x) * kReduceValues;
  const int route = token * kSmallTopK + lane;
  cudaGridDependencySynchronize();
  int lane_position = -1;
  float lane_weight = 0.0f;
  if (lane < kSmallTopK) {
    lane_position = positions[route];
    lane_weight = weights[route];
  }
  vec_t<float, kReduceValues> sum;
#pragma unroll
  for (int item = 0; item < kReduceValues; ++item) sum[item] = 0.0f;
  // Broadcast the route metadata to the warp while keeping the FP32 FMA order.
#pragma unroll
  for (int slot = 0; slot < kSmallTopK; ++slot) {
    const int row = __shfl_sync(kFullWarp, lane_position, slot);
    const float weight = __shfl_sync(kFullWarp, lane_weight, slot);
    if (row >= 0) {
      const auto data =
          to<float>(load<__nv_bfloat16, kReduceValues>(values + row * hidden + column));
#pragma unroll
      for (int item = 0; item < kReduceValues; ++item)
        sum[item] = __fmaf_rn(data[item], weight, sum[item]);
    }
  }
  store(output + token * hidden + column, to<__nv_bfloat16>(sum));
  cudaTriggerProgrammaticLaunchCompletion();
}

bool launch_w4a8_reduce(void *output, const float *topk_scale, const W4A8MoeWorkspace &workspace,
                        const W4A8MoeShape &shape, int total_num_seq, cudaStream_t stream) {
  const int top_k = shape.top_k;
  if (top_k == kSmallTopK && shape.num_seq <= kSmallReduceMaxTokens) {
    constexpr int kColumnsPerBlock = kReduceThreads * kReduceValues;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{dim3(shape.hidden_size / kColumnsPerBlock, shape.num_seq),
                                    dim3(kReduceThreads),
                                    0,
                                    stream,
                                    &attr,
                                    1};
    return cudaLaunchKernelEx(&config, reduce_small_top8_kernel,
                              static_cast<__nv_bfloat16 *>(output),
                              static_cast<const __nv_bfloat16 *>(workspace.down_output),
                              workspace.topk_pos, topk_scale, shape.hidden_size) == cudaSuccess;
  }
  reduce_async(output, workspace.down_output, workspace.topk_pos, topk_scale,
               /*shared_output_ptr=*/nullptr, total_num_seq, shape.num_seq, shape.hidden_size,
               top_k, /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

constexpr int kGateTilePrefixThreads = 256;
constexpr int kGateExpertsPerThread = 2;

__global__ void build_w13_tile_prefix_kernel(const int *seqlens, int *tiles, int *cu_tiles,
                                             int num_experts) {
  // The separate W13 map is used by the M48 gate and M40 down plan.
  constexpr int kTileM = 48;
  cudaGridDependencySynchronize();
  int counts[kGateExpertsPerThread];
#pragma unroll
  for (int i = 0; i < kGateExpertsPerThread; ++i) {
    const int expert = threadIdx.x * kGateExpertsPerThread + i;
    counts[i] = expert < num_experts ? (seqlens[expert] + kTileM - 1) / kTileM : 0;
    if (expert < num_experts) tiles[expert] = counts[i];
  }
  using BlockScan = cub::BlockScan<int, kGateTilePrefixThreads>;
  __shared__ typename BlockScan::TempStorage storage;
  int total;
  BlockScan(storage).ExclusiveSum(counts, counts, total);
#pragma unroll
  for (int i = 0; i < kGateExpertsPerThread; ++i) {
    const int expert = threadIdx.x * kGateExpertsPerThread + i;
    if (expert < num_experts) cu_tiles[expert] = counts[i];
  }
  if (threadIdx.x == 0) cu_tiles[num_experts] = total;
  cudaTriggerProgrammaticLaunchCompletion();
}

bool launch_w13_task_map(const W4A8MoeWorkspace &workspace, int num_experts,
                         const W4A8MoePlan &plan, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  const cudaLaunchConfig_t config{dim3(1), dim3(kGateTilePrefixThreads), 0, stream, &attr, 1};
  if (cudaLaunchKernelEx(&config, build_w13_tile_prefix_kernel, workspace.seqlens, workspace.tiles,
                         workspace.cu_tiles, num_experts) != cudaSuccess)
    return false;
  group_gemm_cp_async::launch_build_two_task_maps(
      workspace.gate_up_task_map, nullptr, workspace.cu_tiles, workspace.tiles, num_experts,
      plan.gate_up_num_tile_n, 0, plan.gate_up_task_map_len, 0, /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

W4A8MoePlan make_w4a8_moe_plan(const W4A8MoeShape &shape) {
  const auto [num_seq, num_topk, num_experts, hidden_size, intermediate_size] = shape;
  const int total_num_seq = num_seq * num_topk;
  const auto gate_up = group_gemm_cp_async::group_gemm_w4a8_plan(
      total_num_seq, 2 * intermediate_size, hidden_size, /*gate_up=*/true, num_seq);
  const auto down = group_gemm_cp_async::group_gemm_w4a8_plan(total_num_seq, hidden_size,
                                                              intermediate_size, /*gate_up=*/false);
  if (gate_up.tile_m <= 0 || down.tile_m <= 0 || gate_up.tile_n <= 0 || down.tile_n <= 0 ||
      (2 * intermediate_size) % gate_up.tile_n != 0 || hidden_size % down.tile_n != 0)
    return {};
  const int gate_up_num_tile_n = 2 * intermediate_size / gate_up.tile_n;
  const int down_num_tile_n = hidden_size / down.tile_n;

  // Each active expert can contribute a partial M tile to either projection.
  const int active_experts = total_num_seq < num_experts ? total_num_seq : num_experts;
  const auto max_tiles = [&](int tile_m) {
    return (total_num_seq + active_experts * (tile_m - 1)) / tile_m;
  };
  const bool adapt_narrow =
      w4a8_kernels::can_adapt_narrow_gate(shape, total_num_seq, gate_up, down);
  // Both large tilings share a map sized for the smaller height.
  const bool adapt_large = w4a8_kernels::can_adapt_large_tiles(gate_up, down);
  const int gate_tile_m = adapt_large ? w4a8_kernels::kAdaptiveWideTile : gate_up.tile_m;
  const int down_tile_m = adapt_large ? w4a8_kernels::kAdaptiveWideTile : down.tile_m;
  const int gate_map_len =
      adapt_narrow ? max_tiles(w4a8_kernels::kAdaptiveNarrowGateTile) * (2 * gate_up_num_tile_n)
                   : max_tiles(gate_tile_m) * gate_up_num_tile_n;
  return {total_num_seq,
          gate_up,
          down,
          gate_up_num_tile_n,
          down_num_tile_n,
          gate_map_len,
          max_tiles(down_tile_m) * down_num_tile_n};
}

bool fuse_moe_w4a8_async(void *output_ptr, const void *input_ptr, const void *gate_up_weight_ptr,
                         const uint8_t *gate_up_scale_ptr, const float *gate_up_common_scale_ptr,
                         const void *down_weight_ptr, const uint8_t *down_scale_ptr,
                         const float *down_common_scale_ptr, const int *topk_ids_ptr,
                         const float *topk_scale_ptr, const W4A8MoeWorkspace &workspace,
                         const W4A8MoeShape &shape, const W4A8MoePlan &plan, float swiglu_limit,
                         cudaStream_t stream) {
  const auto [num_seq, num_topk, num_experts, hidden_size, intermediate_size] = shape;
  if (num_seq == 0) return true;
  const int total_num_seq = plan.total_num_seq;

  const bool adapt_wide = w4a8_kernels::can_adapt_tile(shape, plan);
  const bool adapt_narrow =
      w4a8_kernels::can_adapt_narrow_gate(shape, total_num_seq, plan.gate_up, plan.down);
  const bool adapt_tile = adapt_wide || adapt_narrow;
  const int *selected_tile_count = adapt_tile ? workspace.cu_tiles + num_experts : nullptr;
  if (!adapt_tile && w4a8_kernels::can_fuse_prepare(shape, plan)) {
    if (!w4a8_kernels::launch_prepare(input_ptr, topk_ids_ptr, workspace, shape, plan, stream))
      return false;
  } else {
    // Split routing accumulates into seqlens above the shared 128-token cutoff.
    auto *seqlens_to_reset = num_seq > 128 || adapt_tile ? workspace.seqlens : nullptr;
    if (!w4a8_quantize_async<false>(input_ptr, workspace.gate_up_input,
                                    workspace.gate_up_input_scale, num_seq, hidden_size, stream,
                                    seqlens_to_reset, num_experts)) {
      return false;
    }

    if (adapt_tile) {
      if (!w4a8_kernels::launch_adaptive_routes(topk_ids_ptr, workspace, shape, plan, adapt_narrow,
                                                stream))
        return false;
    } else {
      const bool separate_maps = plan.gate_up.tile_m != plan.down.tile_m;
      fuse_moe_cp_async::count_and_build_indices_async(
          topk_ids_ptr, workspace.row_indices, workspace.topk_pos, workspace.seqlens,
          workspace.cu_seqlens, workspace.tiles, workspace.cu_tiles,
          separate_maps ? nullptr : workspace.gate_up_task_map, workspace.down_task_map,
          separate_maps ? 0 : plan.gate_up_num_tile_n, plan.down_num_tile_n,
          separate_maps ? 0 : plan.gate_up_task_map_len, plan.down_task_map_len, num_seq, num_topk,
          num_experts, /*rank_ep=*/0, plan.down.tile_m, stream);
      // Reuse the prefix scratch after routing has published the W2 map.
      if (separate_maps && !launch_w13_task_map(workspace, num_experts, plan, stream)) return false;
    }
  }

  void *gate_up_output =
      plan.gate_up.fuse_gate_up_quant ? workspace.down_input : workspace.gate_up_output;
  float *gate_up_output_scale =
      plan.gate_up.fuse_gate_up_quant ? workspace.down_input_scale : nullptr;
  if (!group_gemm_cp_async::group_gemm_w4a8_scatter_async(
          gate_up_output, workspace.gate_up_input, workspace.gate_up_input_scale,
          gate_up_weight_ptr, gate_up_scale_ptr, gate_up_common_scale_ptr, workspace.row_indices,
          workspace.seqlens, workspace.cu_seqlens, workspace.gate_up_task_map,
          plan.gate_up_task_map_len, num_seq, total_num_seq, 2 * intermediate_size, hidden_size,
          stream, gate_up_output_scale, swiglu_limit, plan.gate_up, selected_tile_count,
          adapt_narrow)) {
    return false;
  }

  if (!plan.gate_up.fuse_gate_up_quant &&
      !w4a8_quantize_async<true>(workspace.gate_up_output, workspace.down_input,
                                 workspace.down_input_scale, total_num_seq, intermediate_size,
                                 stream, nullptr, 0, swiglu_limit)) {
    return false;
  }

  if (!group_gemm_cp_async::group_gemm_w4a8_multistage_async(
          workspace.down_output, workspace.down_input, workspace.down_input_scale, down_weight_ptr,
          down_scale_ptr, down_common_scale_ptr, workspace.seqlens, workspace.cu_seqlens,
          workspace.down_task_map, plan.down_task_map_len, total_num_seq, total_num_seq,
          hidden_size, intermediate_size, stream, plan.down,
          adapt_wide ? selected_tile_count : nullptr)) {
    return false;
  }

  return launch_w4a8_reduce(output_ptr, topk_scale_ptr, workspace, shape, total_num_seq, stream);
}

}  // namespace fuse_moe
}  // namespace hpc
