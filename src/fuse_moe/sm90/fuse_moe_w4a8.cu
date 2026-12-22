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
constexpr int kSmallReduceMaxTokensTop8 = 8;
constexpr int kSmallReduceMaxTokensTop16 = 4;

template <int kTopK>
__global__ __launch_bounds__(kReduceThreads) void reduce_small_topk_kernel(
    __nv_bfloat16 *output, const __nv_bfloat16 *values, const int *positions, const float *weights,
    int hidden) {
  static_assert(kTopK == 8 || kTopK == 16);
  constexpr unsigned kFullWarp = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int token = blockIdx.y;
  const int column = (blockIdx.x * kReduceThreads + threadIdx.x) * kReduceValues;
  const int route = token * kTopK + lane;
  int lane_position = -1;
  float lane_weight = 0.0f;
  if (lane < kTopK) {
    lane_position = positions[route];
    lane_weight = weights[route];
  }
  cudaGridDependencySynchronize();
  vec_t<float, kReduceValues> sum;
#pragma unroll
  for (int item = 0; item < kReduceValues; ++item) sum[item] = 0.0f;
  // Broadcast the route metadata to the warp while keeping the FP32 FMA order.
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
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

template <int kTopK, int kThreads>
__global__ __launch_bounds__(kThreads) void reduce_w4a8_fast_kernel(
    __nv_bfloat16 *__restrict__ output, const __nv_bfloat16 *__restrict__ values,
    const int *__restrict__ positions, const float *__restrict__ weights, int hidden) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  constexpr int kValues = 8;
  const int lane = threadIdx.x % 32;
  const int token = blockIdx.y;
  const int column = (blockIdx.x * kThreads + threadIdx.x) * kValues;
  const int route = token * kTopK + lane;
  int lane_position = -1;
  float lane_weight = 0.0f;
  if (lane < kTopK) {
    lane_position = positions[route];
    lane_weight = weights[route];
  }
  cudaGridDependencySynchronize();
  if (column >= hidden) {
    cudaTriggerProgrammaticLaunchCompletion();
    return;
  }
  vec_t<float, kValues> sum;
#pragma unroll
  for (int item = 0; item < kValues; ++item) sum[item] = 0.0f;
#pragma unroll
  for (int slot = 0; slot < kTopK; slot += 2) {
    const int row0 = __shfl_sync(kFullWarp, lane_position, slot);
    const float w0 = __shfl_sync(kFullWarp, lane_weight, slot);
    const int row1 = __shfl_sync(kFullWarp, lane_position, slot + 1);
    const float w1 = __shfl_sync(kFullWarp, lane_weight, slot + 1);
    if (row0 >= 0 && row1 >= 0) {
      const auto d0 =
          load<__nv_bfloat16, kValues>(values + static_cast<int64_t>(row0) * hidden + column);
      const auto d1 =
          load<__nv_bfloat16, kValues>(values + static_cast<int64_t>(row1) * hidden + column);
      const auto f0 = to<float>(d0);
      const auto f1 = to<float>(d1);
#pragma unroll
      for (int item = 0; item < kValues; ++item) sum[item] = __fmaf_rn(f0[item], w0, sum[item]);
#pragma unroll
      for (int item = 0; item < kValues; ++item) sum[item] = __fmaf_rn(f1[item], w1, sum[item]);
    } else {
      if (row0 >= 0) {
        const auto f0 = to<float>(
            load<__nv_bfloat16, kValues>(values + static_cast<int64_t>(row0) * hidden + column));
#pragma unroll
        for (int item = 0; item < kValues; ++item) sum[item] = __fmaf_rn(f0[item], w0, sum[item]);
      }
      if (row1 >= 0) {
        const auto f1 = to<float>(
            load<__nv_bfloat16, kValues>(values + static_cast<int64_t>(row1) * hidden + column));
#pragma unroll
        for (int item = 0; item < kValues; ++item) sum[item] = __fmaf_rn(f1[item], w1, sum[item]);
      }
    }
  }
  store(output + static_cast<int64_t>(token) * hidden + column, to<__nv_bfloat16>(sum));
  cudaTriggerProgrammaticLaunchCompletion();
}

bool launch_w4a8_reduce(void *output, const float *topk_scale, const W4A8MoeWorkspace &workspace,
                        const W4A8MoeShape &shape, int total_num_seq, cudaStream_t stream) {
  const int top_k = shape.top_k;
  constexpr int kColumnsPerSmallBlock = kReduceThreads * kReduceValues;
  if (shape.hidden_size % kColumnsPerSmallBlock == 0 &&
      ((top_k == 8 && shape.num_seq <= kSmallReduceMaxTokensTop8) ||
       (top_k == 16 && shape.num_seq <= kSmallReduceMaxTokensTop16))) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{dim3(shape.hidden_size / kColumnsPerSmallBlock, shape.num_seq),
                                    dim3(kReduceThreads),
                                    0,
                                    stream,
                                    &attr,
                                    1};
    auto kernel = top_k == 8 ? reduce_small_topk_kernel<8> : reduce_small_topk_kernel<16>;
    return cudaLaunchKernelEx(&config, kernel, static_cast<__nv_bfloat16 *>(output),
                              static_cast<const __nv_bfloat16 *>(workspace.down_output),
                              workspace.topk_pos, topk_scale, shape.hidden_size) == cudaSuccess;
  }
  if ((top_k == 16 || top_k == 8) && shape.hidden_size % 256 == 0) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    const bool use_192 = (shape.hidden_size % 2048 != 0 && shape.hidden_size % 1536 == 0);
    auto launch_fast = [&](auto topk_tag, auto threads_tag) {
      constexpr int kK = decltype(topk_tag)::value;
      constexpr int kT = decltype(threads_tag)::value;
      const int cols_per_block = kT * 8;
      const int blocks_x = (shape.hidden_size + cols_per_block - 1) / cols_per_block;
      const cudaLaunchConfig_t config{
          dim3(blocks_x, shape.num_seq), dim3(kT), 0, stream, &attr, 1};
      return cudaLaunchKernelEx(&config, reduce_w4a8_fast_kernel<kK, kT>,
                                static_cast<__nv_bfloat16 *>(output),
                                static_cast<const __nv_bfloat16 *>(workspace.down_output),
                                workspace.topk_pos, topk_scale, shape.hidden_size) == cudaSuccess;
    };
    if (top_k == 8) {
      return use_192 ? launch_fast(std::integral_constant<int, 8>{},
                                   std::integral_constant<int, 192>{})
                     : launch_fast(std::integral_constant<int, 8>{},
                                   std::integral_constant<int, 256>{});
    }
    return use_192
               ? launch_fast(std::integral_constant<int, 16>{}, std::integral_constant<int, 192>{})
               : launch_fast(std::integral_constant<int, 16>{}, std::integral_constant<int, 256>{});
  }
  reduce_async(output, workspace.down_output, workspace.topk_pos, topk_scale,
               /*shared_output_ptr=*/nullptr, total_num_seq, shape.num_seq, shape.hidden_size,
               top_k, /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

constexpr int kGateTilePrefixThreads = 256;
constexpr int kGateExpertsPerThread = 2;

__global__ void build_w13_tile_prefix_kernel(const int *seqlens, int *tiles, int *cu_tiles,
                                             int num_experts, int tile_m) {
  // The separate W13 map is used when W13 and W2 select different M tile heights.
  cudaGridDependencySynchronize();
  int counts[kGateExpertsPerThread];
#pragma unroll
  for (int i = 0; i < kGateExpertsPerThread; ++i) {
    const int expert = threadIdx.x * kGateExpertsPerThread + i;
    counts[i] = expert < num_experts ? (seqlens[expert] + tile_m - 1) / tile_m : 0;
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
                         workspace.cu_tiles, num_experts, plan.gate_up.tile_m) != cudaSuccess)
    return false;
  group_gemm_cp_async::launch_build_two_task_maps(
      workspace.gate_up_task_map, nullptr, workspace.cu_tiles, workspace.tiles, num_experts,
      plan.gate_up_num_tile_n, 0, plan.gate_up_task_map_len, 0, /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

template <int kTopK>
__global__ void fused_quant_scatter_w4a8_kernel(
    __nv_fp8_e4m3 *__restrict__ dst_x, float *__restrict__ dst_scale,
    const __nv_bfloat16 *__restrict__ input, const int *__restrict__ topk_pos,
    const int *__restrict__ cu_seqlens, int num_experts, int num_seq, int top_k_arg, int hidden) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  constexpr int kSubLanes = 8;   // 8 threads x 16 values = 128-value quant group
  constexpr int kValues = 16;    // 16 FP8 bytes = 1 uint4 coalesced store
  const int top_k = kTopK > 0 ? kTopK : top_k_arg;
  const int lane = threadIdx.x & 31;
  const int sub_lane = threadIdx.x & (kSubLanes - 1);
  const int token = blockIdx.y;
  const int group_in_row = (blockIdx.x * blockDim.x + threadIdx.x) / kSubLanes;
  const int groups_per_row = hidden / 128;
  const int col = group_in_row * 128 + sub_lane * kValues;

  const bool active_col = group_in_row < groups_per_row;
  uint4 packed = {0u, 0u, 0u, 0u};
  float scale = 0.f;
  if (active_col) {
    const __nv_bfloat16 *src = input + static_cast<int64_t>(token) * hidden + col;
    const auto b0 = load<__nv_bfloat162, 4>(src);
    const auto b1 = load<__nv_bfloat162, 4>(src + 8);
    auto f0 = to<float>(b0);
    auto f1 = to<float>(b1);

    float maximum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      maximum = fmaxf(maximum, fabsf(f0[i]));
      maximum = fmaxf(maximum, fabsf(f1[i]));
    }
#pragma unroll
    for (int offset = kSubLanes / 2; offset > 0; offset /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, offset, kSubLanes));
    }
    scale = fmaxf(maximum * (1.f / 448.f), 1e-30f);
    const float inverse = w4a8_kernels::rcp_approx_ftz(scale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f0[i] *= inverse;
      f1[i] *= inverse;
    }
    const auto q0 = to<__nv_fp8x4_e4m3>(f0);
    const auto q1 = to<__nv_fp8x4_e4m3>(f1);
    static_assert(sizeof(q0) == 8 && sizeof(q1) == 8);
    memcpy(&packed.x, &q0, 8);
    memcpy(&packed.z, &q1, 8);
  }

  // Wait for routing (topk_pos & cu_seqlens) only after input load + quantization finishes.
  cudaGridDependencySynchronize();
  int lane_pos = -1;
  if (lane < top_k) lane_pos = topk_pos[token * top_k + lane];

  if (active_col) {
    if constexpr (kTopK > 0) {
#pragma unroll
      for (int slot = 0; slot < kTopK; ++slot) {
        const int pos = __shfl_sync(kFullWarp, lane_pos, slot);
        if (pos >= 0) {
          *reinterpret_cast<uint4 *>(dst_x + static_cast<int64_t>(pos) * hidden + col) = packed;
          if (sub_lane == 0)
            dst_scale[static_cast<int64_t>(pos) * groups_per_row + group_in_row] = scale;
        }
      }
    } else {
      for (int slot = 0; slot < top_k; ++slot) {
        const int pos = __shfl_sync(kFullWarp, lane_pos, slot);
        if (pos >= 0) {
          *reinterpret_cast<uint4 *>(dst_x + static_cast<int64_t>(pos) * hidden + col) = packed;
          if (sub_lane == 0)
            dst_scale[static_cast<int64_t>(pos) * groups_per_row + group_in_row] = scale;
        }
      }
    }

    // Zero any trailing invalid-route rows so TMA never reads uninitialized memory.
    const int valid_total = cu_seqlens[num_experts];
    const int total_rows = num_seq * top_k;
    if (valid_total < total_rows) {
      const uint4 zero4 = {0u, 0u, 0u, 0u};
      for (int tail_row = valid_total + token; tail_row < total_rows; tail_row += num_seq) {
        *reinterpret_cast<uint4 *>(dst_x + static_cast<int64_t>(tail_row) * hidden + col) = zero4;
        if (sub_lane == 0)
          dst_scale[static_cast<int64_t>(tail_row) * groups_per_row + group_in_row] = 0.f;
      }
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

bool fused_quant_scatter_w4a8_async(void *dst_x, float *dst_scale, const void *input,
                                    const int *topk_pos, const int *cu_seqlens, int num_experts,
                                    int num_seq, int top_k, int hidden, cudaStream_t stream) {
  if (num_seq == 0) return true;
  const int threads =
      (hidden % 4096 == 0) ? 256 : ((hidden % 2048 == 0) ? 128 : ((hidden % 1536 == 0) ? 96 : 128));
  const int cols_per_block = threads * 16;
  const int blocks_x = (hidden + cols_per_block - 1) / cols_per_block;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  const cudaLaunchConfig_t config{dim3(blocks_x, num_seq), dim3(threads), 0, stream, &attr, 1};
  auto *dx = static_cast<__nv_fp8_e4m3 *>(dst_x);
  const auto *in = static_cast<const __nv_bfloat16 *>(input);
  if (top_k == 8) {
    return cudaLaunchKernelEx(&config, fused_quant_scatter_w4a8_kernel<8>, dx, dst_scale, in,
                              topk_pos, cu_seqlens, num_experts, num_seq, top_k, hidden) ==
           cudaSuccess;
  }
  if (top_k == 16) {
    return cudaLaunchKernelEx(&config, fused_quant_scatter_w4a8_kernel<16>, dx, dst_scale, in,
                              topk_pos, cu_seqlens, num_experts, num_seq, top_k, hidden) ==
           cudaSuccess;
  }
  return cudaLaunchKernelEx(&config, fused_quant_scatter_w4a8_kernel<0>, dx, dst_scale, in,
                            topk_pos, cu_seqlens, num_experts, num_seq, top_k, hidden) ==
         cudaSuccess;
}

}  // namespace

W4A8MoePlan make_w4a8_moe_plan(const W4A8MoeShape &shape) {
  const auto [num_seq, num_topk, num_experts, hidden_size, intermediate_size] = shape;
  const int total_num_seq = num_seq * num_topk;
  const auto gate_up = group_gemm_cp_async::group_gemm_w4a8_plan(
      total_num_seq, 2 * intermediate_size, hidden_size, /*gate_up=*/true, num_seq, num_experts);
  const auto down = group_gemm_cp_async::group_gemm_w4a8_plan(
      total_num_seq, hidden_size, intermediate_size, /*gate_up=*/false, 0, num_experts);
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
  const bool adapt_large =
      w4a8_kernels::can_adapt_large_tiles(shape, total_num_seq, gate_up, down);
  const int gate_tile_m = adapt_large ? w4a8_kernels::kAdaptiveWideTile : gate_up.tile_m;
  const int down_tile_m = adapt_large ? w4a8_kernels::kAdaptiveWideTile : down.tile_m;
  const bool adapt_m16_to_m40 =
      !adapt_narrow && !adapt_large &&
      shape.num_experts <= w4a8_kernels::kAdaptiveMaxExperts &&
      total_num_seq >= w4a8_kernels::kAdaptiveMinRoutes &&
      total_num_seq >= shape.num_experts * w4a8_kernels::kAdaptiveMinRoutesPerExpert &&
      gate_up.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kGateM16 &&
      down.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kDownM16;
  const int base_gate_map_len = max_tiles(gate_tile_m) * gate_up_num_tile_n;
  const int wide_gate_map_len =
      max_tiles(w4a8_kernels::kAdaptiveWideTile) * (2 * intermediate_size / 256);
  const int gate_map_len =
      adapt_narrow ? max_tiles(w4a8_kernels::kAdaptiveNarrowGateTile) * (2 * gate_up_num_tile_n)
                   : (adapt_m16_to_m40 && wide_gate_map_len > base_gate_map_len
                          ? wide_gate_map_len
                          : base_gate_map_len);
  const int base_down_map_len = max_tiles(down_tile_m) * down_num_tile_n;
  const int wide_down_map_len = max_tiles(w4a8_kernels::kAdaptiveWideTile) * (hidden_size / 256);
  const int down_map_len =
      adapt_m16_to_m40 && wide_down_map_len > base_down_map_len ? wide_down_map_len
                                                                : base_down_map_len;
  int gate_up_split_k = 1;
  const int max_gate_tasks = total_num_seq * gate_up_num_tile_n;
  const int splitk_task_cap = gate_up.tile_n == 64 ? 384 : 192;
  if (!gate_up.fuse_gate_up_quant && hidden_size >= 1024 && gate_up.tile_m == 8 &&
      gate_up.tile_n <= 128 && max_gate_tasks <= splitk_task_cap) {
    const int num_k = hidden_size / 128;
    if (max_gate_tasks <= 192 && total_num_seq <= 8 && num_k % 4 == 0)
      gate_up_split_k = 4;
    else if (total_num_seq <= 16 && num_k % 2 == 0)
      gate_up_split_k = 2;
  }
  return {total_num_seq,      gate_up,      down,         gate_up_num_tile_n,
          down_num_tile_n,    gate_map_len, down_map_len, gate_up_split_k};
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
  const int64_t grouped_x_bytes =
      ((static_cast<int64_t>(total_num_seq) * hidden_size + 255) / 256) * 256;
  const int64_t grouped_scale_bytes =
      static_cast<int64_t>(total_num_seq) * (hidden_size / 128) * sizeof(float);
  const int64_t down_output_bytes = static_cast<int64_t>(total_num_seq) * hidden_size * 2;
  const bool use_w13_tma =
      !adapt_tile &&
      (plan.gate_up.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kGateM32 ||
       plan.gate_up.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kGateM48 ||
       plan.gate_up.tile == group_gemm_cp_async::W4A8GemmPlan::Tile::kGateM64) &&
      hidden_size % 512 == 0 && plan.gate_up_split_k == 1 && total_num_seq > 0 &&
      grouped_x_bytes + grouped_scale_bytes <= down_output_bytes;

  if (!adapt_tile && !use_w13_tma && w4a8_kernels::can_fuse_prepare(shape, plan)) {
    if (!w4a8_kernels::launch_prepare(input_ptr, topk_ids_ptr, workspace, shape, plan, stream))
      return false;
  } else {
    // Split routing accumulates into seqlens above the shared 128-token cutoff.
    auto *seqlens_to_reset = num_seq > 128 || adapt_tile ? workspace.seqlens : nullptr;
    if (use_w13_tma) {
      if (seqlens_to_reset != nullptr &&
          cudaMemsetAsync(seqlens_to_reset, 0, num_experts * sizeof(int), stream) != cudaSuccess) {
        return false;
      }
    } else if (!w4a8_quantize_async<false>(input_ptr, workspace.gate_up_input,
                                           workspace.gate_up_input_scale, num_seq, hidden_size,
                                           stream, seqlens_to_reset, num_experts)) {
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
  if (use_w13_tma) {
    void *grouped_x = workspace.down_output;
    auto *grouped_scale =
        reinterpret_cast<float *>(static_cast<uint8_t *>(workspace.down_output) + grouped_x_bytes);
    if (!fused_quant_scatter_w4a8_async(grouped_x, grouped_scale, input_ptr, workspace.topk_pos,
                                        workspace.cu_seqlens, num_experts, num_seq, num_topk,
                                        hidden_size, stream)) {
      return false;
    }
    if (!group_gemm_cp_async::group_gemm_w4a8_scatter_async(
            gate_up_output, grouped_x, grouped_scale, gate_up_weight_ptr, gate_up_scale_ptr,
            gate_up_common_scale_ptr, /*row_indices=*/nullptr, workspace.seqlens,
            workspace.cu_seqlens, workspace.gate_up_task_map, plan.gate_up_task_map_len,
            total_num_seq, total_num_seq, 2 * intermediate_size, hidden_size, stream,
            gate_up_output_scale, swiglu_limit, plan.gate_up, selected_tile_count, adapt_narrow,
            plan.gate_up_split_k, /*grouped_input=*/true)) {
      return false;
    }
  } else {
    if (!group_gemm_cp_async::group_gemm_w4a8_scatter_async(
            gate_up_output, workspace.gate_up_input, workspace.gate_up_input_scale,
            gate_up_weight_ptr, gate_up_scale_ptr, gate_up_common_scale_ptr, workspace.row_indices,
            workspace.seqlens, workspace.cu_seqlens, workspace.gate_up_task_map,
            plan.gate_up_task_map_len, num_seq, total_num_seq, 2 * intermediate_size, hidden_size,
            stream, gate_up_output_scale, swiglu_limit, plan.gate_up, selected_tile_count,
            adapt_narrow, plan.gate_up_split_k)) {
      return false;
    }
  }

  if (!plan.gate_up.fuse_gate_up_quant &&
      !w4a8_quantize_async<true>(workspace.gate_up_output, workspace.down_input,
                                 workspace.down_input_scale, total_num_seq, intermediate_size,
                                 stream, nullptr, 0, swiglu_limit, plan.gate_up_split_k)) {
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
