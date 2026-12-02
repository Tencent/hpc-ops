// Copyright (C) 2026 Tencent.

#include "src/fuse_moe/fuse_moe.h"
#include "src/fuse_moe/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"

namespace hpc {
namespace fuse_moe {

W4A8MoePlan make_w4a8_moe_plan(const W4A8MoeShape &shape) {
  const auto [num_seq, num_topk, num_experts, hidden_size, intermediate_size] = shape;
  const int total_num_seq = num_seq * num_topk;
  const auto gate_up = group_gemm_cp_async::group_gemm_w4a8_plan(
      total_num_seq, 2 * intermediate_size, hidden_size, /*gate_up=*/true, num_seq);
  const auto down = group_gemm_cp_async::group_gemm_w4a8_plan(total_num_seq, hidden_size,
                                                              intermediate_size, /*gate_up=*/false);
  if (gate_up.tile_m <= 0 || gate_up.tile_m != down.tile_m || gate_up.tile_n <= 0 ||
      down.tile_n <= 0 || (2 * intermediate_size) % gate_up.tile_n != 0 ||
      hidden_size % down.tile_n != 0)
    return {};
  const int gate_up_num_tile_n = 2 * intermediate_size / gate_up.tile_n;
  const int down_num_tile_n = hidden_size / down.tile_n;

  // Both GEMMs share the routing tile prefix. Each active expert can add one partial M tile.
  const int active_experts = total_num_seq < num_experts ? total_num_seq : num_experts;
  const int max_tile_m = (total_num_seq + active_experts * (gate_up.tile_m - 1)) / gate_up.tile_m;
  return {total_num_seq,
          gate_up,
          down,
          gate_up_num_tile_n,
          down_num_tile_n,
          max_tile_m * gate_up_num_tile_n,
          max_tile_m * down_num_tile_n};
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

  // Match the small-batch cutoff in count_and_build_indices_async.
  const bool split_routing = num_seq > 128;
  auto *seqlens_to_reset = split_routing ? workspace.seqlens : nullptr;
  if (!w4a8_quantize_async<false>(input_ptr, workspace.gate_up_input, workspace.gate_up_input_scale,
                                  num_seq, hidden_size, stream,
                                  seqlens_to_reset, num_experts)) {
    return false;
  }

  const int tile_m = plan.gate_up.tile_m;
  // The small-batch count lets W4A8 replace the standard map launch with its packed map.
  const bool pack_down_rows = !split_routing && tile_m == 8;
  fuse_moe_cp_async::count_and_build_indices_async(
      topk_ids_ptr, workspace.row_indices, workspace.topk_pos, workspace.seqlens,
      workspace.cu_seqlens, workspace.tiles, workspace.cu_tiles,
      pack_down_rows ? nullptr : workspace.gate_up_task_map,
      pack_down_rows ? nullptr : workspace.down_task_map, plan.gate_up_num_tile_n,
      plan.down_num_tile_n, plan.gate_up_task_map_len, plan.down_task_map_len,
      num_seq, num_topk, num_experts, /*rank_ep=*/0, tile_m, stream);
  if (pack_down_rows) {
    group_gemm_cp_async::launch_build_w4a8_task_maps(
        workspace.gate_up_task_map, workspace.down_task_map, workspace.cu_tiles, workspace.tiles,
        num_experts, plan.gate_up_num_tile_n, plan.down_num_tile_n, plan.gate_up_task_map_len,
        plan.down_task_map_len, workspace.cu_seqlens, stream);
  }

  void *gate_up_output = plan.gate_up.fuse_gate_up_quant ? workspace.down_input : workspace.gate_up_output;
  float *gate_up_output_scale = plan.gate_up.fuse_gate_up_quant ? workspace.down_input_scale : nullptr;
  if (!group_gemm_cp_async::group_gemm_w4a8_scatter_async(
          gate_up_output, workspace.gate_up_input, workspace.gate_up_input_scale,
          gate_up_weight_ptr, gate_up_scale_ptr, gate_up_common_scale_ptr, workspace.row_indices,
          workspace.seqlens, workspace.cu_seqlens, workspace.gate_up_task_map,
          plan.gate_up_task_map_len, num_seq, total_num_seq, 2 * intermediate_size, hidden_size,
          stream, gate_up_output_scale, swiglu_limit, plan.gate_up)) {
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
          hidden_size, intermediate_size, stream, plan.down)) {
    return false;
  }

  reduce_async(output_ptr, workspace.down_output, workspace.topk_pos, topk_scale_ptr,
               /*shared_output_ptr=*/nullptr, total_num_seq, num_seq, hidden_size, num_topk,
               /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc
