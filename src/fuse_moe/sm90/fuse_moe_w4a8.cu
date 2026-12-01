// Copyright (C) 2026 Tencent.

#include "src/fuse_moe/fuse_moe.h"
#include "src/fuse_moe/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"
#include "src/group_gemm/group_gemm_w4a8.h"

namespace hpc {
namespace fuse_moe {

W4A8MoePlan make_w4a8_moe_plan(const W4A8MoeShape &shape) {
  const auto [num_seq, num_topk, num_experts, hidden_size, intermediate_size] = shape;
  const int total_num_seq = num_seq * num_topk;
  const auto gate_up = group_gemm_cp_async::group_gemm_w4a8_plan(
      total_num_seq, 2 * intermediate_size, hidden_size, /*gate_up=*/true);
  const auto down = group_gemm_cp_async::group_gemm_w4a8_plan(total_num_seq, hidden_size,
                                                              intermediate_size, /*gate_up=*/false);
  const int gate_up_num_tile_n = 2 * intermediate_size / gate_up.tile_n;
  const int down_num_tile_n = hidden_size / down.tile_n;

  // Both GEMMs share the routing tile prefix. Each active expert can add one partial M tile.
  const int active_experts = total_num_seq < num_experts ? total_num_seq : num_experts;
  const int max_tile_m = (total_num_seq + active_experts * (gate_up.tile_m - 1)) / gate_up.tile_m;
  return {total_num_seq,
          gate_up.tile_m,
          gate_up_num_tile_n,
          down_num_tile_n,
          max_tile_m * gate_up_num_tile_n,
          max_tile_m * down_num_tile_n,
          gate_up.tile_n >= 256};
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

  if (!w4a8_quantize_async<false>(input_ptr, workspace.gate_up_input, workspace.gate_up_input_scale,
                                  num_seq, hidden_size, stream,
                                  num_seq > 128 ? workspace.seqlens : nullptr, num_experts)) {
    return false;
  }

  fuse_moe_cp_async::count_and_build_indices_async(
      topk_ids_ptr, workspace.row_indices, workspace.topk_pos, workspace.seqlens,
      workspace.cu_seqlens, workspace.tiles, workspace.cu_tiles, workspace.gate_up_task_map,
      workspace.down_task_map, plan.gate_up_num_tile_n, plan.down_num_tile_n,
      plan.gate_up_task_map_len, plan.down_task_map_len, num_seq, num_topk, num_experts,
      /*rank_ep=*/0, plan.tile_m, stream);

  void *gate_up_output = plan.fuse_gate_up_quant ? workspace.down_input : workspace.gate_up_output;
  float *gate_up_output_scale = plan.fuse_gate_up_quant ? workspace.down_input_scale : nullptr;
  if (!group_gemm_cp_async::group_gemm_w4a8_scatter_async(
          gate_up_output, workspace.gate_up_input, workspace.gate_up_input_scale,
          gate_up_weight_ptr, gate_up_scale_ptr, gate_up_common_scale_ptr, workspace.row_indices,
          workspace.seqlens, workspace.cu_seqlens, workspace.gate_up_task_map,
          plan.gate_up_task_map_len, num_seq, total_num_seq, 2 * intermediate_size, hidden_size,
          stream, gate_up_output_scale, swiglu_limit)) {
    return false;
  }

  if (!plan.fuse_gate_up_quant &&
      !w4a8_quantize_async<true>(workspace.gate_up_output, workspace.down_input,
                                workspace.down_input_scale, total_num_seq, intermediate_size,
                                stream, nullptr, 0, swiglu_limit)) {
    return false;
  }

  if (!group_gemm_cp_async::group_gemm_w4a8_multistage_async(
          workspace.down_output, workspace.down_input, workspace.down_input_scale, down_weight_ptr,
          down_scale_ptr, down_common_scale_ptr, workspace.seqlens, workspace.cu_seqlens,
          workspace.down_task_map, plan.down_task_map_len, total_num_seq, total_num_seq,
          hidden_size, intermediate_size, stream)) {
    return false;
  }

  reduce_async(output_ptr, workspace.down_output, workspace.topk_pos, topk_scale_ptr,
               /*shared_output_ptr=*/nullptr, total_num_seq, num_seq, hidden_size, num_topk,
               /*use_pdl=*/true, stream);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc
