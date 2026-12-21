// Copyright (C) 2026 Tencent.

#ifndef SRC_FUSE_MOE_FUSE_MOE_W4A8_H_
#define SRC_FUSE_MOE_FUSE_MOE_W4A8_H_

#include <cuda_runtime_api.h>
#include <stdint.h>

#include "src/group_gemm/group_gemm_w4a8.h"

namespace hpc {
namespace fuse_moe {

struct W4A8MoeShape {
  int num_seq;
  int top_k;
  int num_experts;
  int hidden_size;
  int intermediate_size;
};

struct W4A8MoePlan {
  int total_num_seq;
  group_gemm_cp_async::W4A8GemmPlan gate_up;
  group_gemm_cp_async::W4A8GemmPlan down;
  int gate_up_num_tile_n;
  int down_num_tile_n;
  int gate_up_task_map_len;
  int down_task_map_len;
  int gate_up_split_k = 1;
};

// Views into per-call scratch storage owned by the entry point.
struct W4A8MoeWorkspace {
  void *gate_up_input;
  float *gate_up_input_scale;
  void *down_input;
  float *down_input_scale;
  void *gate_up_output;
  void *down_output;
  int *row_indices;
  int *topk_pos;
  int *seqlens;
  int *cu_seqlens;
  int *tiles;
  int *cu_tiles;
  void *gate_up_task_map;
  void *down_task_map;
};

W4A8MoePlan make_w4a8_moe_plan(const W4A8MoeShape &shape);

bool fuse_moe_w4a8_async(void *output_ptr, const void *input_ptr, const void *gate_up_weight_ptr,
                         const uint8_t *gate_up_scale_ptr, const float *gate_up_common_scale_ptr,
                         const void *down_weight_ptr, const uint8_t *down_scale_ptr,
                         const float *down_common_scale_ptr, const int *topk_ids_ptr,
                         const float *topk_scale_ptr, const W4A8MoeWorkspace &workspace,
                         const W4A8MoeShape &shape, const W4A8MoePlan &plan, float swiglu_limit,
                         cudaStream_t stream);

}  // namespace fuse_moe
}  // namespace hpc
#endif  // SRC_FUSE_MOE_FUSE_MOE_W4A8_H_
