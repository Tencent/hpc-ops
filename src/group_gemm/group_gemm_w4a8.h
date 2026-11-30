// Copyright (C) 2026 Tencent.
#ifndef SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_
#define SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_

#include <cuda_runtime_api.h>
#include <stdint.h>

namespace hpc {
namespace group_gemm_cp_async {

struct W4A8GemmPlan {
  int tile_m;
  int tile_n;
  int stages;
};

// No GPU contents read. Both MoE GEMMs share tile_m for the same expanded_rows.
// Gate/up uses N=2*I, K=H and down uses N=H, K=I. H and I are multiples of 256.
// Unsupported dimensions return {0,0,0}; routing consumes the returned tile_m.
W4A8GemmPlan group_gemm_w4a8_plan(int expanded_rows, int n, int k, bool gate_up);

// x: FP8 [source_rows,K]; x_scale: FP32 [source_rows,K/128].
// w4: native packed-K int32 [E,K/64,8*N]; relative: opaque uint8 [E,K/32,N],
// physically [E,K128,N64,warp4,lane_group8,K32_4,rowpair2].
// common_scale: FP32 [E,N] in logical output-column order (gate then up for W13).
// seqlens/cu_seqlens and int4 task_map use the original hpc format.
// Each task is (expert, local_m_tile, n_tile,0); tail tasks have expert=-1.

// Gate/up gathers input using row_indices: int32 [output_rows].
// Output is grouped BF16 [output_rows,N], except paired gate/up plans
// (tile_n>=256): output is FP8 [output_rows,N/2] and output_scale must
// point to FP32 [output_rows,N/256]. Other plans require output_scale=nullptr.
// swiglu_limit applies to the paired gate/up epilogue.
bool group_gemm_w4a8_scatter_async(void *output, const void *x, const float *x_scale,
                                   const void *w4, const uint8_t *relative,
                                   const float *common_scale, const int *row_indices,
                                   const int *seqlens, const int *cu_seqlens, const void *task_map,
                                   int task_map_len, int source_rows, int output_rows, int n, int k,
                                   cudaStream_t stream, float *output_scale, float swiglu_limit);

// Down uses grouped input and writes grouped BF16 [output_rows,N].
bool group_gemm_w4a8_multistage_async(void *output, const void *x, const float *x_scale,
                                      const void *w4, const uint8_t *relative,
                                      const float *common_scale, const int *seqlens,
                                      const int *cu_seqlens, const void *task_map, int task_map_len,
                                      int source_rows, int output_rows, int n, int k,
                                      cudaStream_t stream);

}  // namespace group_gemm_cp_async
}  // namespace hpc
#endif  // SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_
