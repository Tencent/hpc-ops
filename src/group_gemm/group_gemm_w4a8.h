// Copyright (C) 2026 Tencent.
#ifndef SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_
#define SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_

#include <cuda_runtime_api.h>
#include <stdint.h>

namespace hpc {
namespace group_gemm_cp_async {

namespace w4a8_detail {

// Active M8 down tasks can store the expert's first row and row count in w.
// Keep the sign bit clear and reserve zero for lookup via the expert arrays.
inline constexpr int kRowCountBits = 16;
inline constexpr int kMaxRowCount = (1 << kRowCountBits) - 1;
inline constexpr int kMaxFirstRow = kMaxRowCount >> 1;
inline constexpr int kNoRowBounds = 0;

__host__ __device__ constexpr int pack_down_task_rows(int first, int rows) {
  return first >= 0 && first <= kMaxFirstRow && rows > 0 && rows <= kMaxRowCount
             ? (first << kRowCountBits) | rows
             : kNoRowBounds;
}

__host__ __device__ constexpr int down_task_first_row(int packed) {
  return packed >> kRowCountBits;
}

__host__ __device__ constexpr int down_task_row_count(int packed) {
  return packed & kMaxRowCount;
}

}  // namespace w4a8_detail
// Build W4A8 M8 task maps with row bounds in the down map.
void launch_build_w4a8_task_maps(void *gateup_task_map, void *down_task_map,
                                 const int *cu_tiles, const int *tiles, int num_group,
                                 int gate_up_num_tile_n, int down_num_tile_n,
                                 int gateup_task_map_len, int down_task_map_len,
                                 const int *down_row_prefix, cudaStream_t stream);

struct W4A8GemmPlan {
  enum class Tile {
    kInvalid,
    kGateM8N64,
    kGateM8N128,
    kGateM8N256,
    kGateM8N256ThreeStage,
    kGateM16,
    kGateM40,
    kDownM8,
    kDownM16,
    kDownM40,
  };

  Tile tile;
  int tile_m;
  int tile_n;
  bool fuse_gate_up_quant;
};

// No GPU contents read. Both MoE GEMMs share tile_m for the same expanded_rows.
// Gate/up uses N=2*I, K=H and down uses N=H, K=I. H and I are multiples of 256.
// Unsupported dimensions return an empty plan. Gate/up can use the original token count.
W4A8GemmPlan group_gemm_w4a8_plan(int expanded_rows, int n, int k, bool gate_up,
                                  int input_rows = 0);

// x: FP8 [source_rows,K]; x_scale: FP32 [source_rows,K/128].
// w4: native packed-K int32 [E,K/64,8*N]; relative: opaque uint8 [E,K/32,N],
// physically [E,K128,N64,warp4,lane_group8,K32_4,rowpair2].
// common_scale: FP32 [E,N] in logical output-column order (gate then up for W13).
// Each task is (expert, local_m_tile, n_tile, packed_rows); tail tasks have expert=-1.
// Only M8 down tasks can carry packed row bounds. A zero packed_rows selects
// the expert's row bounds in seqlens/cu_seqlens.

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
                                   cudaStream_t stream, float *output_scale, float swiglu_limit,
                                   const W4A8GemmPlan &plan);

// Down uses grouped input and writes grouped BF16 [output_rows,N].
bool group_gemm_w4a8_multistage_async(void *output, const void *x, const float *x_scale,
                                      const void *w4, const uint8_t *relative,
                                      const float *common_scale, const int *seqlens,
                                      const int *cu_seqlens, const void *task_map, int task_map_len,
                                      int source_rows, int output_rows, int n, int k,
                                      cudaStream_t stream, const W4A8GemmPlan &plan);

}  // namespace group_gemm_cp_async
}  // namespace hpc
#endif  // SRC_GROUP_GEMM_GROUP_GEMM_W4A8_H_
