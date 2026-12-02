// Copyright (C) 2026 Tencent.

#include <cuda_runtime.h>
#include <stdint.h>

#include "src/group_gemm/group_gemm_w4a8.h"

namespace hpc {
namespace group_gemm_cp_async {

namespace {

// Fill both W4A8 maps, packing row bounds in the down map.
__global__ void build_w4a8_task_maps_kernel(int4 *gateup_task_map, int4 *down_task_map,
                                           const int *cu_tiles_ptr, const int *tiles_ptr,
                                           int num_group, int gate_up_num_tile_n,
                                           int down_num_tile_n, int gateup_task_map_len,
                                           int down_task_map_len, const int *down_row_prefix) {
  cudaGridDependencySynchronize();
  int igroup = blockIdx.x;
  if (igroup < num_group) {
    int start = cu_tiles_ptr[igroup];
    int num_tm = tiles_ptr[igroup];

    int total_gu = (gateup_task_map != nullptr) ? num_tm * gate_up_num_tile_n : 0;
    int total_dn = (down_task_map != nullptr) ? num_tm * down_num_tile_n : 0;
    int total = total_gu + total_dn;
    int packed_rows = 0;
    if (total_dn != 0) {
      const int first = down_row_prefix[igroup];
      packed_rows =
          w4a8_detail::pack_down_task_rows(first, down_row_prefix[igroup + 1] - first);
    }

    for (int i = threadIdx.x; i < total; i += blockDim.x) {
      if (i < total_gu) {
        int itm = i / gate_up_num_tile_n;
        int itn = i - itm * gate_up_num_tile_n;
        int off = (start + itm) * gate_up_num_tile_n + itn;
        int4 v;
        v.x = igroup;
        v.y = itm;
        v.z = itn;
        v.w = 0;
        gateup_task_map[off] = v;
      } else {
        int j = i - total_gu;
        int itm = j / down_num_tile_n;
        int itn = j - itm * down_num_tile_n;
        int off = (start + itm) * down_num_tile_n + itn;
        int4 v;
        v.x = igroup;
        v.y = itm;
        v.z = itn;
        v.w = packed_rows;
        down_task_map[off] = v;
      }
    }
  } else {
    int tail_id = blockIdx.x - num_group;
    int tail_blocks = gridDim.x - num_group;
    int total_used = cu_tiles_ptr[num_group];
    int4 sentinel;
    sentinel.x = -1;
    sentinel.y = 0;
    sentinel.z = 0;
    sentinel.w = 0;
    int stride = tail_blocks * blockDim.x;
    if (gateup_task_map != nullptr) {
      int used = total_used * gate_up_num_tile_n;
      for (int i = used + tail_id * blockDim.x + threadIdx.x; i < gateup_task_map_len;
           i += stride) {
        gateup_task_map[i] = sentinel;
      }
    }
    if (down_task_map != nullptr) {
      int used = total_used * down_num_tile_n;
      for (int i = used + tail_id * blockDim.x + threadIdx.x; i < down_task_map_len; i += stride) {
        down_task_map[i] = sentinel;
      }
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

constexpr int kTaskMapBlockSize = 128;

static int two_task_maps_grid(int num_group, int gateup_task_map_len, int down_task_map_len) {
  const int64_t total_bytes =
      (static_cast<int64_t>(gateup_task_map_len) + static_cast<int64_t>(down_task_map_len)) * 16;
  constexpr int kBytesPerBlock = kTaskMapBlockSize * 16 * 8;
  const int tail_blocks = static_cast<int>((total_bytes + kBytesPerBlock - 1) / kBytesPerBlock);
  return num_group + (tail_blocks < 1 ? 1 : (tail_blocks > 32 ? 32 : tail_blocks));
}

}  // namespace

void launch_build_w4a8_task_maps(void *gateup_task_map, void *down_task_map,
                                 const int *cu_tiles, const int *tiles, int num_group,
                                 int gate_up_num_tile_n, int down_num_tile_n,
                                 int gateup_task_map_len, int down_task_map_len,
                                 const int *down_row_prefix, cudaStream_t stream) {
  const int grid = two_task_maps_grid(num_group, gateup_task_map_len, down_task_map_len);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  auto cfg = cudaLaunchConfig_t{dim3(grid), dim3(kTaskMapBlockSize), 0, stream, &attr, 1};
  cudaLaunchKernelEx(&cfg, build_w4a8_task_maps_kernel,
                     static_cast<int4 *>(gateup_task_map), static_cast<int4 *>(down_task_map),
                     cu_tiles, tiles, num_group, gate_up_num_tile_n, down_num_tile_n,
                     gateup_task_map_len, down_task_map_len, down_row_prefix);
}

}  // namespace group_gemm_cp_async
}  // namespace hpc
