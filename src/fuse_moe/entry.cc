// Copyright (C) 2026 Tencent.

#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cmath>
#include <limits>
#include <tuple>

#include "src/fuse_moe/fuse_moe.h"
#include "src/fuse_moe/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe_mxfp8.h"
#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/utils/utils.h"

namespace hpc {
namespace fuse_moe {

static torch::Tensor allocate_w4a8_workspace(const W4A8MoeShape &shape, const W4A8MoePlan &plan,
                                             const torch::Tensor &x, W4A8MoeWorkspace &workspace) {
  constexpr int64_t kAlignment = 256;
  constexpr int64_t kTaskMapEntryBytes = 4 * sizeof(int);
  const int64_t num_seq = shape.num_seq;
  const int64_t rows = plan.total_num_seq;
  const int64_t hidden = shape.hidden_size;
  const int64_t intermediate = shape.intermediate_size;
  const int64_t experts = shape.num_experts;
  int64_t bytes = 0;
  const auto reserve = [&](int64_t size) {
    const int64_t offset = bytes;
    bytes += (size + kAlignment - 1) / kAlignment * kAlignment;
    return offset;
  };

  const auto gate_up_input = reserve(num_seq * hidden);
  const auto gate_up_input_scale = reserve(num_seq * (hidden / 128) * sizeof(float));
  const auto down_input = reserve(rows * intermediate);
  const auto down_input_scale = reserve(rows * (intermediate / 128) * sizeof(float));
  const auto element_bytes = x.element_size();
  const auto gate_up_output = reserve(
      plan.gate_up.fuse_gate_up_quant
          ? 0
          : static_cast<int64_t>(plan.gate_up_split_k) * rows * (2 * intermediate) *
                (plan.gate_up_split_k > 1 ? static_cast<int64_t>(sizeof(float)) : element_bytes));
  const auto down_output = reserve(rows * hidden * element_bytes);
  const auto row_indices = reserve(rows * sizeof(int));
  const auto topk_pos = reserve(rows * sizeof(int));
  const auto seqlens = reserve(experts * sizeof(int));
  const auto cu_seqlens = reserve((experts + 1) * sizeof(int));
  const auto tiles = reserve(experts * sizeof(int));
  const auto cu_tiles = reserve((experts + 1) * sizeof(int));
  const auto gate_up_task_map = reserve(plan.gate_up_task_map_len * kTaskMapEntryBytes);
  const auto down_task_map = reserve(plan.down_task_map_len * kTaskMapEntryBytes);

  auto storage = torch::empty({bytes}, x.options().dtype(torch::kUInt8));
  auto *base = static_cast<uint8_t *>(storage.mutable_data_ptr());
  workspace.gate_up_input = base + gate_up_input;
  workspace.gate_up_input_scale = reinterpret_cast<float *>(base + gate_up_input_scale);
  workspace.down_input = base + down_input;
  workspace.down_input_scale = reinterpret_cast<float *>(base + down_input_scale);
  workspace.gate_up_output = plan.gate_up.fuse_gate_up_quant ? nullptr : base + gate_up_output;
  workspace.down_output = base + down_output;
  workspace.row_indices = reinterpret_cast<int *>(base + row_indices);
  workspace.topk_pos = reinterpret_cast<int *>(base + topk_pos);
  workspace.seqlens = reinterpret_cast<int *>(base + seqlens);
  workspace.cu_seqlens = reinterpret_cast<int *>(base + cu_seqlens);
  workspace.tiles = reinterpret_cast<int *>(base + tiles);
  workspace.cu_tiles = reinterpret_cast<int *>(base + cu_tiles);
  workspace.gate_up_task_map = base + gate_up_task_map;
  workspace.down_task_map = base + down_task_map;
  return storage;
}

static torch::Tensor run_fuse_moe_w4a8(const torch::Tensor &x, const torch::Tensor &w13,
                                       const torch::Tensor &s13, const torch::Tensor &ss13,
                                       const torch::Tensor &w2, const torch::Tensor &s2,
                                       const torch::Tensor &ss2, const torch::Tensor &topk_ids,
                                       const torch::Tensor &topk_weights,
                                       std::optional<torch::Tensor> output,
                                       std::optional<double> swiglu_limit) {
  const torch::Tensor *inputs[] = {&x, &w13, &s13, &ss13, &w2, &s2, &ss2, &topk_ids, &topk_weights};
  for (const auto *tensor : inputs) {
    TORCH_CHECK(tensor->is_cuda() && tensor->is_contiguous(),
                "all inputs must be cuda + contiguous");
    TORCH_CHECK(tensor->device() == x.device(), "all inputs must be on the same device");
  }
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2, "x must be BF16 [M,H]");
  TORCH_CHECK(w13.dtype() == torch::kInt32 && w2.dtype() == torch::kInt32 && w13.dim() == 3 &&
                  w2.dim() == 3,
              "packed weights must be rank-3 int32 tensors");
  TORCH_CHECK(s13.dtype() == torch::kUInt8 && s2.dtype() == torch::kUInt8,
              "relative weight scales must be uint8");
  TORCH_CHECK(ss13.dtype() == torch::kFloat32 && ss2.dtype() == torch::kFloat32 &&
                  topk_weights.dtype() == torch::kFloat32,
              "common weight and Top-K scales must be FP32");
  const int64_t experts = w13.size(0);
  const int64_t hidden = x.size(1);
  // Packed W13 stores 8 int32 values per column and concatenates gate and up.
  const int64_t intermediate = w13.size(2) / 16;
  constexpr int kMaxIndex = std::numeric_limits<int>::max();
  TORCH_CHECK(experts >= 1 && experts <= 512, "number of experts must be in [1,512]");
  TORCH_CHECK(hidden > 0 && intermediate > 0 && hidden % 256 == 0 && intermediate % 256 == 0,
              "H and I must be positive multiples of 256");
  TORCH_CHECK(hidden <= kMaxIndex / 8 && intermediate <= kMaxIndex / 16,
              "packed weight row strides must fit int32");
  TORCH_CHECK(w13.sizes() == at::IntArrayRef({experts, hidden / 64, 16 * intermediate}) &&
                  w2.sizes() == at::IntArrayRef({experts, intermediate / 64, 8 * hidden}),
              "packed W13 and W2 shapes must match E, H and I");
  TORCH_CHECK(s13.sizes() == at::IntArrayRef({experts, hidden / 32, 2 * intermediate}) &&
                  s2.sizes() == at::IntArrayRef({experts, intermediate / 32, hidden}),
              "weight scales must match the corresponding packed weights");
  TORCH_CHECK(ss13.sizes() == at::IntArrayRef({experts, 2 * intermediate}) &&
                  ss2.sizes() == at::IntArrayRef({experts, hidden}),
              "common weight scales must have shape [E,2I] for W13 and [E,H] for W2");
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32 && topk_ids.dim() == 2 &&
                  topk_ids.size(0) == x.size(0) && topk_ids.size(1) >= 1 &&
                  topk_ids.size(1) <= 16 && topk_ids.size(1) <= experts &&
                  topk_weights.sizes() == topk_ids.sizes(),
              "Top-K tensors must have shape [M,K], 1<=K<=min(16,E), with int32 IDs");
  const int top_k = static_cast<int>(topk_ids.size(1));
  const int64_t max_width = hidden > 2 * intermediate ? hidden : 2 * intermediate;
  TORCH_CHECK(x.size(0) <= kMaxIndex / max_width / top_k,
              "expanded output element offsets must fit int32");
  float limit = 0.0f;
  if (swiglu_limit) {
    TORCH_CHECK(*swiglu_limit >= std::numeric_limits<float>::denorm_min() &&
                    *swiglu_limit <= std::numeric_limits<float>::max(),
                "swiglu_limit must be positive, finite, and representable in FP32");
    limit = static_cast<float>(*swiglu_limit);
  }
  for (const auto *tensor : {&x, &w13, &s13, &w2, &s2}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor->const_data_ptr()) % 16 == 0,
                "vectorized input and weight storage must be 16-byte aligned");
  }
  const c10::cuda::CUDAGuard device_guard(x.device());
  torch::Tensor y;
  if (output.has_value()) {
    y = output.value();
    TORCH_CHECK(y.device() == x.device() && y.dtype() == torch::kBFloat16 && y.is_contiguous() &&
                    y.sizes() == x.sizes(),
                "output must be contiguous BF16 [M,H] on the input device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(y.const_data_ptr()) % 16 == 0,
                "output must be 16-byte aligned");
    for (const auto *tensor : inputs) at::assert_no_overlap(y, *tensor);
  } else {
    y = torch::empty_like(x);
  }
  const W4A8MoeShape shape{static_cast<int>(x.size(0)), top_k, static_cast<int>(experts),
                           static_cast<int>(hidden), static_cast<int>(intermediate)};
  W4A8MoePlan plan{};
  HPC_ARCH_DISPATCH("fuse_moe_w4a8", 90, plan = make_w4a8_moe_plan(shape));
  if (shape.num_seq == 0) return y;
  TORCH_CHECK(plan.gate_up.tile_m > 0, "invalid W4A8 GEMM plan");
  W4A8MoeWorkspace workspace{};
  const auto workspace_storage = allocate_w4a8_workspace(shape, plan, x, workspace);
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  bool launched = false;
  HPC_ARCH_DISPATCH(
      "fuse_moe_w4a8", 90,
      launched = fuse_moe_w4a8_async(
          y.mutable_data_ptr(), x.const_data_ptr(), w13.const_data_ptr(),
          s13.const_data_ptr<uint8_t>(), ss13.const_data_ptr<float>(), w2.const_data_ptr(),
          s2.const_data_ptr<uint8_t>(), ss2.const_data_ptr<float>(), topk_ids.const_data_ptr<int>(),
          topk_weights.const_data_ptr<float>(), workspace, shape, plan, limit, stream));
  TORCH_CHECK(launched, "fuse_moe_w4a8 launch failed");
  return y;
}

torch::Tensor fuse_moe_w4a8_entry(const torch::Tensor &x, const torch::Tensor &w13,
                                  const torch::Tensor &s13, const torch::Tensor &ss13,
                                  const torch::Tensor &w2, const torch::Tensor &s2,
                                  const torch::Tensor &ss2, const torch::Tensor &topk_ids,
                                  const torch::Tensor &topk_weights,
                                  std::optional<double> swiglu_limit) {
  return run_fuse_moe_w4a8(x, w13, s13, ss13, w2, s2, ss2, topk_ids, topk_weights, std::nullopt,
                           swiglu_limit);
}

void fuse_moe_w4a8_out_entry(const torch::Tensor &x, const torch::Tensor &w13,
                             const torch::Tensor &s13, const torch::Tensor &ss13,
                             const torch::Tensor &w2, const torch::Tensor &s2,
                             const torch::Tensor &ss2, const torch::Tensor &topk_ids,
                             const torch::Tensor &topk_weights, const torch::Tensor &output,
                             std::optional<double> swiglu_limit) {
  run_fuse_moe_w4a8(x, w13, s13, ss13, w2, s2, ss2, topk_ids, topk_weights, output, swiglu_limit);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
count_and_gather_entry(const torch::Tensor &x, const torch::Tensor &topk_ids,
                       const int64_t num_expert, const int64_t rank_ep,
                       const int64_t intermediate_size, const int64_t num_seq_per_group_avg) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  TORCH_CHECK(x.device().is_cuda(), "x tensor must be cuda");
  TORCH_CHECK(topk_ids.device().is_cuda(), "topk_ids tensor must be cuda");
  TORCH_CHECK(x.is_contiguous(), "x tensor a must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids tensor a must be contiguous");
  TORCH_CHECK(x.size(0) == topk_ids.size(0), "x and topk_ids must share the same k");

  int num_seq = x.size(0);
  int hidden_size = x.size(1);
  int num_topk = topk_ids.size(1);

  auto options = x.options();
  torch::Tensor gate_up_input = torch::empty({num_seq * num_topk, hidden_size}, options);
  torch::Tensor gate_up_output =
      torch::empty({num_seq * num_topk, intermediate_size}, options.dtype(torch::kBFloat16));
  torch::Tensor down_input = torch::empty({num_seq * num_topk, intermediate_size / 2}, options);
  torch::Tensor down_output =
      torch::empty({num_seq * num_topk, hidden_size}, options.dtype(torch::kBFloat16));

  torch::Tensor topk_pos = torch::empty({num_seq, num_topk}, options.dtype(torch::kInt32));
  torch::Tensor seqlens = torch::zeros({num_expert}, options.dtype(torch::kInt32));
  torch::Tensor cu_seqlens = torch::empty({num_expert + 1}, options.dtype(torch::kInt32));
  torch::Tensor tiles = torch::empty({num_expert}, options.dtype(torch::kInt32));
  torch::Tensor cu_tiles = torch::empty({num_expert + 1}, options.dtype(torch::kInt32));
  torch::Tensor gate_up_tmas = torch::empty({num_expert * 2, 128}, options.dtype(torch::kInt8));
  torch::Tensor dowm_tmas = torch::empty({num_expert * 2, 128}, options.dtype(torch::kInt8));

  const auto *x_ptr = x.const_data_ptr();
  const auto *topk_ids_ptr = topk_ids.const_data_ptr();

  auto *gate_up_input_ptr = gate_up_input.mutable_data_ptr();
  auto *gate_up_output_ptr = gate_up_output.mutable_data_ptr();
  auto *down_input_ptr = down_input.mutable_data_ptr();
  auto *down_output_ptr = down_output.mutable_data_ptr();
  auto *topk_pos_ptr = topk_pos.mutable_data_ptr();
  auto *seqlens_ptr = seqlens.mutable_data_ptr();
  auto *cu_seqlens_ptr = cu_seqlens.mutable_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();
  auto *gate_up_tmas_ptr = gate_up_tmas.mutable_data_ptr();
  auto *dowm_tmas_ptr = dowm_tmas.mutable_data_ptr();

  HPC_ARCH_DISPATCH(
      "count_and_gather", 90,
      count_and_gather_async(gate_up_input_ptr, gate_up_output_ptr, down_input_ptr, down_output_ptr,
                             x_ptr, topk_ids_ptr, topk_pos_ptr, seqlens_ptr, cu_seqlens_ptr,
                             gate_up_tmas_ptr, dowm_tmas_ptr, tiles_ptr, cu_tiles_ptr, nullptr,
                             nullptr, num_seq, hidden_size, intermediate_size, num_topk, num_expert,
                             rank_ep, num_seq_per_group_avg, stream));

  return std::make_tuple(gate_up_input, gate_up_output, topk_pos, seqlens, cu_seqlens, tiles,
                         cu_tiles, gate_up_tmas, dowm_tmas);
}

torch::Tensor reduce_entry(const torch::Tensor &x, const torch::Tensor &topk_pos,
                           const torch::Tensor &topk_scale,
                           const std::optional<torch::Tensor> &shared_output) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  TORCH_CHECK(x.device().is_cuda(), "x tensor must be cuda");
  TORCH_CHECK(topk_pos.device().is_cuda(), "topk_pos tensor must be cuda");
  TORCH_CHECK(topk_scale.device().is_cuda(), "topk_scale tensor must be cuda");
  TORCH_CHECK(x.is_contiguous(), "x tensor must be contiguous");
  TORCH_CHECK(topk_pos.is_contiguous(), "topk_pos tensor must be contiguous");
  TORCH_CHECK(topk_scale.is_contiguous(), "topk_scale tensor must be contiguous");
  TORCH_CHECK(topk_pos.size(0) == topk_scale.size(0),
              "topk_pos and topk_scale must share the same num_seq");
  TORCH_CHECK(topk_pos.size(1) == topk_scale.size(1),
              "topk_pos and topk_scale must share the same num_topk");

  const void *shared_output_ptr = nullptr;
  if (shared_output.has_value()) {
    const auto shared_output_tensor = shared_output.value();
    TORCH_CHECK(shared_output_tensor.device().is_cuda(), "shared_output tensor must be cuda");
    TORCH_CHECK(shared_output_tensor.is_contiguous(), "shared_output tensor must be contiguous");
    TORCH_CHECK(shared_output_tensor.dtype() == torch::kBFloat16,
                "shared_output tensor dtype must be bfloat16");
    TORCH_CHECK(
        shared_output_tensor.size(0) == x.size(0) && shared_output_tensor.size(1) == x.size(1),
        "shared_output tensor shape must be same as x tensor");
    shared_output_ptr = shared_output_tensor.const_data_ptr();
  }

  int total_num_seq = x.size(0);
  int hidden_size = x.size(1);
  int num_seq = topk_pos.size(0);
  int num_topk = topk_pos.size(1);
  TORCH_CHECK(num_topk <= 128, "num_topk must less than or equal to 128");

  auto options = x.options();
  torch::Tensor y = torch::empty({num_seq, hidden_size}, options.dtype(torch::kBFloat16));

  const auto *x_ptr = x.const_data_ptr();
  const auto *topk_pos_ptr = topk_pos.const_data_ptr();
  const auto *topk_scale_ptr = topk_scale.const_data_ptr();

  auto *y_ptr = y.mutable_data_ptr();

  HPC_ARCH_DISPATCH("reduce", 90,
                    reduce_async(y_ptr, x_ptr, topk_pos_ptr, topk_scale_ptr, shared_output_ptr,
                                 total_num_seq, num_seq, hidden_size, num_topk, false, stream));

  return y;
}

torch::Tensor fuse_moe_cp_async_entry(
    const torch::Tensor &x, const torch::Tensor &gate_up_weight, const torch::Tensor &down_weight,
    const torch::Tensor &gate_up_scale, const torch::Tensor &down_scale,
    const torch::Tensor &act_and_mul_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_scale, std::optional<torch::Tensor> shared_output, int64_t rank_ep,
    int64_t num_expert_total, bool use_bf16_mul, std::optional<torch::Tensor> output) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  TORCH_CHECK(x.dtype() == torch::kFloat8_e4m3fn &&
                  gate_up_weight.dtype() == torch::kFloat8_e4m3fn &&
                  down_weight.dtype() == torch::kFloat8_e4m3fn,
              "x, gate_up_weight and down_weight dtype must be fp8_e4m3");
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids dtype must be int32");
  TORCH_CHECK(gate_up_scale.dtype() == torch::kFloat32 && down_scale.dtype() == torch::kFloat32 &&
                  act_and_mul_scale.dtype() == torch::kFloat32 &&
                  topk_scale.dtype() == torch::kFloat32,
              "gate_up_scale, down_scale, act_and_mul_scale and topk_scale dtype must be float32");

  TORCH_CHECK(x.device().is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(gate_up_weight.device().is_cuda(), "gate_up_weight must be a CUDA tensor");
  TORCH_CHECK(down_weight.device().is_cuda(), "down_weight must be a CUDA tensor");
  TORCH_CHECK(topk_ids.device().is_cuda(), "topk_ids must be a CUDA tensor");
  TORCH_CHECK(topk_scale.device().is_cuda(), "topk_scale must be a CUDA tensor");

  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(gate_up_weight.is_contiguous(), "gate_up_weight must be contiguous");
  TORCH_CHECK(down_weight.is_contiguous(), "down_weight must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  TORCH_CHECK(topk_scale.is_contiguous(), "topk_scale must be contiguous");

  TORCH_CHECK(x.size(0) == topk_ids.size(0), "x and topk_ids must share the same num_seq");
  TORCH_CHECK(topk_ids.size(0) == topk_scale.size(0),
              "topk_ids and topk_scale must share the same num_seq");
  TORCH_CHECK(topk_ids.size(1) == topk_scale.size(1),
              "topk_ids and topk_scale must share the same num_topk");
  TORCH_CHECK(x.size(1) == gate_up_weight.size(2), "x and gate_up_weight must share the same k");
  TORCH_CHECK(gate_up_weight.size(0) == down_weight.size(0),
              "gate_up_weight and down_weight must share the same num_expert");
  TORCH_CHECK(num_expert_total > 0, "num_expert_total must be positive");

  const void *shared_output_ptr = nullptr;
  if (shared_output.has_value()) {
    const auto &so = shared_output.value();
    TORCH_CHECK(so.device().is_cuda(), "shared_output must be a CUDA tensor");
    TORCH_CHECK(so.is_contiguous(), "shared_output must be contiguous");
    TORCH_CHECK(so.dtype() == torch::kBFloat16, "shared_output dtype must be bfloat16");
    TORCH_CHECK(so.size(0) == x.size(0) && so.size(1) == x.size(1),
                "shared_output shape must match x");
    shared_output_ptr = so.const_data_ptr();
  }

  int num_seq = x.size(0);
  int hidden_size = x.size(1);
  int num_expert_local = gate_up_weight.size(0);
  int intermediate_size = gate_up_weight.size(1);  // gate+up fused: 2 * actual_intermediate
  int num_topk = topk_ids.size(1);
  int total_num_seq = num_seq * num_topk;

  TORCH_CHECK(num_topk <= 128, "num_topk must be <= 128");
  TORCH_CHECK(num_expert_local <= 512, "num_expert_local must be <= 512, got ", num_expert_local);
  TORCH_CHECK(intermediate_size % 128 == 0,
              "gate_up_weight.size(1) (= 2 * intermediate_size) must be a multiple of 128; "
              "Down GEMM requires intermediate_size %% 64 == 0, got ",
              intermediate_size / 2);
  TORCH_CHECK(hidden_size % 64 == 0, "hidden_size must be a multiple of 64, got ", hidden_size);

  auto options = x.options();

  torch::Tensor y;
  void *y_ptr = nullptr;
  if (output.has_value()) {
    TORCH_CHECK(output.value().size(0) == num_seq && output.value().size(1) == hidden_size,
                "output shape must be [num_seq, hidden_size]");
    TORCH_CHECK(output.value().dtype() == torch::kBFloat16, "output dtype must be bfloat16");
    TORCH_CHECK(output.value().device().is_cuda(), "output must be a CUDA tensor");
    y_ptr = output.value().mutable_data_ptr();
  } else {
    y = torch::empty({num_seq, hidden_size}, options.dtype(torch::kBFloat16));
    y_ptr = y.mutable_data_ptr();
  }

  torch::Tensor gate_up_output =
      torch::empty({total_num_seq, intermediate_size}, options.dtype(torch::kBFloat16));

  torch::Tensor down_input =
      torch::empty({total_num_seq, intermediate_size / 2}, options.dtype(torch::kFloat8_e4m3fn));

  torch::Tensor down_output =
      torch::empty({total_num_seq, hidden_size}, options.dtype(torch::kBFloat16));

  torch::Tensor topk_pos = torch::empty({num_seq, num_topk}, options.dtype(torch::kInt32));

  torch::Tensor row_indices = torch::empty({total_num_seq}, options.dtype(torch::kInt32));

  torch::Tensor seqlens = torch::zeros({num_expert_local}, options.dtype(torch::kInt32));
  torch::Tensor cu_seqlens = torch::empty({num_expert_local + 1}, options.dtype(torch::kInt32));
  torch::Tensor tiles = torch::empty({num_expert_local}, options.dtype(torch::kInt32));
  torch::Tensor cu_tiles = torch::empty({num_expert_local + 1}, options.dtype(torch::kInt32));

  constexpr int kMinTileM = 8;
  constexpr int kGemmTileN = 64;
  int gate_up_num_tile_n = (intermediate_size + kGemmTileN - 1) / kGemmTileN;
  int down_num_tile_n = (hidden_size + kGemmTileN - 1) / kGemmTileN;
  int max_tile_m = total_num_seq / kMinTileM + num_expert_local;
  int gateup_task_map_len = max_tile_m * gate_up_num_tile_n;
  int down_task_map_len = max_tile_m * down_num_tile_n;

  torch::Tensor gateup_task_map =
      torch::empty({gateup_task_map_len, 4}, options.dtype(torch::kInt32));
  torch::Tensor down_task_map = torch::empty({down_task_map_len, 4}, options.dtype(torch::kInt32));
  auto *gateup_task_map_ptr = gateup_task_map.mutable_data_ptr();
  auto *down_task_map_ptr = down_task_map.mutable_data_ptr();

  const auto *x_ptr = x.const_data_ptr();
  const auto *topk_ids_ptr = topk_ids.const_data_ptr();
  const auto *topk_scale_ptr = topk_scale.const_data_ptr();
  const auto *gate_up_weight_ptr = gate_up_weight.const_data_ptr();
  const auto *gate_up_scale_ptr = gate_up_scale.const_data_ptr();
  const auto *act_and_mul_scale_ptr = act_and_mul_scale.const_data_ptr();
  const auto *down_weight_ptr = down_weight.const_data_ptr();
  const auto *down_scale_ptr = down_scale.const_data_ptr();

  auto *gate_up_output_ptr = gate_up_output.mutable_data_ptr();
  auto *down_input_ptr = down_input.mutable_data_ptr();
  auto *down_output_ptr = down_output.mutable_data_ptr();
  auto *topk_pos_ptr = topk_pos.mutable_data_ptr();
  auto *row_indices_ptr = row_indices.mutable_data_ptr();
  auto *seqlens_ptr = seqlens.mutable_data_ptr();
  auto *cu_seqlens_ptr = cu_seqlens.mutable_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();

  HPC_ARCH_DISPATCH(
      "fuse_moe_cp_async", 90,
      fuse_moe_cp_async::fuse_moe_cp_async(
          y_ptr, x_ptr, gate_up_output_ptr, gate_up_weight_ptr, gate_up_scale_ptr,
          act_and_mul_scale_ptr, down_input_ptr, down_output_ptr, down_weight_ptr, down_scale_ptr,
          topk_ids_ptr, topk_scale_ptr, topk_pos_ptr, row_indices_ptr, seqlens_ptr, cu_seqlens_ptr,
          tiles_ptr, cu_tiles_ptr, gateup_task_map_ptr, down_task_map_ptr, gateup_task_map_len,
          down_task_map_len, shared_output_ptr, num_seq, hidden_size, intermediate_size, num_topk,
          num_expert_total, num_expert_local, static_cast<int>(rank_ep), use_bf16_mul, stream));

  if (output.has_value()) {
    return output.value();
  }
  return y;
}

torch::Tensor fuse_moe_entry(const torch::Tensor &x, const torch::Tensor &gate_up_weight,
                             const torch::Tensor &down_weight, const torch::Tensor &gate_up_scale,
                             const torch::Tensor &down_scale,
                             const torch::Tensor &act_and_mul_scale, const torch::Tensor &topk_ids,
                             const torch::Tensor &topk_scale,
                             std::optional<torch::Tensor> shared_output, int64_t rank_ep,
                             int64_t num_expert_total, bool use_bf16_mul,
                             std::optional<torch::Tensor> output) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  TORCH_CHECK(x.dtype() == torch::kFloat8_e4m3fn &&
                  gate_up_weight.dtype() == torch::kFloat8_e4m3fn &&
                  down_weight.dtype() == torch::kFloat8_e4m3fn,
              "x, gate_up_weight and down_weight dtype must be fp8_e4m3");
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids dtype must be int32");
  TORCH_CHECK(gate_up_scale.dtype() == torch::kFloat32 && down_scale.dtype() == torch::kFloat32 &&
                  act_and_mul_scale.dtype() == torch::kFloat32 &&
                  topk_scale.dtype() == torch::kFloat32,
              "gate_up_scale, down_scale, act_and_mul_scale and topk_scale dtype must be float32");
  TORCH_CHECK(x.device().is_cuda(), "x tensor must be cuda");
  TORCH_CHECK(gate_up_weight.device().is_cuda(), "gate_up_weight tensor must be cuda");
  TORCH_CHECK(gate_up_scale.device().is_cuda(), "gate_up_scale tensor must be cuda");
  TORCH_CHECK(down_scale.device().is_cuda(), "down_scale tensor must be cuda");
  TORCH_CHECK(act_and_mul_scale.device().is_cuda(), "act_and_mul_scale tensor must be cuda");
  TORCH_CHECK(topk_ids.device().is_cuda(), "topk_ids tensor must be cuda");
  TORCH_CHECK(topk_scale.device().is_cuda(), "topk_scale tensor must be cuda");

  TORCH_CHECK(x.is_contiguous(), "x tensor must be contiguous");
  TORCH_CHECK(gate_up_weight.is_contiguous(), "gate_up_weight tensor must be contiguous");
  TORCH_CHECK(gate_up_scale.is_contiguous(), "gate_up_scale tensor must be contiguous");
  TORCH_CHECK(down_weight.is_contiguous(), "down_weight tensor must be contiguous");
  TORCH_CHECK(down_scale.is_contiguous(), "down_scale tensor must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids tensor must be contiguous");
  TORCH_CHECK(topk_scale.is_contiguous(), "topk_scale tensor must be contiguous");

  TORCH_CHECK(x.size(0) == topk_ids.size(0), "x and topk_ids must share the same num_seq");
  TORCH_CHECK(topk_ids.size(0) == topk_scale.size(0),
              "topk_ids and topk_scale must share the same num_seq");
  TORCH_CHECK(topk_ids.size(1) == topk_scale.size(1),
              "topk_ids and topk_scale must share the same num_topk");
  TORCH_CHECK(x.size(1) == gate_up_weight.size(2), "x and weight must share the same k");
  TORCH_CHECK(gate_up_weight.size(0) == down_weight.size(0),
              "gate_up_weight and down_weight must share the same num_expert");

  const void *shared_output_ptr = nullptr;
  if (shared_output.has_value()) {
    const auto shared_output_tensor = shared_output.value();
    TORCH_CHECK(shared_output_tensor.device().is_cuda(), "shared_output tensor must be cuda");
    TORCH_CHECK(shared_output_tensor.is_contiguous(), "shared_output tensor must be contiguous");
    TORCH_CHECK(shared_output_tensor.dtype() == torch::kBFloat16,
                "shared_output tensor dtype must be bfloat16");
    TORCH_CHECK(
        shared_output_tensor.size(0) == x.size(0) && shared_output_tensor.size(1) == x.size(1),
        "shared_output tensor shape must be same as x tensor");
    shared_output_ptr = shared_output_tensor.const_data_ptr();
  }

  int num_seq = x.size(0);
  int hidden_size = x.size(1);
  int num_expert = gate_up_weight.size(0);
  int intermediate_size = gate_up_weight.size(1);
  int num_topk = topk_ids.size(1);
  int aligned_size = 0;
  int num_tokens_per_group_avg = num_seq * num_topk / num_expert_total;
  TORCH_CHECK(num_topk <= 128, "num_topk must less than or equal to 128");

  if (intermediate_size / 2 <= 512 && (intermediate_size / 2) % 64 == 0 && hidden_size % 64 == 0) {
    return fuse_moe_cp_async_entry(x, gate_up_weight, down_weight, gate_up_scale, down_scale,
                                   act_and_mul_scale, topk_ids, topk_scale, shared_output, rank_ep,
                                   num_expert_total, use_bf16_mul, output);
  }

  auto options = x.options();
  torch::Tensor y;
  void *y_ptr = nullptr;
  if (output.has_value()) {
    TORCH_CHECK(output.value().size(0) == num_seq && output.value().size(1) == hidden_size,
                "output shape must be [num_tokens, hidden_size]");
    TORCH_CHECK(output.value().dtype() == torch::kBFloat16, "output dtype must be bfloat16");
    TORCH_CHECK(output.value().device().is_cuda(), "output must be cuda tensor");
    y_ptr = output.value().mutable_data_ptr();
  } else {
    y = torch::empty({num_seq, hidden_size}, options.dtype(torch::kBFloat16));
    y_ptr = y.mutable_data_ptr();
  }

  torch::Tensor gate_up_input = torch::empty({num_seq * num_topk, hidden_size}, options);
  torch::Tensor gate_up_output =
      torch::empty({num_seq * num_topk, intermediate_size}, options.dtype(torch::kBFloat16));
  torch::Tensor gate_up_tmas = torch::empty({num_expert * 2, 128}, options.dtype(torch::kInt8));
  torch::Tensor down_input = torch::empty({num_seq * num_topk, intermediate_size / 2}, options);
  torch::Tensor down_output =
      torch::empty({num_seq * num_topk, hidden_size}, options.dtype(torch::kBFloat16));
  torch::Tensor down_tmas = torch::empty({num_expert * 2, 128}, options.dtype(torch::kInt8));

  torch::Tensor topk_pos = torch::empty({num_seq, num_topk}, options.dtype(torch::kInt32));
  torch::Tensor seqlens = torch::zeros({num_expert}, options.dtype(torch::kInt32));
  torch::Tensor cu_seqlens = torch::empty({num_expert + 1}, options.dtype(torch::kInt32));
  torch::Tensor tiles = torch::empty({num_expert}, options.dtype(torch::kInt32));
  torch::Tensor cu_tiles = torch::empty({num_expert + 1}, options.dtype(torch::kInt32));

  if (num_tokens_per_group_avg <= 8) {
    aligned_size = 8;
  } else if (num_tokens_per_group_avg <= 16) {
    aligned_size = 16;
  } else if (num_tokens_per_group_avg <= 32) {
    aligned_size = 32;
  } else if (num_tokens_per_group_avg <= 48) {
    aligned_size = 48;
  } else if (num_tokens_per_group_avg <= 64) {
    aligned_size = 64;
  } else if (num_tokens_per_group_avg <= 96) {
    aligned_size = 48;
  } else if (num_tokens_per_group_avg <= 128) {
    aligned_size = 32;
  } else if (num_tokens_per_group_avg <= 144) {
    aligned_size = 48;
  } else {
    aligned_size = 64;
  }

  int num_sm = get_sm_count();
  constexpr int kTileN = 128;
  int num_gateup_tiles = ((num_seq + aligned_size - 1) / aligned_size) *
                         ((intermediate_size + kTileN - 1) / kTileN) * num_expert;
  int num_down_tiles = ((num_seq + aligned_size - 1) / aligned_size) *
                       ((hidden_size + kTileN - 1) / kTileN) * num_expert;
  int num_gateup_waves = (num_gateup_tiles + num_sm - 1) / num_sm + 1;
  int num_down_waves = (num_down_tiles + num_sm - 1) / num_sm + 1;
  torch::Tensor gateup_task_map;
  torch::Tensor down_task_map;
  void *gateup_task_map_ptr = nullptr;
  void *down_task_map_ptr = nullptr;

  if (num_tokens_per_group_avg <= 8) {
    gateup_task_map = torch::empty({num_gateup_waves, num_sm, 4}, options.dtype(torch::kInt32));
    gateup_task_map_ptr = gateup_task_map.mutable_data_ptr();
    down_task_map = torch::empty({num_down_waves, num_sm, 4}, options.dtype(torch::kInt32));
    down_task_map_ptr = down_task_map.mutable_data_ptr();
  }

  const auto *x_ptr = x.const_data_ptr();
  const auto *topk_ids_ptr = topk_ids.const_data_ptr();
  const auto *topk_scale_ptr = topk_scale.const_data_ptr();
  const auto *gate_up_weight_ptr = gate_up_weight.const_data_ptr();
  const auto *gate_up_scale_ptr = gate_up_scale.const_data_ptr();
  const auto *act_and_mul_scale_ptr = act_and_mul_scale.const_data_ptr();
  const auto *down_weight_ptr = down_weight.const_data_ptr();
  const auto *down_scale_ptr = down_scale.const_data_ptr();

  auto *topk_pos_ptr = topk_pos.mutable_data_ptr();
  auto *seqlens_ptr = seqlens.mutable_data_ptr();
  auto *cu_seqlens_ptr = cu_seqlens.mutable_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();
  auto *gate_up_input_ptr = gate_up_input.mutable_data_ptr();
  auto *gate_up_output_ptr = gate_up_output.mutable_data_ptr();
  auto *gate_up_tmas_ptr = gate_up_tmas.mutable_data_ptr();
  auto *down_input_ptr = down_input.mutable_data_ptr();
  auto *down_output_ptr = down_output.mutable_data_ptr();
  auto *down_tmas_ptr = down_tmas.mutable_data_ptr();

  HPC_ARCH_DISPATCH(
      "fuse_moe", 90,
      fuse_moe_async(y_ptr, x_ptr, gate_up_input_ptr, gate_up_output_ptr, gate_up_weight_ptr,
                     gate_up_scale_ptr, gate_up_tmas_ptr, act_and_mul_scale_ptr, down_input_ptr,
                     down_output_ptr, down_weight_ptr, down_scale_ptr, down_tmas_ptr, topk_ids_ptr,
                     topk_scale_ptr, topk_pos_ptr, seqlens_ptr, cu_seqlens_ptr, tiles_ptr,
                     cu_tiles_ptr, shared_output_ptr, gateup_task_map_ptr, down_task_map_ptr,
                     num_gateup_waves, num_down_waves, num_seq, hidden_size, intermediate_size,
                     num_topk, num_expert_total, num_expert, rank_ep, use_bf16_mul, stream));
  if (output.has_value()) {
    return output.value();
  } else {
    return y;
  }
}

torch::Tensor fuse_moe_blockwise_entry(
    const torch::Tensor &x, const torch::Tensor &x_scale, const torch::Tensor &gate_up_weight,
    const torch::Tensor &gate_up_weight_scale, const torch::Tensor &down_weight,
    const torch::Tensor &down_weight_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_scale, std::optional<torch::Tensor> shared_output, int64_t rank_ep,
    int64_t num_expert_total, std::optional<torch::Tensor> output) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  TORCH_CHECK(x.dtype() == torch::kFloat8_e4m3fn &&
                  gate_up_weight.dtype() == torch::kFloat8_e4m3fn &&
                  down_weight.dtype() == torch::kFloat8_e4m3fn,
              "x, gate_up_weight and down_weight dtype must be fp8_e4m3");
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids dtype must be int32");
  TORCH_CHECK(gate_up_weight_scale.dtype() == torch::kFloat32 &&
                  down_weight_scale.dtype() == torch::kFloat32 &&
                  topk_scale.dtype() == torch::kFloat32,
              "gate_up_scale, down_scale, act_and_mul_scale and topk_scale dtype must be float32");
  TORCH_CHECK(x.device().is_cuda(), "x tensor must be cuda");
  TORCH_CHECK(x_scale.device().is_cuda(), "x_scale tensor must be cuda");
  TORCH_CHECK(gate_up_weight.device().is_cuda(), "gate_up_weight tensor must be cuda");
  TORCH_CHECK(gate_up_weight_scale.device().is_cuda(), "gate_up_weight_scale tensor must be cuda");
  TORCH_CHECK(down_weight.device().is_cuda(), "down_weight tensor must be cuda");
  TORCH_CHECK(down_weight_scale.device().is_cuda(), "down_weight_scale tensor must be cuda");
  TORCH_CHECK(topk_ids.device().is_cuda(), "topk_ids tensor must be cuda");
  TORCH_CHECK(topk_scale.device().is_cuda(), "topk_scale tensor must be cuda");

  TORCH_CHECK(x.is_contiguous(), "x tensor must be contiguous");
  TORCH_CHECK(x_scale.is_contiguous(), "x_scale tensor must be contiguous");
  TORCH_CHECK(gate_up_weight.is_contiguous(), "gate_up_weight tensor must be contiguous");
  TORCH_CHECK(gate_up_weight_scale.is_contiguous(),
              "gate_up_weight_scale tensor must be contiguous");
  TORCH_CHECK(down_weight.is_contiguous(), "down_weight tensor must be contiguous");
  TORCH_CHECK(down_weight_scale.is_contiguous(), "down_weight_scale tensor must be contiguous");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids tensor must be contiguous");
  TORCH_CHECK(topk_scale.is_contiguous(), "topk_scale tensor must be contiguous");

  TORCH_CHECK(x.size(0) == topk_ids.size(0), "x and topk_ids must share the same num_tokens");
  TORCH_CHECK(topk_ids.size(0) == topk_scale.size(0),
              "topk_ids and topk_scale must share the same num_tokens");
  TORCH_CHECK(topk_ids.size(1) == topk_scale.size(1),
              "topk_ids and topk_scale must share the same num_topk");
  TORCH_CHECK(x.size(1) == gate_up_weight.size(2), "x and weight must share the same k");
  TORCH_CHECK(gate_up_weight.size(0) == down_weight.size(0),
              "gate_up_weight and down_weight must share the same num_expert");
  TORCH_CHECK(x_scale.size(0) == x.size(0), "x_scale and x must share the same nun_tokens");
  TORCH_CHECK(x_scale.size(1) == x.size(1) / 128, "x_scale must be per 128 blockwise quant");
  TORCH_CHECK(gate_up_weight_scale.size(1) == gate_up_weight.size(1) / 128,
              "gate_up_weight must be per 128 blockwise quant");
  TORCH_CHECK(gate_up_weight_scale.size(2) == (gate_up_weight.size(2) / 128 + 3) / 4 * 4,
              "gate_up_weight must be per 128 blockwise quant and must be aligned to 4");
  TORCH_CHECK(down_weight_scale.size(1) == down_weight.size(1) / 128,
              "down_weight must be per 128 blockwise quant");
  TORCH_CHECK(down_weight_scale.size(2) == (down_weight.size(2) / 128 + 3) / 4 * 4,
              "down_weight must be per 128 blockwise quant and must be aligned to 4");

  const void *shared_output_ptr = nullptr;
  if (shared_output.has_value()) {
    const auto shared_output_tensor = shared_output.value();
    TORCH_CHECK(shared_output_tensor.device().is_cuda(), "shared_output tensor must be cuda");
    TORCH_CHECK(shared_output_tensor.is_contiguous(), "shared_output tensor must be contiguous");
    TORCH_CHECK(shared_output_tensor.dtype() == torch::kBFloat16,
                "shared_output tensor dtype must be bfloat16");
    TORCH_CHECK(
        shared_output_tensor.size(0) == x.size(0) && shared_output_tensor.size(1) == x.size(1),
        "shared_output tensor shape must be same as x tensor");
    shared_output_ptr = shared_output_tensor.const_data_ptr();
  }

  int num_tokens = x.size(0);
  int hidden_size = x.size(1);
  int num_experts = gate_up_weight.size(0);
  int intermediate_size = gate_up_weight.size(1);
  int num_topk = topk_ids.size(1);
  int num_tokens_per_group_avg = num_tokens * num_topk / num_expert_total;
  int aligned_size = 0;
  int gate_up_weight_scale_lastdim_pad4 = gate_up_weight_scale.size(-1);
  int down_weight_scale_lastdim_pad4 = down_weight_scale.size(-1);

  TORCH_CHECK(num_topk <= 128, "num_topk must less than or equal to 128");

  if (num_tokens_per_group_avg <= 8) {
    aligned_size = 8;
  } else if (num_tokens_per_group_avg <= 16) {
    aligned_size = 16;
  } else if (num_tokens_per_group_avg <= 32) {
    aligned_size = 32;
  } else if (num_tokens_per_group_avg <= 48) {
    aligned_size = 48;
  } else if (num_tokens_per_group_avg <= 64) {
    aligned_size = 64;
  } else if (num_tokens_per_group_avg <= 96) {
    aligned_size = 48;
  } else if (num_tokens_per_group_avg <= 128) {
    aligned_size = 32;
  } else if (num_tokens_per_group_avg <= 144) {
    aligned_size = 48;
  } else {
    aligned_size = 64;
  }
  int num_padded_tokens =
      (num_tokens * num_topk + num_expert_total * aligned_size + aligned_size - 1) / aligned_size *
      aligned_size;

  auto options = x.options();
  torch::Tensor y;
  void *y_ptr = nullptr;
  if (output.has_value()) {
    TORCH_CHECK(output.value().size(0) == num_tokens && output.value().size(1) == hidden_size,
                "output shape must be [num_tokens, hidden_size]");
    TORCH_CHECK(output.value().dtype() == torch::kBFloat16, "output dtype must be bfloat16");
    TORCH_CHECK(output.value().device().is_cuda(), "output must be cuda tensor");
    y_ptr = output.value().mutable_data_ptr();
  } else {
    y = torch::empty({num_tokens, hidden_size}, options.dtype(torch::kBFloat16));
    y_ptr = y.mutable_data_ptr();
  }
  torch::Tensor gate_up_input =
      torch::empty({num_tokens * num_topk, hidden_size}, options.dtype(torch::kFloat8_e4m3fn));
  torch::Tensor gate_up_input_scale =
      torch::empty({x_scale.size(1), num_padded_tokens}, options.dtype(torch::kFloat32));
  torch::Tensor gate_up_output =
      torch::empty({num_tokens * num_topk, intermediate_size}, options.dtype(torch::kBFloat16));
  torch::Tensor gate_up_tmas = torch::empty({num_experts * 2, 128}, options.dtype(torch::kInt8));
  torch::Tensor down_input = torch::empty({num_tokens * num_topk, intermediate_size / 2},
                                          options.dtype(torch::kFloat8_e4m3fn));
  torch::Tensor down_input_scale = torch::empty({intermediate_size / 2 / 128, num_padded_tokens},
                                                options.dtype(torch::kFloat32));
  torch::Tensor down_output =
      torch::empty({num_tokens * num_topk, hidden_size}, options.dtype(torch::kBFloat16));
  torch::Tensor down_tmas = torch::empty({num_experts * 2, 128}, options.dtype(torch::kInt8));
  torch::Tensor topk_pos = torch::empty({num_tokens, num_topk}, options.dtype(torch::kInt32));
  torch::Tensor num_tokens_per_group = torch::zeros({num_experts}, options.dtype(torch::kInt32));
  torch::Tensor cu_num_tokens_per_group =
      torch::empty({num_experts + 1}, options.dtype(torch::kInt32));
  torch::Tensor tiles = torch::empty({num_experts}, options.dtype(torch::kInt32));
  torch::Tensor cu_tiles = torch::empty({num_experts + 1}, options.dtype(torch::kInt32));

  int num_sm = get_sm_count();
  constexpr int kTileN = 128;
  int num_gateup_tiles = ((num_tokens + aligned_size - 1) / aligned_size) *
                         ((intermediate_size + kTileN - 1) / kTileN) * num_experts;
  int num_down_tiles = ((num_tokens + aligned_size - 1) / aligned_size) *
                       ((hidden_size + kTileN - 1) / kTileN) * num_experts;
  int num_gateup_waves = (num_gateup_tiles + num_sm - 1) / num_sm + 1;
  int num_down_waves = (num_down_tiles + num_sm - 1) / num_sm + 1;
  torch::Tensor gateup_task_map;
  torch::Tensor down_task_map;
  void *gateup_task_map_ptr = nullptr;
  void *down_task_map_ptr = nullptr;

  if (num_tokens_per_group_avg <= 8) {
    gateup_task_map = torch::empty({num_gateup_waves, num_sm, 4}, options.dtype(torch::kInt32));
    gateup_task_map_ptr = gateup_task_map.mutable_data_ptr();
    down_task_map = torch::empty({num_down_waves, num_sm, 4}, options.dtype(torch::kInt32));
    down_task_map_ptr = down_task_map.mutable_data_ptr();
  }

  const auto *x_ptr = x.const_data_ptr();
  const auto *x_scale_ptr = x_scale.const_data_ptr();
  const auto *topk_ids_ptr = topk_ids.const_data_ptr();
  const auto *topk_scale_ptr = topk_scale.const_data_ptr();
  const auto *gate_up_weight_ptr = gate_up_weight.const_data_ptr();
  const auto *gate_up_weight_scale_ptr = gate_up_weight_scale.const_data_ptr();
  const auto *down_weight_ptr = down_weight.const_data_ptr();
  const auto *down_weight_scale_ptr = down_weight_scale.const_data_ptr();

  auto *topk_pos_ptr = topk_pos.mutable_data_ptr();
  auto *num_tokens_per_group_ptr = num_tokens_per_group.mutable_data_ptr();
  auto *cu_num_tokens_per_group_ptr = cu_num_tokens_per_group.mutable_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();
  auto *gate_up_input_ptr = gate_up_input.mutable_data_ptr();
  auto *gate_up_input_scale_ptr = gate_up_input_scale.mutable_data_ptr();
  auto *gate_up_output_ptr = gate_up_output.mutable_data_ptr();
  auto *gate_up_tmas_ptr = gate_up_tmas.mutable_data_ptr();
  auto *down_input_ptr = down_input.mutable_data_ptr();
  auto *down_input_scale_ptr = down_input_scale.mutable_data_ptr();
  auto *down_output_ptr = down_output.mutable_data_ptr();
  auto *down_tmas_ptr = down_tmas.mutable_data_ptr();

  HPC_ARCH_DISPATCH(
      "fuse_moe_blockwise", 90,
      fuse_moe_blockwise_async(
          y_ptr, x_ptr, x_scale_ptr, gate_up_input_ptr, gate_up_input_scale_ptr, gate_up_output_ptr,
          gate_up_weight_ptr, gate_up_weight_scale_ptr, gate_up_tmas_ptr, down_input_ptr,
          down_input_scale_ptr, down_output_ptr, down_weight_ptr, down_weight_scale_ptr,
          down_tmas_ptr, topk_ids_ptr, topk_scale_ptr, topk_pos_ptr, num_tokens_per_group_ptr,
          cu_num_tokens_per_group_ptr, tiles_ptr, cu_tiles_ptr, shared_output_ptr,
          gateup_task_map_ptr, down_task_map_ptr, num_gateup_waves, num_down_waves, num_tokens,
          num_padded_tokens, hidden_size, intermediate_size, num_topk, num_expert_total,
          num_experts, gate_up_weight_scale_lastdim_pad4, down_weight_scale_lastdim_pad4, rank_ep,
          stream));
  if (output.has_value()) {
    return output.value();
  } else {
    return y;
  }
}

torch::Tensor fuse_moe_mxfp8_entry(
    const torch::Tensor &x, const torch::Tensor &x_scale, const torch::Tensor &gate_up_weight,
    const torch::Tensor &gate_up_weight_scale, const torch::Tensor &down_weight,
    const torch::Tensor &down_weight_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_scale, std::optional<torch::Tensor> shared_output, int64_t rank_ep,
    int64_t num_expert_total, double limit, std::optional<torch::Tensor> output) {
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  int num_tokens = static_cast<int>(x.size(0));
  int hidden_size = static_cast<int>(x.size(1));
  int num_topk = static_cast<int>(topk_ids.size(1));
  int num_experts = static_cast<int>(gate_up_weight.size(0));
  auto options = x.options();

  // limit <= 0 or inf means no SwiGLU clamp, which the kernel spells as inf.
  TORCH_CHECK(!std::isnan(limit), "limit must not be NaN");
  float swiglu_limit = std::numeric_limits<float>::infinity();
  if (limit > 0.0 && limit != std::numeric_limits<double>::infinity()) {
    TORCH_CHECK(limit <= std::numeric_limits<float>::max() && static_cast<float>(limit) > 0.f,
                "positive limit must be representable as float32");
    swiglu_limit = static_cast<float>(limit);
  }

  TORCH_CHECK(x.dtype() == torch::kFloat8_e4m3fn, "x must be float8_e4m3fn");
  // mxfp8 weights are float8_e4m3fn; mxfp4 weights are uint8 with two e2m1 per byte, so their
  // last dim is halved.
  bool is_fp4 = gate_up_weight.dtype() == torch::kUInt8;
  TORCH_CHECK((!is_fp4 && gate_up_weight.dtype() == torch::kFloat8_e4m3fn &&
               down_weight.dtype() == torch::kFloat8_e4m3fn) ||
                  (is_fp4 && down_weight.dtype() == torch::kUInt8),
              "gate_up_weight and down_weight must both be float8_e4m3fn (mxfp8) or both be "
              "uint8 (packed mxfp4)");
  TORCH_CHECK(x_scale.dtype() == torch::kUInt8 && gate_up_weight_scale.dtype() == torch::kUInt8 &&
                  down_weight_scale.dtype() == torch::kUInt8,
              "scales must be uint8 UE8M0 bytes in layout_128x4");
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32, "topk_ids must be int32");
  TORCH_CHECK(topk_scale.dtype() == torch::kFloat32, "topk_scale must be float32");
  for (const auto *t : {&x, &x_scale, &gate_up_weight, &gate_up_weight_scale, &down_weight,
                        &down_weight_scale, &topk_ids, &topk_scale}) {
    TORCH_CHECK(t->is_cuda() && t->is_contiguous(), "all inputs must be cuda + contiguous");
    TORCH_CHECK(t->device() == x.device(), "all inputs must be on the same device");
  }
  TORCH_CHECK(x.dim() == 2 && x_scale.dim() == 2 && topk_ids.dim() == 2 && topk_scale.dim() == 2,
              "x / x_scale / topk_ids / topk_scale must be 2D");
  TORCH_CHECK(gate_up_weight.dim() == 3 && down_weight.dim() == 3, "weights must be 3D");

  int intermediate_size = static_cast<int>(gate_up_weight.size(1)) / 2;

  TORCH_CHECK(num_topk >= 1, "fuse_moe_mxfp8 needs num_topk >= 1, got ", num_topk);
  TORCH_CHECK(topk_ids.size(0) == num_tokens && topk_scale.size(0) == num_tokens &&
                  topk_scale.size(1) == num_topk,
              "topk_ids / topk_scale must be [num_seq, num_topk]");
  TORCH_CHECK(hidden_size % 128 == 0, "hidden must be a multiple of 128");
  TORCH_CHECK(intermediate_size % 128 == 0, "intermediate must be a multiple of 128");
  TORCH_CHECK(num_experts > 0 && num_experts <= 512, "num_expert_local must be in [1, 512]");
  TORCH_CHECK(rank_ep >= 0 && num_expert_total >= num_experts * (rank_ep + 1),
              "rank_ep / num_expert_total mismatch");
  TORCH_CHECK(x_scale.size(0) == num_tokens && x_scale.size(1) == hidden_size / 32,
              "x_scale must be [num_seq, hidden / 32]");
  // mxfp4 weights store K / 2 bytes per row.
  int w_pack = is_fp4 ? 2 : 1;
  TORCH_CHECK(gate_up_weight.size(1) == 2 * intermediate_size &&
                  gate_up_weight.size(2) == hidden_size / w_pack,
              "gate_up_weight must be [num_expert_local, 2 * intermediate, hidden (/ 2 for "
              "mxfp4)]");
  // The weight scales are flashinfer layout_128x4, laid out per expert; 2 * intermediate and
  // hidden are both multiples of 128, so nothing needs padding. gate_up_weight's rows must be
  // interleaved 16 at a time (gate16, up16, ...).
  TORCH_CHECK(gate_up_weight_scale.numel() ==
                  static_cast<int64_t>(num_experts) * 2 * intermediate_size * (hidden_size / 32),
              "gate_up_weight_scale must be layout_128x4 of [num_expert_local, 2 * "
              "intermediate, hidden / 32]");
  TORCH_CHECK(down_weight.size(0) == num_experts && down_weight.size(1) == hidden_size &&
                  down_weight.size(2) == intermediate_size / w_pack,
              "down_weight must be [num_expert_local, hidden, intermediate (/ 2 for mxfp4)]");
  TORCH_CHECK(down_weight_scale.numel() ==
                  static_cast<int64_t>(num_experts) * hidden_size * (intermediate_size / 32),
              "down_weight_scale must be layout_128x4 of [num_expert_local, hidden, "
              "intermediate / 32]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gate_up_weight_scale.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(down_weight_scale.const_data_ptr()) % 16 == 0,
              "weight scales must be 16B aligned (TMA)");
  // gate_up gathers x 16B and x_scale 4B at a time with cp.async.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(x_scale.const_data_ptr()) % 4 == 0,
              "x must be 16B and x_scale 4B aligned (cp.async)");
  // CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B needs a 32B-aligned globalAddress (cuda.h,
  // cuTensorMapEncodeTiled).
  TORCH_CHECK(!is_fp4 || (reinterpret_cast<uintptr_t>(gate_up_weight.const_data_ptr()) % 32 == 0 &&
                          reinterpret_cast<uintptr_t>(down_weight.const_data_ptr()) % 32 == 0),
              "mxfp4 weights must be 32B aligned (TMA 16U4_ALIGN16B)");
  TORCH_CHECK(is_fp4 || (reinterpret_cast<uintptr_t>(gate_up_weight.const_data_ptr()) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(down_weight.const_data_ptr()) % 16 == 0),
              "mxfp8 weights must be 16B aligned (TMA)");

  auto u8 = options.dtype(torch::kUInt8);
  auto i32 = options.dtype(torch::kInt32);
  auto bf16 = options.dtype(torch::kBFloat16);

  int total_num_seq = num_tokens * num_topk;
  int num_seq_per_group_avg = total_num_seq / static_cast<int>(num_expert_total);
  // 128-row tiles when an expert fits one, or for mxfp8 when they pad at most ~9% more rows.
  auto padded_rows = [&](int tm) { return (num_seq_per_group_avg + tm - 1) / tm * tm; };
  int tile_m = 64;
  if (num_seq_per_group_avg < 32) {
    tile_m = 32;
  } else if ((num_seq_per_group_avg * 5 > 64 * 4 && num_seq_per_group_avg * 5 <= 128 * 4) ||
             (!is_fp4 && num_seq_per_group_avg > 256 &&
              padded_rows(128) * 11 <= padded_rows(64) * 12)) {
    tile_m = 128;
  }
  // Evict-first weights only when an expert fits one M tile and the live weights overflow L2.
  double num_expert_live =
      num_experts * (1.0 - std::pow(1.0 - 1.0 / num_expert_total, total_num_seq));
  double live_weight_bytes = num_expert_live * 3.0 * intermediate_size * hidden_size / w_pack;
  bool stream_weights =
      num_seq_per_group_avg * 5 <= tile_m * 4 &&
      live_weight_bytes >= 1.25 * at::cuda::getCurrentDeviceProperties()->l2CacheSize;
  int max_tiles = (total_num_seq + tile_m - 1) / tile_m + num_experts;

  // The gate_up output doubles as the down input: rows are tile aligned and the scale is
  // layout_128x4 with the row count padded to a multiple of 128.
  torch::Tensor down_input = torch::empty({max_tiles * tile_m, intermediate_size}, u8);
  torch::Tensor down_input_scale =
      torch::empty({(max_tiles * tile_m + 127) / 128 * 128, intermediate_size / 32}, u8);
  torch::Tensor permuted_idx_to_raw_idx = torch::empty({total_num_seq}, i32);
  torch::Tensor permuted_topk_scale = torch::empty({total_num_seq}, options.dtype(torch::kFloat32));
  torch::Tensor seqlens = torch::zeros({num_experts}, i32);
  torch::Tensor cu_seqlens = torch::empty({num_experts + 1}, i32);
  torch::Tensor tiles = torch::empty({num_experts}, i32);

  // The down epilogue atomically adds 16B of bf16 per token into y: every top-k contribution is
  // rounded to bf16 once and the summation order is undefined, so the result is not
  // bit-reproducible. y therefore has to start at shared_output, or zeros without it.
  torch::Tensor y =
      output.has_value() ? output.value() : torch::empty({num_tokens, hidden_size}, bf16);
  TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.size(0) == num_tokens &&
                  y.size(1) == hidden_size && y.dtype() == torch::kBFloat16,
              "output must be cuda + contiguous bf16 [num_seq, hidden]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(y.const_data_ptr()) % 16 == 0,
              "output must be 16B aligned (red.global.add.v4.bf16x2)");
  const void *init_src_ptr = nullptr;
  void *init_dst_ptr = y.mutable_data_ptr();
  if (shared_output.has_value()) {
    const auto &so = shared_output.value();
    TORCH_CHECK(so.is_cuda() && so.size(0) == num_tokens && so.size(1) == hidden_size &&
                    so.dtype() == torch::kBFloat16,
                "shared_output must be cuda bf16 [num_seq, hidden]");
    bool contiguous = so.is_contiguous();
    if (contiguous && so.const_data_ptr() == y.const_data_ptr()) {
      init_dst_ptr = nullptr;
    } else if (contiguous && reinterpret_cast<uintptr_t>(so.const_data_ptr()) % 16 == 0) {
      init_src_ptr = so.const_data_ptr();
    } else {
      y.copy_(so);
      init_dst_ptr = nullptr;
    }
  }
  int64_t init_bytes = static_cast<int64_t>(num_tokens) * hidden_size * 2;

  bool launched = false;
  HPC_ARCH_DISPATCH("fuse_moe_mxfp8", 120,
                    launched = fuse_moe_mxfp8_async(
                        y.mutable_data_ptr(), x.const_data_ptr(), x_scale.const_data_ptr(),
                        gate_up_weight.const_data_ptr(), gate_up_weight_scale.const_data_ptr(),
                        down_input.mutable_data_ptr(), down_input_scale.mutable_data_ptr(),
                        down_weight.const_data_ptr(), down_weight_scale.const_data_ptr(),
                        topk_ids.const_data_ptr(), topk_scale.const_data_ptr(),
                        permuted_idx_to_raw_idx.mutable_data_ptr(), seqlens.mutable_data_ptr(),
                        cu_seqlens.mutable_data_ptr(), tiles.mutable_data_ptr(),
                        permuted_topk_scale.mutable_data_ptr(), init_src_ptr, init_dst_ptr,
                        init_bytes, num_tokens, hidden_size, intermediate_size, num_topk,
                        num_experts, static_cast<int>(rank_ep), max_tiles, tile_m, swiglu_limit,
                        is_fp4, stream_weights, stream));
  TORCH_CHECK(launched, "fuse_moe_mxfp8 launch failed!");
  return y;
}

}  // namespace fuse_moe
}  // namespace hpc

TORCH_LIBRARY_FRAGMENT(hpc, m) {
  m.def(
      "count_and_gather(Tensor x, Tensor topk_ids, int num_expert, int rank_ep, int "
      "intermediate_size, int num_seq_per_group_avg"
      ") -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.impl("count_and_gather", torch::kCUDA, &hpc::fuse_moe::count_and_gather_entry);

  m.def(
      "reduce(Tensor x, Tensor topk_pos, Tensor topk_scale, Tensor ? shared_output"
      ") -> (Tensor)");
  m.impl("reduce", torch::kCUDA, &hpc::fuse_moe::reduce_entry);

  m.def(
      "fuse_moe(Tensor x, Tensor gate_up_weight, Tensor down_weight, Tensor gate_up_scale, "
      "Tensor down_scale, Tensor act_and_mul_scale, Tensor topk_ids, Tensor topk_scale, Tensor ? "
      "shared_output, "
      "int rank_ep, int num_expert_total, bool use_bf16_mul, Tensor ? output) -> (Tensor)");
  m.impl("fuse_moe", torch::kCUDA, &hpc::fuse_moe::fuse_moe_entry);

  m.def(
      "fuse_moe_pertensor_fp8(Tensor x, Tensor gate_up_weight, Tensor down_weight, Tensor "
      "gate_up_scale, Tensor down_scale, Tensor act_and_mul_scale, Tensor topk_ids, Tensor "
      "topk_scale, Tensor ? shared_output, int rank_ep, int num_expert_total, bool use_bf16_mul, "
      "Tensor ? output) -> (Tensor)");
  m.impl("fuse_moe_pertensor_fp8", torch::kCUDA, &hpc::fuse_moe::fuse_moe_entry);

  m.def(
      "fuse_moe_blockwise(Tensor x, Tensor x_scale, Tensor gate_up_weight, Tensor "
      "gate_up_weight_scale, "
      "Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, Tensor topk_scale, Tensor ? "
      "shared_output, "
      "int rank_ep, int num_expert_total, Tensor ? output) -> (Tensor)");
  m.impl("fuse_moe_blockwise", torch::kCUDA, &hpc::fuse_moe::fuse_moe_blockwise_entry);

  m.def(
      "fuse_moe_blockwise_fp8(Tensor x, Tensor x_scale, Tensor gate_up_weight, Tensor "
      "gate_up_weight_scale, Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, "
      "Tensor topk_scale, Tensor ? shared_output, int rank_ep, int num_expert_total, Tensor ? "
      "output) -> (Tensor)");
  m.impl("fuse_moe_blockwise_fp8", torch::kCUDA, &hpc::fuse_moe::fuse_moe_blockwise_entry);

  m.def(
      "fuse_moe_mxfp8(Tensor x, Tensor x_scale, Tensor gate_up_weight, "
      "Tensor gate_up_weight_scale, Tensor down_weight, Tensor down_weight_scale, "
      "Tensor topk_ids, Tensor topk_scale, Tensor? shared_output, int rank_ep, "
      "int num_expert_total, float limit, Tensor? output) -> (Tensor)");
  m.impl("fuse_moe_mxfp8", torch::kCUDA, &hpc::fuse_moe::fuse_moe_mxfp8_entry);

  m.def(
      "fuse_moe_w4a8(Tensor x, Tensor w13, Tensor s13, Tensor ss13, Tensor w2, Tensor s2, "
      "Tensor ss2, Tensor topk_ids, Tensor topk_weights, float? swiglu_limit=None) -> Tensor");
  m.impl("fuse_moe_w4a8", torch::kCUDA, &hpc::fuse_moe::fuse_moe_w4a8_entry);

  m.def(
      "fuse_moe_w4a8.out(Tensor x, Tensor w13, Tensor s13, Tensor ss13, Tensor w2, Tensor s2, "
      "Tensor ss2, Tensor topk_ids, Tensor topk_weights, Tensor(a!) output, "
      "float? swiglu_limit=None) -> ()");
  m.impl("fuse_moe_w4a8.out", torch::kCUDA, &hpc::fuse_moe::fuse_moe_w4a8_out_entry);
}
