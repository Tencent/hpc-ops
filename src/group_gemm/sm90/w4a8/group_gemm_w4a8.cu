// Copyright (C) 2026 Tencent.

#include <type_traits>

#include "src/group_gemm/group_gemm_w4a8.h"
#include "src/group_gemm/sm90/w4a8/kernels.cuh"
#include "src/utils/utils.h"

namespace hpc {
namespace group_gemm_cp_async {

using kernels::KernelProfile;
using kernels::kShortHidden;
using kernels::kShortIntermediate;
using kernels::kThreeStageGateUp;
using kernels::kTwelveScaleWidth;

static constexpr KernelProfile projection_profile(bool gate_up, int n, int k) {
  if (gate_up ? (n == 2 * kShortIntermediate && k == kShortHidden)
              : (n == kShortHidden && k == kShortIntermediate))
    return KernelProfile::kShortIntermediate;
  if (n == (gate_up ? 2 * kTwelveScaleWidth : kTwelveScaleWidth) && k == kTwelveScaleWidth)
    return KernelProfile::kTwelveScales;
  return KernelProfile::kDefault;
}

static bool valid_gemm_shape(int expanded_rows, int n, int k, bool gate_up) {
  return expanded_rows >= 0 && n > 0 && k > 0 && n % (gate_up ? 512 : 256) == 0 && k % 256 == 0;
}

using Tile = W4A8GemmPlan::Tile;

static Tile select_tile(int rows, bool gate_up, int input_rows, KernelProfile profile) {
  if (!gate_up) {
    if (rows <= 512) return Tile::kDownM8;
    if (rows <= 4096) return Tile::kDownM16;
    return Tile::kDownM40;
  }
  if (rows > 4096) return Tile::kGateM40;
  if (rows > 512) return Tile::kGateM16;
  if (rows <= 8) return Tile::kGateM8N64;
  if (rows <= 88) return Tile::kGateM8N128;
  if (profile == KernelProfile::kTwelveScales) {
    if (rows > 112) return Tile::kGateM8N256ThreeStage;
    // The paired four-stage path keeps Top-4 concentrated routes fast.
    if (input_rows <= 0 || rows > static_cast<int64_t>(input_rows) * 4) return Tile::kGateM8N128;
  }
  return Tile::kGateM8N256;
}

template <class Result, class Select>
static Result visit_tile(Tile tile, const Select &select) {
  using cute::Int;
  using GateUp = std::true_type;
  using Down = std::false_type;
  switch (tile) {
    case Tile::kGateM8N64:
      return select(Int<8>{}, Int<64>{}, Int<4>{}, GateUp{});
    case Tile::kGateM8N128:
      return select(Int<8>{}, Int<128>{}, Int<4>{}, GateUp{});
    case Tile::kGateM8N256:
      return select(Int<8>{}, Int<256>{}, Int<4>{}, GateUp{});
    case Tile::kGateM8N256ThreeStage:
      return select(Int<8>{}, Int<256>{}, Int<kThreeStageGateUp>{}, GateUp{});
    case Tile::kGateM16:
      return select(Int<16>{}, Int<512>{}, Int<3>{}, GateUp{});
    case Tile::kGateM40:
      return select(Int<40>{}, Int<256>{}, Int<5>{}, GateUp{});
    case Tile::kDownM8:
      return select(Int<8>{}, Int<128>{}, Int<4>{}, Down{});
    case Tile::kDownM16:
      return select(Int<16>{}, Int<128>{}, Int<4>{}, Down{});
    case Tile::kDownM40:
      return select(Int<40>{}, Int<256>{}, Int<4>{}, Down{});
    case Tile::kInvalid:
      return {};
  }
  return {};
}

W4A8GemmPlan group_gemm_w4a8_plan(int expanded_rows, int n, int k, bool gate_up, int input_rows) {
  if (!valid_gemm_shape(expanded_rows, n, k, gate_up)) return {};
  const auto tile =
      select_tile(expanded_rows, gate_up, input_rows, projection_profile(gate_up, n, k));
  return visit_tile<W4A8GemmPlan>(tile, [tile](auto m, auto n, auto, auto gather) {
    return W4A8GemmPlan{tile, decltype(m)::value, decltype(n)::value,
                        decltype(gather)::value && decltype(n)::value >= 256};
  });
}

// H20 grid caps for the twelve-scale profile.
static constexpr int w4a8_grid_multiplier(int tile_m, bool gate_up, bool tune_12_scales, int rows) {
  if (tune_12_scales && tile_m == 8)
    return (gate_up ? rows >= 256 : rows > 256) ? (gate_up ? 20 : 24) : 12;
  if (tune_12_scales && tile_m == 16) {
    if (!gate_up) return rows <= 768 ? 20 : rows <= 1024 ? 10 : 14;
    if (rows <= 2048) return rows <= 768 ? 9 : 10;
  }
  return tile_m == 40 ? 6 : (gate_up && tile_m == 16 ? 4 : grid_multiplier(tile_m));
}

static bool launch_group_gemm_w4a8(void *output, const void *x, const float *x_scale,
                                   const void *w4, const uint8_t *relative,
                                   const float *common_scale, const int *row_indices,
                                   const int *seqlens, const int *cu_seqlens, const void *task_map,
                                   int task_map_len, int source_rows, int output_rows, int n, int k,
                                   cudaStream_t stream, float *output_scale, float swiglu_limit,
                                   bool gate_up, const W4A8GemmPlan &plan) {
  using namespace cute;  // NOLINT
  if (output_rows == 0) return true;
  if (!valid_gemm_shape(output_rows, n, k, gate_up) || source_rows <= 0 || task_map == nullptr ||
      task_map_len <= 0 || common_scale == nullptr || (gate_up && row_indices == nullptr) ||
      (output_scale != nullptr) != plan.fuse_gate_up_quant)
    return false;
  const auto profile = projection_profile(gate_up, n, k);
  const bool tune_short_intermediate = profile == KernelProfile::kShortIntermediate;
  const bool tune_12_scales = profile == KernelProfile::kTwelveScales;
  cudaLaunchAttribute pdl{};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  auto make_launch_config = [&](int blocks, int threads, size_t shared_bytes) {
    return cudaLaunchConfig_t{dim3(blocks), dim3(threads), shared_bytes, stream, &pdl, 1};
  };

  auto launch = [&](auto m_tag, auto n_tag, auto stages_tag, auto gather_tag) -> bool {
    constexpr int kM = decltype(m_tag)::value;
    constexpr int kN = decltype(n_tag)::value;
    constexpr int kStages = decltype(stages_tag)::value;
    constexpr bool kGather = decltype(gather_tag)::value;
    using Config = w4a8_detail::W4A8GemmConfig<bfloat16_t, kM, kN, 128, kStages>;
    if (gate_up != kGather) return false;
    if constexpr (kGather && kM == 8 && kN == 128) {
      if (tune_short_intermediate && task_map_len > get_sm_count() * 2) {
        auto kernel = kernels::group_gemm_w4a8_w13_tail_n64_kernel;
        int resident_ctas = 0;
        constexpr int kShared = kernels::kAdaptiveSharedBytes;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared) ==
                cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident_ctas, kernel, 128, kShared) ==
                cudaSuccess &&
            resident_ctas > 0) {
          const int wave = resident_ctas * get_sm_count();
          // One work item per adaptive CTA. Larger capacities keep the grid-stride path.
          if (task_map_len > wave && task_map_len <= 2 * wave) {
            const int probe = wave + wave / 2;
            const int split_bound = task_map_len < probe ? task_map_len : probe;
            const int split_blocks = wave + 2 * (split_bound - wave);
            const int blocks = task_map_len > split_blocks ? task_map_len : split_blocks;
            const auto config = make_launch_config(blocks, 128, kShared);
            return cudaLaunchKernelEx(&config, kernel, output, x, x_scale,
                                      static_cast<const int32_t *>(w4), relative, common_scale,
                                      row_indices, seqlens, cu_seqlens,
                                      static_cast<const int4 *>(task_map), task_map_len,
                                      source_rows, wave) == cudaSuccess;
          }
        }
      }
    }

    auto enqueue = [&]<KernelProfile Profile>(auto tma_a, auto tma_as) {
      auto kernel = kernels::group_gemm_w4a8_kernel<Config, kGather, Profile, decltype(tma_a),
                                                    decltype(tma_as)>;
      constexpr auto schedule =
          kernels::kernel_schedule<Config, kGather, Profile,
                                   !std::is_same_v<decltype(tma_a), decltype(nullptr)>>();
      constexpr int shared_bytes = kernels::shared_memory_bytes<Config>(schedule);
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes) !=
          cudaSuccess)
        return false;
      const int multiplier = w4a8_grid_multiplier(kM, kGather, tune_12_scales, output_rows);
      const int full_grid = get_sm_count() * multiplier;
      constexpr int kIndependentDownMinRows = 65536;
      const bool independent_tiles = tune_short_intermediate && kM == 40 &&
                                     (kGather || output_rows >= kIndependentDownMinRows);
      const int blocks = independent_tiles || task_map_len < full_grid ? task_map_len : full_grid;
      const auto config = make_launch_config(blocks, Config::kThreads, shared_bytes);
      return cudaLaunchKernelEx(&config, kernel, output, x, x_scale,
                                static_cast<const int32_t *>(w4), relative, common_scale,
                                row_indices, seqlens, cu_seqlens,
                                static_cast<const int4 *>(task_map), task_map_len, source_rows, n,
                                k, output_scale, swiglu_limit, tma_a, tma_as) == cudaSuccess;
    };  // NOLINT(readability/braces)
    if constexpr (!kGather && kM == 40 && kN == 256 && kStages == 4) {
      auto make_activation_tma = [&](auto width) {
        auto a = make_tensor(make_gmem_ptr(static_cast<const typename Config::Tin *>(x)),
                             make_shape(source_rows, width), make_stride(width, Int<1>{}));
        return make_tma_copy(SM90_TMA_LOAD{}, a, take<0, 2>(typename Config::SmemLayoutA{}));
      };
      if (k == kShortIntermediate) {
        using Width = Int<kShortIntermediate>;
        constexpr int kScaleGroups = kShortIntermediate / 128;
        auto scales = make_tensor(make_gmem_ptr(x_scale), make_shape(source_rows * kScaleGroups));
        auto tma_a = make_activation_tma(Width{});
        auto tma_as = make_tma_copy(SM90_TMA_LOAD{}, scales,
                                    make_layout(make_shape(Int<kScaleGroups * kM>{})));
        static_assert(decltype(tma_a)::NumValSrc == kM * 128);
        static_assert(decltype(tma_as)::NumValSrc == kM * kScaleGroups);
        return tune_short_intermediate
                   ? enqueue.template operator()<KernelProfile::kShortIntermediate>(tma_a, tma_as)
                   : enqueue.template operator()<KernelProfile::kShortDownDynamicN>(tma_a, tma_as);
      }
      if (k == kTwelveScaleWidth) {
        using Width = Int<kTwelveScaleWidth>;
        using ScaleGroups = Int<kTwelveScaleWidth / 128>;
        auto scales = make_tensor(make_gmem_ptr(x_scale), make_shape(ScaleGroups{}, source_rows),
                                  make_stride(Int<1>{}, ScaleGroups{}));
        auto tma_a = make_activation_tma(Width{});
        // A 12x40 tensor map preserves [row, group] and zero-fills physical row tails.
        auto tma_as = make_tma_copy(SM90_TMA_LOAD{}, scales,
                                    make_layout(make_shape(ScaleGroups{}, Int<kM>{})));
        static_assert(decltype(tma_a)::NumValSrc == kM * 128);
        static_assert(decltype(tma_as)::NumValSrc == kM * ScaleGroups::value);
        return tune_12_scales
                   ? enqueue.template operator()<KernelProfile::kTwelveScales>(tma_a, tma_as)
                   : enqueue.template operator()<KernelProfile::kTwelveScaleDownDynamicN>(tma_a,
                                                                                          tma_as);
      }
    }
    constexpr bool kWarpGather = kGather && kM == 8 && kN == 256 && kStages == kThreeStageGateUp;
    constexpr bool kIndexedScales = kGather && ((kM == 8 && kN == 128 && kStages == 4) ||
                                                (kM == 16 && kN == 512 && kStages == 3));
    constexpr bool kGroupedMathRows =
        !kGather && (kM == 8 || kM == 16) && kN == 128 && kStages == 4;
    if constexpr (kWarpGather || kIndexedScales || kGroupedMathRows || (kGather && kM == 40)) {
      if (tune_12_scales && (!(kGather && kM == 16) || output_rows <= 1536)) {
        if constexpr (kGroupedMathRows && kM == 8) {
          if (output_rows >= 128 && output_rows <= 256)
            return enqueue.template operator()<KernelProfile::kTwelveScalesPaired>(nullptr,
                                                                                   nullptr);
        }
        return enqueue.template operator()<KernelProfile::kTwelveScales>(nullptr, nullptr);
      }
    }
    // Only the twelve-scale profile uses the three-stage M8/N256 tile.
    if constexpr (kWarpGather) {
      return false;
    } else {
      // The M40 down path with short K already returned through TMA.
      if constexpr (kGather || kM != 40) {
        if (tune_short_intermediate)
          return enqueue.template operator()<KernelProfile::kShortIntermediate>(nullptr, nullptr);
      }
      return enqueue.template operator()<KernelProfile::kDefault>(nullptr, nullptr);
    }
  };
  return visit_tile<bool>(plan.tile, launch);
}

bool group_gemm_w4a8_scatter_async(void *output, const void *x, const float *x_scale,
                                   const void *w4, const uint8_t *relative,
                                   const float *common_scale, const int *row_indices,
                                   const int *seqlens, const int *cu_seqlens, const void *task_map,
                                   int task_map_len, int source_rows, int output_rows, int n, int k,
                                   cudaStream_t stream, float *output_scale, float swiglu_limit,
                                   const W4A8GemmPlan &plan) {
  return launch_group_gemm_w4a8(output, x, x_scale, w4, relative, common_scale, row_indices,
                                seqlens, cu_seqlens, task_map, task_map_len, source_rows,
                                output_rows, n, k, stream, output_scale, swiglu_limit, true, plan);
}

bool group_gemm_w4a8_multistage_async(void *output, const void *x, const float *x_scale,
                                      const void *w4, const uint8_t *relative,
                                      const float *common_scale, const int *seqlens,
                                      const int *cu_seqlens, const void *task_map, int task_map_len,
                                      int source_rows, int output_rows, int n, int k,
                                      cudaStream_t stream, const W4A8GemmPlan &plan) {
  return launch_group_gemm_w4a8(output, x, x_scale, w4, relative, common_scale, nullptr, seqlens,
                                cu_seqlens, task_map, task_map_len, source_rows, output_rows, n, k,
                                stream, nullptr, 0.0f, false, plan);
}

}  // namespace group_gemm_cp_async
}  // namespace hpc
