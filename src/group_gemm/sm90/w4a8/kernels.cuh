// Copyright (C) 2026 Tencent.

#ifndef SRC_GROUP_GEMM_SM90_W4A8_KERNELS_CUH_
#define SRC_GROUP_GEMM_SM90_W4A8_KERNELS_CUH_

#include <type_traits>

#include "src/fuse_moe/sm90/w4a8_quant.cuh"
#include "src/group_gemm/group_gemm_w4a8.h"
#include "src/group_gemm/sm90/w4a8/operand.cuh"

namespace hpc {
namespace group_gemm_cp_async {
namespace kernels {

template <class Config, bool kGather, KernelSchedule Schedule, class TmaA, class TmaAS,
          bool kSingleTask = false, bool kWaitRouting = true, bool kSingleTile = false>
__device__ __forceinline__ void group_gemm_w4a8_work(
    void *__restrict__ output, const void *__restrict__ input,
    const float *__restrict__ input_scale, const int32_t *__restrict__ weight,
    const uint8_t *__restrict__ relative, const float *__restrict__ common_scale,
    const int *__restrict__ row_indices, const int *__restrict__ seqlens,
    const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map, int task_map_len,
    int source_rows, int problem_n, int problem_k, float *__restrict__ output_scale,
    float swiglu_limit, const TmaA &tma_a, const TmaAS &tma_as, int initial_task, int column_half) {
  using namespace cute;  // NOLINT
  using Tin = typename Config::Tin;
  using Tout = typename Config::Tout;
  using SmemA = typename Config::SmemLayoutA;
  using SmemC = typename Config::SmemLayoutCT;
  constexpr int kM = Config::kTileM;
  constexpr int kN = Config::kTileN;
  constexpr int kK = Config::kTileK;
  constexpr int kStages = Config::kStage;
  constexpr bool kPrefetchWeight =
      (!kGather && kM == 8) ||
      (kGather && kM == 16 && kN == 512 && Schedule.fixed_k >= 16 * kK &&
       Schedule.activation != ActivationLoad::kWarpGatherRowScales);
  constexpr bool kTmaInput = !std::is_same_v<TmaA, decltype(nullptr)>;
  constexpr bool kIssueK32Early =
      !Schedule.overlap_panels &&
      (kM >= 40 || (kTmaInput && kM == 32) || (kGather && kM == 16 && kN >= 256));
  constexpr bool kPairedGateUp = kGather && kN >= 256;
  static_assert(!kPairedGateUp || ((kN == 256 || kN == 512) && Config::kThreads == 256));
  constexpr bool kTmaRingChunk4 = Schedule.activation == ActivationLoad::kTmaRingChunk4;
  constexpr bool kTmaRing = Schedule.activation == ActivationLoad::kTmaRing || kTmaRingChunk4;
  constexpr bool kPipelinePanels = Schedule.overlap_panels;
  static_assert(!kPipelinePanels || Config::kPanelsPerWarpGroup == 2);
  using CpAsync = W4A8CpAsyncPipeline<Config, kGather, Schedule>;
  constexpr bool kPrefetchCommon = CpAsync::kPrefetchCommon;
  constexpr bool kVectorAS = CpAsync::kVectorAS;
  constexpr bool kGroupedMathRows = CpAsync::kGroupedMathRows;
  constexpr bool kIndexedRowScales = CpAsync::kIndexedRowScales;
  constexpr bool kWarpGather = CpAsync::kWarpGather;
  constexpr bool kKeepActivationScales =
      kTmaRing || kGroupedMathRows || kIndexedRowScales || kWarpGather;
  constexpr bool kRowMajorAS = Schedule.activation != ActivationLoad::kPerStage;
  constexpr int kScaleGroups = Schedule.fixed_k / 128;
  static_assert(Schedule.activation == ActivationLoad::kPerStage || kTmaRingChunk4 ||
                kScaleGroups >= kStages);
  static_assert(!kVectorAS || kScaleGroups == 4);
  static_assert(kTmaInput == (kTmaRing || Schedule.activation == ActivationLoad::kTmaSingleTile));
  const int n = Schedule.fixed_n != 0 ? Schedule.fixed_n : problem_n;
  const int k = Schedule.fixed_k != 0 ? Schedule.fixed_k : problem_k;
  static_assert(kStages >= 2);
  static_assert(!kTmaInput ||
                (kM >= 32 && (kN == 128 || kN == 256) && kStages == 512 / kK));
  static_assert(!kTmaInput || Config::shm_y <= 2 * Config::kPackedStageBytes);
  static_assert(!kTmaRing || kTmaRingChunk4 ||
                (kScaleGroups > kStages && kScaleGroups % kStages == 0));
  static_assert(!kTmaInput || kTmaRing || kScaleGroups == kStages);

  extern __shared__ __align__(128) uint8_t memory[];
  auto *shared_a = reinterpret_cast<Tin *>(memory);
  auto *shared_w = memory + cosize(SmemA{});
  auto *shared_relative = shared_w + kStages * Config::kPackedStageBytes;
  auto *shared_scales =
      reinterpret_cast<float *>(shared_relative + kStages * Config::kRelativeStageBytes);
  // Whole-row scale layouts keep their g128 scales resident while A and W rotate.
  constexpr int kExtraScaleBytes = extra_activation_scale_bytes<Config>(Schedule);
  auto *shared_sources = reinterpret_cast<int *>(memory + Config::kShmSize + kExtraScaleBytes);
  auto a = make_tensor(make_smem_ptr(shared_a), SmemA{});
  // Keep the first two stages free to receive the next task while C is written.
  auto *c_storage = (kTmaInput && !kSingleTile) ? shared_w + 2 * Config::kPackedStageBytes : memory;
  auto c = make_tensor(make_smem_ptr(reinterpret_cast<Tout *>(c_storage)), SmemC{});
  typename Config::G2SCopyA copy_a;
  auto a_destination = copy_a.get_slice(threadIdx.x % 128).partition_D(a);

  int block = kSingleTask ? initial_task : blockIdx.x;
  const int num_k = k / kK;
  [[maybe_unused]] W4A8TmaPipeline<Config, Schedule, TmaA, TmaAS, kPairedGateUp> tma{
      tma_a,
      tma_as,
      shared_a,
      shared_w,
      shared_relative,
      shared_scales,
      reinterpret_cast<uint64_t *>(shared_sources),
      weight,
      relative,
      source_rows,
      n,
      k,
      num_k};
  if constexpr (kTmaInput) tma.initialize();

  // Routing metadata and grouped input must be visible before the first task or TMA read.
  if constexpr (!kSingleTask && kWaitRouting) cudaGridDependencySynchronize();
  if constexpr (kTmaInput) tma.prefetch_task(task_map, cu_seqlens, task_map_len, block, 0, kStages);

  while (true) {
    if (block >= task_map_len) break;
    const int4 task = task_map[block];
    const int expert = task.x;
    if (expert < 0) break;
    const int tile_m = task.y;
    const int tile_n = kSingleTask && kN == 64 ? task.z * 2 + column_half : task.z;
    if constexpr (!kSingleTask && !kSingleTile) block += gridDim.x;
    const bool has_row_bounds = !kGather && kM == 8 && task.w != w4a8_detail::kNoRowBounds;
    const int first =
        has_row_bounds ? w4a8_detail::down_task_first_row(task.w) : cu_seqlens[expert];
    const int valid_rows =
        has_row_bounds ? w4a8_detail::down_task_row_count(task.w) : seqlens[expert];
    const int row_base = first + tile_m * kM;
    const int n_base = tile_n * (kPairedGateUp ? kN / 2 : kN);
    // Hoist per-task weight pointers out of the K-loop where register headroom allows:
    // M<64 TMA kernels and M=8 W13 cp.async kernels (saves 2-3.4% on small/mid M).
    constexpr bool kStreamTmaWeights = kTmaInput && kTmaRing && kM < 64;
    constexpr bool kHoistCpAsyncWeights =
        !kTmaInput && kGather &&
        ((kM == 8 && ((kN == 128 && (Schedule.fixed_n == 0 || Schedule.fixed_k == kTwelveScaleWidth)) ||
                      (kN == 256 && kStages == 3 && Schedule.fixed_n != 0))) ||
         (kM == 16 && kN == 256 && kStages == 3 && Schedule.fixed_n != 0));
    constexpr bool kHoistWeightBase = kStreamTmaWeights || kHoistCpAsyncWeights;
    const int32_t *weight_task_base =
        kHoistWeightBase ? (weight + static_cast<int64_t>(expert) * (k / 64) * n * 8 +
                            static_cast<int64_t>(n_base) * 8)
                         : weight;
    const uint8_t *rel_task_base =
        kHoistWeightBase ? (relative + static_cast<int64_t>(expert) * num_k * n * 4 +
                            static_cast<int64_t>(n_base) * 4)
                         : relative;
    constexpr int kRowsPerCopy = 128 / (kK / 16);
    constexpr int kSourceIterations = (kM + kRowsPerCopy - 1) / kRowsPerCopy;
    auto activation_sources = make_tensor<int>(Int<kSourceIterations>{});
    int scale_source = -1;
    if constexpr (!kTmaInput)
      CpAsync::map_rows(activation_sources, scale_source, shared_sources, row_indices, source_rows,
                        row_base, tile_m, valid_rows);

    auto run_math = [&](auto math_tag) {
      constexpr int kMathM = decltype(math_tag)::value;
      using Mma = decltype(make_tiled_mma(w4a8_detail::select_rs_mma<kMathM>(),
                                          typename Config::WarpGroupLayout{}));
      auto math_c =
          local_tile(c, make_tile(Int<kN>{}, Int<kMathM>{}), make_coord(Int<0>{}, Int<0>{}));
      Mma mma;
      auto thread_mma = mma.get_slice(threadIdx.x);
      auto coordinates =
          thread_mma.partition_C(make_identity_tensor(make_shape(Int<kN>{}, Int<kMathM>{})));
      // CUTE's partition_fragment_C allocates this same compact shape; no global
      // BF16 view is formed for the paired path's FP8 output buffer.
      auto total = make_tensor<float>(shape(coordinates));
      auto partial = make_tensor<float>(make_shape(shape<0>(total), Int<1>{}, Int<1>{}));
      auto decoded_weight = make_tensor<Tin>(make_shape(Int<16>{}, Int<1>{}, Int<4>{}));
      auto raw_weight = make_tensor<uint32_t>(Int<8>{});
      [[maybe_unused]] auto load_raw = [&](const uint8_t *packed, auto panel) {
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
          const int tile = threadIdx.x / 128 + decltype(panel)::value * Config::kWarpGroups;
          const auto quad = reinterpret_cast<const uint4 *>(
              packed)[(plane * (kN / 64) + tile) * 128 + threadIdx.x % 128];
          const uint32_t words[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
          for (int word = 0; word < 4; ++word) raw_weight(plane * 4 + word) = words[word];
        }
      };
      clear(total);

      // This scratch follows the source-row array and is used only by cp.async tiles.
      [[maybe_unused]] auto *tile_common = reinterpret_cast<float *>(shared_sources + kM);
      [[maybe_unused]] auto prefetch = [&](int tile, int stage) {
        if constexpr (!kTmaInput) {
          CpAsync::template prefetch<kMathM, kHoistCpAsyncWeights>(
              a_destination, activation_sources, scale_source, static_cast<const uint8_t *>(input),
              input_scale, weight_task_base, rel_task_base, common_scale, shared_w, shared_relative,
              shared_scales, shared_sources, expert, row_base, valid_rows - tile_m * kM, n_base, n,
              k, num_k, tile, stage);
        }
      };
      if constexpr (!kTmaInput) {
        constexpr int kPrefillStages = kStages - (kM >= 40 ? 1 : 0);
#pragma unroll
        for (int stage = 0; stage < kPrefillStages; ++stage) prefetch(stage, stage);
      }

      auto promote = [&](auto panel, int scale_tile, const auto &accumulator) {
        if constexpr (kTmaRingChunk4) {
          const int buf = (scale_tile / kStages) & 1;
          const int s = scale_tile % kStages;
          const float *scale = shared_scales + buf * (kStages * kM) + s;
#pragma unroll
          for (int value = 0; value < size<0>(total); ++value) {
            const int row = get<1>(coordinates(value, panel, Int<0>{}));
            total(value, panel, Int<0>{}) += accumulator(value, Int<0>{}, Int<0>{}) * scale[row * kStages];
          }
        } else {
          const float *scale = shared_scales + (kRowMajorAS ? scale_tile : scale_tile * kM);
          const int row_stride = kRowMajorAS ? num_k : 1;
#pragma unroll
          for (int value = 0; value < size<0>(total); ++value) {
            const int row = get<1>(coordinates(value, panel, Int<0>{}));
            total(value, panel, Int<0>{}) +=
                accumulator(value, Int<0>{}, Int<0>{}) * scale[row * row_stride];
          }
        }
      };

      if constexpr (!kTmaInput && kM < 40) {
        cp_async_wait<kStages - 1>();
        __syncthreads();
      }

      int stage = 0;
      constexpr int kUnroll = kM == 8 && !kGather ? 4 : Schedule.k_unroll;
#pragma unroll kUnroll
      for (int tile = 0; tile < num_k; ++tile) {
        if constexpr (kTmaInput) {
          tma.wait(stage);
        } else if constexpr (kM >= 40) {
          cp_async_wait<kStages - 2>();
          __syncthreads();
        }
        const uint8_t *packed = shared_w + stage * Config::kPackedStageBytes;
        const uint8_t *scales = shared_relative + stage * Config::kRelativeStageBytes;
        auto a_stage = local_tile(a(_, _, stage), make_tile(Int<kMathM>{}, Int<kK>{}),
                                  make_coord(Int<0>{}, Int<0>{}));
        auto a_fragment = thread_mma.make_fragment_B(thread_mma.partition_B(a_stage));
        auto issue = [&](auto &weight_fragment, auto &accumulator) {
          warpgroup_fence_operand(weight_fragment);
          warpgroup_fence_operand(accumulator);
          mma.accumulate_ = GMMA::ScaleOut::Zero;
          warpgroup_arrive();
          gemm(mma, weight_fragment(_, _, Int<0>{}), a_fragment(_, _, Int<0>{}), accumulator);
          mma.accumulate_ = GMMA::ScaleOut::One;
          gemm(mma, weight_fragment(_, _, Int<1>{}), a_fragment(_, _, Int<1>{}), accumulator);
          gemm(mma, weight_fragment(_, _, Int<2>{}), a_fragment(_, _, Int<2>{}), accumulator);
          gemm(mma, weight_fragment(_, _, Int<3>{}), a_fragment(_, _, Int<3>{}), accumulator);
          warpgroup_commit_batch();
        };
        if constexpr (kPrefetchWeight && !kPipelinePanels) load_raw(packed, Int<0>{});
        if constexpr (kPipelinePanels) {
          // Distinct RS weights and accumulators keep both N64 panels in flight.
          const int scale_tile = kRowMajorAS ? tile : stage;
          auto next_weight = make_tensor<Tin>(shape(decoded_weight));
          auto next_partial = make_tensor<float>(shape(partial));
          w4a8_detail::decode_weight_panel<Config, 0, false>(packed, scales, decoded_weight,
                                                             threadIdx.x, raw_weight.data());
          issue(decoded_weight, partial);
          w4a8_detail::decode_weight_panel<Config, 1, false>(packed, scales, next_weight,
                                                             threadIdx.x, raw_weight.data());
          issue(next_weight, next_partial);
          if constexpr (!kTmaInput) {
            if constexpr (kM >= 40) {
              prefetch(tile + kStages - 1, stage == 0 ? kStages - 1 : stage - 1);
            } else if (tile + 1 < num_k) {
              cp_async_wait<kStages - 2>();
            }
          }
          warpgroup_wait<1>();
          warpgroup_fence_operand(decoded_weight);
          warpgroup_fence_operand(partial);
          promote(Int<0>{}, scale_tile, partial);
          warpgroup_wait<0>();
          if constexpr (kStreamTmaWeights) {
            tma.finish_stage(expert, row_base, n_base, weight_task_base, rel_task_base, tile,
                             stage);
          }
          warpgroup_fence_operand(next_weight);
          warpgroup_fence_operand(next_partial);
          promote(Int<1>{}, scale_tile, next_partial);
        } else {
          cute::for_each(make_seq<Config::kPanelsPerWarpGroup>{}, [&](auto panel) {
            if constexpr (kIssueK32Early) {
              auto issue_slice = [&](auto slice) {
                auto fragment = decoded_weight(_, _, slice);
                warpgroup_fence_operand(fragment);
                warpgroup_fence_operand(partial);
                warpgroup_arrive();
                mma.accumulate_ =
                    decltype(slice)::value == 0 ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
                gemm(mma, fragment, a_fragment(_, _, slice), partial);
              };
              w4a8_detail::decode_weight_panel<Config, decltype(panel)::value, false>(
                  packed, scales, decoded_weight, threadIdx.x, nullptr, issue_slice);
              warpgroup_commit_batch();
            } else {
              w4a8_detail::decode_weight_panel<Config, decltype(panel)::value, kPrefetchWeight>(
                  packed, scales, decoded_weight, threadIdx.x, raw_weight.data());
              if constexpr (kPrefetchWeight &&
                            decltype(panel)::value + 1 < Config::kPanelsPerWarpGroup) {
                load_raw(packed, Int<decltype(panel)::value + 1>{});
                warpgroup_fence_operand(raw_weight);
              }
              issue(decoded_weight, partial);
            }
            if constexpr (!kTmaInput && decltype(panel)::value + 1 == Config::kPanelsPerWarpGroup) {
              if constexpr (kM >= 40) {
                prefetch(tile + kStages - 1, stage == 0 ? kStages - 1 : stage - 1);
              } else if (tile + 1 < num_k) {
                cp_async_wait<kStages - 2>();
              }
            }
            warpgroup_wait<0>();
            if constexpr (kStreamTmaWeights &&
                          decltype(panel)::value + 1 == Config::kPanelsPerWarpGroup) {
              tma.finish_stage(expert, row_base, n_base, weight_task_base, rel_task_base, tile,
                               stage);
            }
            warpgroup_fence_operand(decoded_weight);
            warpgroup_fence_operand(partial);
            promote(panel, kKeepActivationScales ? tile : stage, partial);
          });
        }
        if constexpr (kTmaInput && !kStreamTmaWeights) {
          tma.finish_stage(expert, row_base, n_base, nullptr, nullptr, tile, stage);
        }
        if constexpr (!kTmaInput && kM < 40) {
          if (tile + 1 < num_k) {
            __syncthreads();
            prefetch(tile + kStages, stage);
          }
        }
        stage = stage + 1 == kStages ? 0 : stage + 1;
      }
      if constexpr (kTmaInput) {
        cutlass::arch::fence_view_async_shared();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      // Preserve the BF16 gate/up boundary in the existing shared epilogue layout.
      auto narrowed = make_tensor_like<Tout>(total);
      if constexpr (kPrefetchCommon) {
#pragma unroll
        for (int value = 0; value < size(total); ++value) {
          const int column = get<0>(coordinates(value));
          narrowed(value) = Tout(total(value) * tile_common[column]);
        }
      } else {
        const float *expert_scale = common_scale + static_cast<int64_t>(expert) * n;
#pragma unroll
        for (int value = 0; value < size(total); ++value) {
          int column = get<0>(coordinates(value));
          if constexpr (kPairedGateUp) {
            // Undo the local [gate half, up half] staging of the N tile.
            constexpr int kHalfN = kN / 2;
            column = column % kHalfN + (column / kHalfN) * (n / 2);
          }
          narrowed(value) = Tout(total(value) * expert_scale[n_base + column]);
        }
      }
      using MathR2SCopyAtomC =
          std::conditional_t<kMathM % 16 != 0, Copy_Atom<SM90_U16x4_STSM_T, Tout>,
                             typename Config::R2SCopyAtomC>;
      auto copy_c = make_tiled_copy_C(MathR2SCopyAtomC{}, mma);
      auto thread_copy_c = copy_c.get_slice(threadIdx.x);
      auto register_c = thread_copy_c.retile_S(narrowed);
      auto shared_c = thread_copy_c.partition_D(math_c);
      cute::copy(copy_c, register_c, shared_c);
      __syncthreads();
      if constexpr (kTmaInput && !kSingleTile)
        tma.prefetch_task(task_map, cu_seqlens, task_map_len, block, 0, 2);
      if constexpr (kPairedGateUp) {
        fuse_moe::w4a8_kernels::quantize_paired_gateup<kMathM, kN,
                                                       (kIssueK32Early || kM >= 32) ? 8 : 4,
                                                       Config::kThreads>(
            math_c, static_cast<__nv_fp8_e4m3 *>(output), output_scale, row_base,
            valid_rows - tile_m * kM, tile_n, n / 2, swiglu_limit);
      } else if constexpr ((kN == 256 && Config::kThreads == 256) ||
                           (kN == 128 && Config::kThreads == 128 && kMathM >= 16)) {
        constexpr int kValues = sizeof(uint4) / sizeof(Tout);
        constexpr int kLanesPerRow = kN / kValues;
        constexpr int kRowsPerIter = Config::kThreads / kLanesPerRow;
        static_assert(kMathM % kRowsPerIter == 0);
        const int col = (threadIdx.x % kLanesPerRow) * kValues;
        const int start_row = threadIdx.x / kLanesPerRow;
        const int max_row = valid_rows - tile_m * kM;
        if constexpr (Schedule.fixed_n == 0 && kMathM >= 48) {
          auto *dst_row = static_cast<Tout *>(output) +
                          static_cast<int64_t>(row_base + start_row) * n + n_base + col;
          const int64_t row_step = static_cast<int64_t>(kRowsPerIter) * n;
#pragma unroll 1
          for (int row = start_row; row < kMathM; row += kRowsPerIter) {
            if (row < max_row) {
              const auto *src = reinterpret_cast<const uint4 *>(&math_c(col, row));
              *reinterpret_cast<uint4 *>(dst_row) = *src;
            }
            dst_row += row_step;
          }
        } else {
#pragma unroll
          for (int row = start_row; row < kMathM; row += kRowsPerIter) {
            if (row < max_row) {
              const auto *src = reinterpret_cast<const uint4 *>(&math_c(col, row));
              auto *dst = reinterpret_cast<uint4 *>(static_cast<Tout *>(output) +
                                                    static_cast<int64_t>(row_base + row) * n +
                                                    n_base + col);
              *dst = *src;
            }
          }
        }
      } else if constexpr (kMathM == 8 && kN == 128 && Config::kThreads == 128) {
        // Assign each output lane one aligned 16-byte segment of one row.
        constexpr int kValues = sizeof(uint4) / sizeof(Tout);
        constexpr int kLanesPerRow = kN / kValues;
        static_assert(kMathM * kLanesPerRow == Config::kThreads);
        const int row = threadIdx.x / kLanesPerRow;
        const int col = (threadIdx.x % kLanesPerRow) * kValues;
        if (row < valid_rows - tile_m * kM) {
          const auto *src = reinterpret_cast<const uint4 *>(&math_c(col, row));
          auto *dst =
              reinterpret_cast<uint4 *>(static_cast<Tout *>(output) +
                                        static_cast<int64_t>(row_base + row) * n + n_base + col);
          *dst = *src;
        }
      } else if (threadIdx.x < 128) {
        auto global_c = make_tensor(
            make_gmem_ptr(static_cast<Tout *>(output) + static_cast<int64_t>(first) * n),
            make_shape(n, valid_rows), make_stride(Int<1>{}, n));
        auto tile_c =
            local_tile(global_c, make_tile(Int<kN>{}, Int<kM>{}), make_coord(tile_n, tile_m));
        auto math_tile_c =
            local_tile(tile_c, make_tile(Int<kN>{}, Int<kMathM>{}), make_coord(Int<0>{}, Int<0>{}));
        typename Config::S2GCopyC store_c;
        auto thread_store_c = store_c.get_slice(threadIdx.x);
        auto source_c = thread_store_c.partition_S(math_c);
        auto destination_c = thread_store_c.partition_D(math_tile_c);
        auto identity_c =
            thread_store_c.partition_S(make_identity_tensor(make_shape(Int<kN>{}, Int<kMathM>{})));
        auto predicate_c = make_tensor<bool>(shape(identity_c));
#pragma unroll
        for (int value = 0; value < size(identity_c); ++value)
          predicate_c(value) = get<1>(identity_c(value)) < kMathM &&
                               tile_m * kM + get<1>(identity_c(value)) < valid_rows;
        cute::copy_if(store_c, predicate_c, source_c, destination_c);
      }
      // Publish all C reads before the async proxy reuses the aliased stages.
      if constexpr (!kSingleTile) {
        if constexpr (kTmaInput) cutlass::arch::fence_view_async_shared();
        __syncthreads();
        if constexpr (kTmaInput)
          tma.prefetch_task(task_map, cu_seqlens, task_map_len, block, 2, kStages);
      }
    };
    if constexpr (Schedule.narrow_large_m_tail && (kM >= 40 || (kTmaInput && kM == 32))) {
      // Keep the planned operand layout and narrow only the warpgroup math.
      const int remaining_rows = valid_rows - tile_m * kM;
      if constexpr (kTmaInput && (kM == 32 || kM == 48 || kM == 64)) {
        // Dispatch 8-row-stepped WGMMA math heights up to kM.
        if (remaining_rows <= 8)
          run_math(Int<8>{});
        else if (remaining_rows <= 16)
          run_math(Int<16>{});
        else if (remaining_rows <= 24)
          run_math(Int<24>{});
        else if (kM == 32 || remaining_rows <= 32)
          run_math(Int<32>{});
        else if constexpr (kM >= 48) {
          if (remaining_rows <= 40)
            run_math(Int<40>{});
          else if (kM == 48 || remaining_rows <= 48)
            run_math(Int<48>{});
          else if constexpr (kM == 64) {
            if (remaining_rows <= 56)
              run_math(Int<56>{});
            else
              run_math(Int<64>{});
          }
        }
      } else {
        if (remaining_rows <= 16)
          run_math(Int<16>{});
        else if (remaining_rows <= 32)
          run_math(Int<32>{});
        else
          run_math(Int<kM>{});
      }
    } else if constexpr (kGather && kM >= 40) {
      const int remaining_rows = valid_rows - tile_m * kM;
      const int tile_rows = remaining_rows < kM ? remaining_rows : kM;
      if (tile_rows <= 32)
        run_math(Int<32>{});
      else
        run_math(Int<kM>{});
    } else if constexpr (kM == 16) {
      const int remaining_rows = valid_rows - tile_m * kM;
      const int tile_rows = remaining_rows < kM ? remaining_rows : kM;
      if (tile_rows <= 8)
        run_math(Int<8>{});
      else
        run_math(Int<16>{});
    } else {
      run_math(Int<kM>{});
    }
    if constexpr (kTmaInput && !kSingleTile) tma.finish_task();
    if constexpr (kSingleTask || kSingleTile) break;
  }
  if constexpr (!kSingleTask) cudaTriggerProgrammaticLaunchCompletion();
}

template <class Config, bool kGather, KernelProfile Profile, class TmaA, class TmaAS,
          bool kSingleTile = false>
__global__ void __launch_bounds__(
    Config::kThreads,
    (kernel_schedule<Config, kGather, Profile, !std::is_same_v<TmaA, decltype(nullptr)>>()
         .min_blocks))
    group_gemm_w4a8_kernel(void *__restrict__ output, const void *__restrict__ input,
                           const float *__restrict__ input_scale,
                           const int32_t *__restrict__ weight, const uint8_t *__restrict__ relative,
                           const float *__restrict__ common_scale,
                           const int *__restrict__ row_indices, const int *__restrict__ seqlens,
                           const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map,
                           int task_map_len, int source_rows, int problem_n, int problem_k,
                           float *__restrict__ output_scale, float swiglu_limit,
                           const __grid_constant__ TmaA tma_a,
                           const __grid_constant__ TmaAS tma_as) {
  constexpr auto schedule =
      kernel_schedule<Config, kGather, Profile, !std::is_same_v<TmaA, decltype(nullptr)>>();
  group_gemm_w4a8_work<Config, kGather, schedule, TmaA, TmaAS, false, true, kSingleTile>(
      output, input, input_scale, weight, relative, common_scale, row_indices, seqlens, cu_seqlens,
      task_map, task_map_len, source_rows, problem_n, problem_k, output_scale, swiglu_limit, tma_a,
      tma_as, 0, 0);
}

// The device histogram selects which tiling owns the maps.
template <class Config, bool kGather, KernelProfile Profile, class TmaA, class TmaAS,
          bool kSeparateGateCount = false, bool kAlternateTile = (Config::kTileM != 16)>
__global__ void __launch_bounds__(
    Config::kThreads,
    (kernel_schedule<Config, kGather, Profile, !std::is_same_v<TmaA, decltype(nullptr)>>()
         .min_blocks))
    group_gemm_w4a8_adaptive_kernel(
        void *__restrict__ output, const void *__restrict__ input,
        const float *__restrict__ input_scale, const int32_t *__restrict__ weight,
        const uint8_t *__restrict__ relative, const float *__restrict__ common_scale,
        const int *__restrict__ row_indices, const int *__restrict__ seqlens,
        const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map,
        const int *__restrict__ selected_tile_count, int source_rows, int problem_n, int problem_k,
        float *__restrict__ output_scale, float swiglu_limit, const __grid_constant__ TmaA tma_a,
        const __grid_constant__ TmaAS tma_as) {
  constexpr auto schedule =
      kernel_schedule<Config, kGather, Profile, !std::is_same_v<TmaA, decltype(nullptr)>>();
  cudaGridDependencySynchronize();
  const int tile_count = *selected_tile_count;
  int active_tiles = kAlternateTile ? -tile_count : tile_count;
  if constexpr (kSeparateGateCount) {
    // The sign selected the active kernel, so leave inactive values negative.
    if (active_tiles > 0) active_tiles %= w4a8_detail::kAdaptiveTileCountRadix;
  }
  const int task_count = active_tiles * (problem_n / Config::kTileN);
  if (blockIdx.x >= task_count || task_count <= 0) {
    cudaTriggerProgrammaticLaunchCompletion();
    return;
  }

  group_gemm_w4a8_work<Config, kGather, schedule, TmaA, TmaAS, false, false>(
      output, input, input_scale, weight, relative, common_scale, row_indices, seqlens, cu_seqlens,
      task_map, task_count, source_rows, problem_n, problem_k, output_scale, swiglu_limit, tma_a,
      tma_as, 0, 0);
}

using W13WideConfig = w4a8_detail::W4A8GemmConfig<cutlass::bfloat16_t, 8, 128, 128, 4>;
using W13NarrowConfig = w4a8_detail::W4A8GemmConfig<cutlass::bfloat16_t, 8, 64, 128, 4>;
constexpr KernelSchedule kSplitGateUpSchedule{.fixed_n = 2 * kShortIntermediate,
                                              .fixed_k = kShortHidden,
                                              .prefetch_common_scale = true,
                                              .k_unroll = 4};
constexpr int kAdaptiveSharedBytes = shared_memory_bytes<W13WideConfig>(kSplitGateUpSchedule);
static_assert(W13WideConfig::kThreads == 128 && W13NarrowConfig::kThreads == 128);
static_assert(W13NarrowConfig::kShmSize <= W13WideConfig::kShmSize);

__global__ void __launch_bounds__(128, 5) group_gemm_w4a8_w13_tail_n64_kernel(
    void *__restrict__ output, const void *__restrict__ input,
    const float *__restrict__ input_scale, const int32_t *__restrict__ weight,
    const uint8_t *__restrict__ relative, const float *__restrict__ common_scale,
    const int *__restrict__ row_indices, const int *__restrict__ seqlens,
    const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map, int task_map_len,
    int source_rows, int wave, int sm_count) {
  cudaGridDependencySynchronize();
  const int block = blockIdx.x;
  int task = block;
  int half = -1;
  if (task_map[sm_count].x < 0) {
    // Give each N64 half a CTA when fewer tasks than SMs are live.
    task = block / 2;
    half = block % 2;
  } else if (block >= wave) {
    // A valid entry past one and a half waves means splitting every tail
    // task could overfill the second wave. The producer packs valid entries first.
    const int probe = wave + wave / 2;
    if (probe >= task_map_len || task_map[probe].x < 0) {
      const int tail = block - wave;
      task = wave + tail / 2;
      half = tail % 2;
    }
  }
  if (half < 0) {
    group_gemm_w4a8_work<W13WideConfig, true, kSplitGateUpSchedule, decltype(nullptr),
                         decltype(nullptr), true>(output, input, input_scale, weight, relative,
                                                  common_scale, row_indices, seqlens, cu_seqlens,
                                                  task_map, task_map_len, source_rows, 0, 0,
                                                  nullptr, 0.f, nullptr, nullptr, task, 0);
  } else {
    group_gemm_w4a8_work<W13NarrowConfig, true, kSplitGateUpSchedule, decltype(nullptr),
                         decltype(nullptr), true>(output, input, input_scale, weight, relative,
                                                  common_scale, row_indices, seqlens, cu_seqlens,
                                                  task_map, task_map_len, source_rows, 0, 0,
                                                  nullptr, 0.f, nullptr, nullptr, task, half);
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

using W2WideConfig = w4a8_detail::W4A8GemmConfig<cutlass::bfloat16_t, 8, 128, 128, 4>;
using W2NarrowConfig = w4a8_detail::W4A8GemmConfig<cutlass::bfloat16_t, 8, 64, 128, 4>;
constexpr auto kWideDownSchedule =
    kernel_schedule<W2WideConfig, false, KernelProfile::kShortIntermediatePaired, false>();
constexpr auto kSplitDownSchedule =
    kernel_schedule<W2NarrowConfig, false, KernelProfile::kShortIntermediate, false>();
static_assert(W2WideConfig::kThreads == 128 && W2NarrowConfig::kThreads == 128);
static_assert(shared_memory_bytes<W2NarrowConfig>(kSplitDownSchedule) <=
              shared_memory_bytes<W2WideConfig>(kWideDownSchedule));

__global__ void __launch_bounds__(128, kWideDownSchedule.min_blocks)
    group_gemm_w4a8_w2_split_n64_kernel(
        void *__restrict__ output, const void *__restrict__ input,
        const float *__restrict__ input_scale, const int32_t *__restrict__ weight,
        const uint8_t *__restrict__ relative, const float *__restrict__ common_scale,
        const int *__restrict__ seqlens, const int *__restrict__ cu_seqlens,
        const int4 *__restrict__ task_map, int task_map_len, int source_rows, int split_limit) {
  cudaGridDependencySynchronize();
  if (task_map[split_limit].x < 0) {
    const int block = blockIdx.x;
    group_gemm_w4a8_work<W2NarrowConfig, false, kSplitDownSchedule, decltype(nullptr),
                         decltype(nullptr), true>(
        output, input, input_scale, weight, relative, common_scale, nullptr, seqlens, cu_seqlens,
        task_map, task_map_len, source_rows, 0, 0, nullptr, 0.f, nullptr, nullptr, block / 2,
        block % 2);
    cudaTriggerProgrammaticLaunchCompletion();
  } else {
    group_gemm_w4a8_work<W2WideConfig, false, kWideDownSchedule, decltype(nullptr),
                         decltype(nullptr), false, false>(
        output, input, input_scale, weight, relative, common_scale, nullptr, seqlens, cu_seqlens,
        task_map, task_map_len, source_rows, 0, 0, nullptr, 0.f, nullptr, nullptr, 0, 0);
  }
}

template <class Config, int kSplitK>
__global__ void __launch_bounds__(Config::kThreads, 2) group_gemm_w4a8_splitk_kernel(
    float *__restrict__ output, const void *__restrict__ input,
    const float *__restrict__ input_scale, const int32_t *__restrict__ weight,
    const uint8_t *__restrict__ relative, const float *__restrict__ common_scale,
    const int *__restrict__ row_indices, const int *__restrict__ seqlens,
    const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map, int task_map_len,
    int source_rows, int output_rows, int n, int k) {
  using namespace cute;  // NOLINT
  using Tin = typename Config::Tin;
  using SmemA = typename Config::SmemLayoutA;
  constexpr int kM = Config::kTileM;
  constexpr int kN = Config::kTileN;
  constexpr int kK = Config::kTileK;
  constexpr int kStages = Config::kStage;
  static_assert(kM == 8 && (kN == 64 || kN == 128) && (kSplitK == 2 || kSplitK == 4));
  constexpr KernelSchedule kSchedule{
      .activation = ActivationLoad::kPerStage,
      .prefetch_common_scale = false,
      .overlap_panels = (kN == 128),
      .min_blocks = 2,
  };
  using CpAsync = W4A8CpAsyncPipeline<Config, true, kSchedule>;

  extern __shared__ __align__(128) uint8_t memory[];
  auto *shared_a = reinterpret_cast<Tin *>(memory);
  auto *shared_w = memory + cosize(SmemA{});
  auto *shared_relative = shared_w + kStages * Config::kPackedStageBytes;
  auto *shared_scales =
      reinterpret_cast<float *>(shared_relative + kStages * Config::kRelativeStageBytes);
  auto *shared_sources = reinterpret_cast<int *>(memory + Config::kShmSize);
  auto a = make_tensor(make_smem_ptr(shared_a), SmemA{});
  typename Config::G2SCopyA copy_a;
  auto a_destination = copy_a.get_slice(threadIdx.x % 128).partition_D(a);

  const int task_id = blockIdx.x / kSplitK;
  const int split_id = blockIdx.x % kSplitK;
  const int num_k = k / kK;
  const int k_tiles_per_split = num_k / kSplitK;
  const int tile_begin = split_id * k_tiles_per_split;
  const int tile_end = tile_begin + k_tiles_per_split;

  cudaGridDependencySynchronize();
  if (task_id < task_map_len) {
    const int4 task = task_map[task_id];
    const int expert = task.x;
    if (expert >= 0) {
      const int tile_m = task.y;
      const int tile_n = task.z;
      const int first = cu_seqlens[expert];
      const int valid_rows = seqlens[expert];
      const int row_base = first + tile_m * kM;
      const int n_base = tile_n * kN;
      constexpr int kRowsPerCopy = 128 / (kK / 16);
      constexpr int kSourceIterations = (kM + kRowsPerCopy - 1) / kRowsPerCopy;
      auto activation_sources = make_tensor<int>(Int<kSourceIterations>{});
      int scale_source = -1;
      CpAsync::map_rows(activation_sources, scale_source, shared_sources, row_indices, source_rows,
                        row_base, tile_m, valid_rows);

      using Mma = decltype(make_tiled_mma(w4a8_detail::select_rs_mma<kM>(),
                                          typename Config::WarpGroupLayout{}));
      Mma mma;
      auto thread_mma = mma.get_slice(threadIdx.x);
      auto coordinates =
          thread_mma.partition_C(make_identity_tensor(make_shape(Int<kN>{}, Int<kM>{})));
      auto total = make_tensor<float>(shape(coordinates));
      auto partial = make_tensor<float>(make_shape(shape<0>(total), Int<1>{}, Int<1>{}));
      auto decoded_weight = make_tensor<Tin>(make_shape(Int<16>{}, Int<1>{}, Int<4>{}));
      auto raw_weight = make_tensor<uint32_t>(Int<8>{});
      clear(total);

      auto prefetch = [&](int tile, int stage) {
        CpAsync::template prefetch<kM>(
            a_destination, activation_sources, scale_source, static_cast<const uint8_t *>(input),
            input_scale, weight, relative, common_scale, shared_w, shared_relative, shared_scales,
            shared_sources, expert, row_base, valid_rows - tile_m * kM, n_base, n, k, tile_end,
            tile, stage);
      };
#pragma unroll
      for (int s = 0; s < kStages; ++s) prefetch(tile_begin + s, s);
      auto promote = [&](auto panel, int scale_stage, const auto &accumulator) {
        const float *scale = shared_scales + scale_stage * kM;
#pragma unroll
        for (int value = 0; value < size<0>(total); ++value) {
          const int row = get<1>(coordinates(value, panel, Int<0>{}));
          total(value, panel, Int<0>{}) += accumulator(value, Int<0>{}, Int<0>{}) * scale[row];
        }
      };

      cp_async_wait<kStages - 1>();
      __syncthreads();

      int stage = 0;
      for (int tile = tile_begin; tile < tile_end; ++tile) {
        const uint8_t *packed = shared_w + stage * Config::kPackedStageBytes;
        const uint8_t *scales = shared_relative + stage * Config::kRelativeStageBytes;
        auto a_stage = local_tile(a(_, _, stage), make_tile(Int<kM>{}, Int<kK>{}),
                                  make_coord(Int<0>{}, Int<0>{}));
        auto a_fragment = thread_mma.make_fragment_B(thread_mma.partition_B(a_stage));
        auto issue = [&](auto &weight_fragment, auto &accumulator) {
          warpgroup_fence_operand(weight_fragment);
          warpgroup_fence_operand(accumulator);
          mma.accumulate_ = GMMA::ScaleOut::Zero;
          warpgroup_arrive();
          gemm(mma, weight_fragment(_, _, Int<0>{}), a_fragment(_, _, Int<0>{}), accumulator);
          mma.accumulate_ = GMMA::ScaleOut::One;
          gemm(mma, weight_fragment(_, _, Int<1>{}), a_fragment(_, _, Int<1>{}), accumulator);
          gemm(mma, weight_fragment(_, _, Int<2>{}), a_fragment(_, _, Int<2>{}), accumulator);
          gemm(mma, weight_fragment(_, _, Int<3>{}), a_fragment(_, _, Int<3>{}), accumulator);
          warpgroup_commit_batch();
        };
        if constexpr (kN == 128) {
          auto next_weight = make_tensor<Tin>(shape(decoded_weight));
          auto next_partial = make_tensor<float>(shape(partial));
          w4a8_detail::decode_weight_panel<Config, 0, false>(packed, scales, decoded_weight,
                                                             threadIdx.x, raw_weight.data());
          issue(decoded_weight, partial);
          w4a8_detail::decode_weight_panel<Config, 1, false>(packed, scales, next_weight,
                                                             threadIdx.x, raw_weight.data());
          issue(next_weight, next_partial);
          if (tile + 1 < tile_end) cp_async_wait<kStages - 2>();
          warpgroup_wait<1>();
          warpgroup_fence_operand(decoded_weight);
          warpgroup_fence_operand(partial);
          promote(Int<0>{}, stage, partial);
          warpgroup_wait<0>();
          warpgroup_fence_operand(next_weight);
          warpgroup_fence_operand(next_partial);
          promote(Int<1>{}, stage, next_partial);
        } else {
          w4a8_detail::decode_weight_panel<Config, 0, false>(packed, scales, decoded_weight,
                                                             threadIdx.x, raw_weight.data());
          issue(decoded_weight, partial);
          if (tile + 1 < tile_end) cp_async_wait<kStages - 2>();
          warpgroup_wait<0>();
          warpgroup_fence_operand(decoded_weight);
          warpgroup_fence_operand(partial);
          promote(Int<0>{}, stage, partial);
        }
        if (tile + 1 < tile_end) {
          __syncthreads();
          prefetch(tile + kStages, stage);
        }
        stage = stage + 1 == kStages ? 0 : stage + 1;
      }
      cp_async_wait<0>();
      __syncthreads();

      auto *smem_f = reinterpret_cast<float *>(memory);
      const float *expert_scale = common_scale + static_cast<int64_t>(expert) * n;
#pragma unroll
      for (int value = 0; value < size(total); ++value) {
        const int col = get<0>(coordinates(value));
        const int row = get<1>(coordinates(value));
        smem_f[row * kN + col] = total(value) * expert_scale[n_base + col];
      }
      __syncthreads();

      constexpr int kLanesPerRow = kN / 4;
      const int valid_local = valid_rows - tile_m * kM;
      float *dst_base =
          output + (static_cast<int64_t>(split_id) * output_rows + row_base) * n + n_base;
#pragma unroll
      for (int idx = threadIdx.x; idx < kM * kLanesPerRow; idx += Config::kThreads) {
        const int row = idx / kLanesPerRow;
        const int col = (idx % kLanesPerRow) * 4;
        if (row < valid_local) {
          *reinterpret_cast<float4 *>(dst_base + row * n + col) =
              *reinterpret_cast<const float4 *>(smem_f + row * kN + col);
        }
      }
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

}  // namespace kernels
}  // namespace group_gemm_cp_async
}  // namespace hpc

#endif  // SRC_GROUP_GEMM_SM90_W4A8_KERNELS_CUH_
