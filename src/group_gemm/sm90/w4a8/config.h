// Copyright (C) 2026 Tencent.

#ifndef SRC_GROUP_GEMM_SM90_W4A8_CONFIG_H_
#define SRC_GROUP_GEMM_SM90_W4A8_CONFIG_H_

#include <type_traits>

#include "src/group_gemm/sm90/cp_async/config.h"

namespace hpc {
namespace group_gemm_cp_async {
namespace w4a8_detail {

template <int kTileM>
CUTE_HOST_DEVICE constexpr auto select_rs_mma() {
  if constexpr (kTileM == 8) {
    return cute::SM90_64x8x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 16) {
    return cute::SM90_64x16x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 24) {
    return cute::SM90_64x24x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 32) {
    return cute::SM90_64x32x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 40) {
    return cute::SM90_64x40x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 48) {
    return cute::SM90_64x48x32_F32E4M3E4M3_RS_TN<>{};
  } else if constexpr (kTileM == 56) {
    return cute::SM90_64x56x32_F32E4M3E4M3_RS_TN<>{};
  } else {
    static_assert(kTileM == 64);
    return cute::SM90_64x64x32_F32E4M3E4M3_RS_TN<>{};
  }
}

// A is the activation in the operator's naming. SwapAB puts weights into
// WGMMA register operand A, and the existing swizzled activation into operand B.
template <typename Tout, int kTileM, int kTileN, int kTileK, int kStages>
struct W4A8GemmConfig
    : config::FP8GemmConfig<cute::float_e4m3_t, Tout, kTileM, kTileN, kTileK, kStages> {
  static_assert(kTileK == 128 && kTileN % 64 == 0);
  using Base = config::FP8GemmConfig<cute::float_e4m3_t, Tout, kTileM, kTileN, kTileK, kStages>;
  static constexpr int kWarpGroups = kTileN >= 256 ? 2 : 1;
  static constexpr int kThreads = 128 * kWarpGroups;
  static constexpr int kPanelsPerWarpGroup = kTileN / (64 * kWarpGroups);
  static_assert(kTileN % (64 * kWarpGroups) == 0);
  using WarpGroupLayout = decltype(cute::make_layout(
      cute::make_shape(cute::Int<kWarpGroups>{}, cute::Int<1>{}, cute::Int<1>{})));
  // M40 has five groups of eight values and uses the four-value store atom.
  using R2SCopyAtomC =
      std::conditional_t<kTileM == 40, cute::Copy_Atom<cute::SM90_U16x4_STSM_T, Tout>,
                         typename Base::R2SCopyAtomC>;
  static constexpr int kPackedStageBytes = kTileN * kTileK / 2;
  static constexpr int kRelativeStageBytes = kTileN * (kTileK / 32);
  static constexpr int kScaleStageBytes = kTileM * sizeof(float);
  static constexpr int shm_xw =
      cute::cosize(typename Base::SmemLayoutA{}) +
      kStages * (kPackedStageBytes + kRelativeStageBytes + kScaleStageBytes);
  static constexpr int kShmSize = shm_xw > Base::shm_y ? shm_xw : Base::shm_y;
};

}  // namespace w4a8_detail

namespace kernels {

enum class ActivationLoad {
  kPerStage,
  kIndexedRowScales,
  kWarpGatherRowScales,
  kGroupedRowScales,
  kGroupedMathRows,
  kTmaSingleTile,
  kTmaRing,
  kTmaRingChunk4,
};

struct KernelSchedule {
  int fixed_n = 0;
  int fixed_k = 0;
  ActivationLoad activation = ActivationLoad::kPerStage;
  bool prefetch_common_scale = false;
  bool overlap_panels = false;
  bool narrow_large_m_tail = false;
  int k_unroll = 1;
  int min_blocks = 2;
};

// A scalar profile also works in the CUDA launcher's generated host stub.
enum class KernelProfile {
  kDefault,
  kShortIntermediate,
  kTwelveScales,
  kTwelveScalesPaired,
  kShortDownDynamicN,
  kTwelveScaleDownDynamicN,
  kShortIntermediatePaired,
};

constexpr int kShortHidden = 2048;
constexpr int kShortIntermediate = 512;
constexpr int kTwelveScaleWidth = 1536;
constexpr int kThreeStageGateUp = 3;

template <class Config, bool kGather, KernelProfile Profile, bool kTma>
constexpr KernelSchedule kernel_schedule() {
  constexpr int kM = Config::kTileM;
  constexpr int kN = Config::kTileN;
  constexpr bool kWideM8 = kGather && kM == 8 && kN == 256;
  constexpr bool kWarpGather = kWideM8 && Config::kStage == kThreeStageGateUp;
  constexpr bool kWarpGatherM16 = kGather && kM == 16 && (kN == 256 || kN == 512);
  constexpr bool kCompactM16 = kGather && kM == 16 && kN == 256;
  constexpr int kDefaultMinBlocks = (kWideM8 || kCompactM16) ? 3 : 2;
  constexpr bool kDynamicN = Profile == KernelProfile::kShortDownDynamicN ||
                             Profile == KernelProfile::kTwelveScaleDownDynamicN;
  static_assert(!kDynamicN || !kGather);
  if constexpr (Profile == KernelProfile::kShortIntermediate ||
                Profile == KernelProfile::kShortDownDynamicN ||
                Profile == KernelProfile::kShortIntermediatePaired) {
    constexpr bool kGroupedScales = !kGather && kM <= 16;
    constexpr bool kOverlap = Profile == KernelProfile::kShortIntermediatePaired ||
                              (kTma && (kM == 40 || (!kGather && kM == 32))) ||
                              (kGather && kM == 8 && kN == 128);
    return {
        .fixed_n = kDynamicN ? 0 : (kGather ? 2 * kShortIntermediate : kShortHidden),
        .fixed_k = kGather ? kShortHidden : kShortIntermediate,
        .activation = kTma ? (kGather ? ActivationLoad::kTmaRingChunk4
                                      : ActivationLoad::kTmaSingleTile)
                      : (kWarpGather || kCompactM16) ? ActivationLoad::kWarpGatherRowScales
                      : kGroupedScales ? (kM == 16 ? ActivationLoad::kGroupedMathRows
                                                   : ActivationLoad::kGroupedRowScales)
                                       : ActivationLoad::kPerStage,
        .prefetch_common_scale =
            !kTma && !kWarpGather && !kCompactM16 && (kM == 8 || kGroupedScales),
        .overlap_panels = (kGather && kTma) ? false : kOverlap,
        .narrow_large_m_tail = kM >= 40 || (kTma && kM == 32),
        .k_unroll = kWarpGather                                        ? Config::kStage
                    : (kGather && kM == 8 && (kN == 128 || kN == 256)) ? 4
                                                                       : 1,
        .min_blocks = (kTma && !kGather && kM == 32 && kN == 128) ? 4
                      : kWarpGather                               ? 4
                                                                  : kDefaultMinBlocks,
    };
  }
  if constexpr (Profile == KernelProfile::kTwelveScales ||
                Profile == KernelProfile::kTwelveScalesPaired ||
                Profile == KernelProfile::kTwelveScaleDownDynamicN) {
    if constexpr (kGather && (kM >= 40 || (kTma && kM == 32))) {
      return {
          .fixed_n = 2 * kTwelveScaleWidth,
          .fixed_k = kTwelveScaleWidth,
          .activation = kTma ? ActivationLoad::kTmaRing : ActivationLoad::kPerStage,
          .overlap_panels = false,
          .narrow_large_m_tail = true,
          .min_blocks = kDefaultMinBlocks,
      };
    }
    constexpr bool kPaired = Profile == KernelProfile::kTwelveScalesPaired;
    constexpr auto kCopy = !kGather                          ? ActivationLoad::kGroupedMathRows
                           : (kWarpGather || kWarpGatherM16) ? ActivationLoad::kWarpGatherRowScales
                                                             : ActivationLoad::kIndexedRowScales;
    constexpr bool kOverlap =
        kPaired || (kTma && !kGather && kM == 32 && kN == 128) ||
        (!kGather && kN == 128 && (kM == 16 || (kDynamicN && kM == 8)));
    return {
        .fixed_n = kDynamicN ? 0 : (kGather ? 2 * kTwelveScaleWidth : kTwelveScaleWidth),
        .fixed_k = kTwelveScaleWidth,
        .activation = kTma ? ActivationLoad::kTmaRing : kCopy,
        .overlap_panels = kOverlap,
        .narrow_large_m_tail = kTma,
        .k_unroll = (kWarpGather || (kWarpGatherM16 && !kCompactM16)) ? Config::kStage
                    : !kTma && (!kGather || kM == 8)                  ? 4
                                                                      : 1,
        .min_blocks = (kPaired || (kDynamicN && !kTma && kM == 8) ||
                       (kGather && kM == 8 && kN == 128 && !kTma))
                          ? 5
                      : (kTma && !kGather && kM == 32 && kN == 128) ? 4
                      : kWarpGather                                 ? 4
                                                                    : kDefaultMinBlocks,
    };
  }
  return {
      .activation = (kTma && kGather) ? ActivationLoad::kTmaRingChunk4 : ActivationLoad::kPerStage,
      .prefetch_common_scale = !kWarpGather && kM <= 16 && kN <= Config::kThreads,
      .overlap_panels = (kM == 8 && kN == 128) || (kTma && !kGather && kM == 32 && kN == 128),
      .narrow_large_m_tail = kM >= 40 || (kTma && kM == 32),
      .k_unroll = (kGather && kM == 8 && kN == 128) ? 4 : 1,
      .min_blocks = (kTma && !kGather && kM == 32 && kN == 128) ? 4
                    : kWarpGather                               ? 4
                                                                : kDefaultMinBlocks,
  };
}

template <class Config>
constexpr int extra_activation_scale_bytes(KernelSchedule schedule) {
  if (schedule.activation == ActivationLoad::kPerStage) return 0;
  if (schedule.activation == ActivationLoad::kTmaRingChunk4)
    return Config::kStage * Config::kTileM * static_cast<int>(sizeof(float));
  return (schedule.fixed_k / 128 - Config::kStage) * Config::kTileM *
         static_cast<int>(sizeof(float));
}

template <class Config>
constexpr int shared_memory_bytes(KernelSchedule schedule) {
  return Config::kShmSize + Config::kTileM * static_cast<int>(sizeof(int)) +
         extra_activation_scale_bytes<Config>(schedule) +
         (schedule.prefetch_common_scale ? Config::kTileN * static_cast<int>(sizeof(float)) : 0);
}

}  // namespace kernels
}  // namespace group_gemm_cp_async
}  // namespace hpc

#endif  // SRC_GROUP_GEMM_SM90_W4A8_CONFIG_H_
