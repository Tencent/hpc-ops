// Copyright (C) 2026 Tencent.

#ifndef SRC_GROUP_GEMM_SM90_CP_ASYNC_W4A8_CONFIG_H_
#define SRC_GROUP_GEMM_SM90_CP_ASYNC_W4A8_CONFIG_H_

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
  } else if constexpr (kTileM == 32) {
    return cute::SM90_64x32x32_F32E4M3E4M3_RS_TN<>{};
  } else {
    static_assert(kTileM == 40);
    return cute::SM90_64x40x32_F32E4M3E4M3_RS_TN<>{};
  }
}

// A is the activation in the operator's naming. SwapAB puts weights into
// WGMMA register operand A, and the existing swizzled activation into operand B.
template <typename Tout, int kTileM, int kTileN = 64, int kTileK = 128, int kStages = 3>
struct W4A8GemmConfig
    : config::FP8GemmConfig<cute::float_e4m3_t, Tout, kTileM, kTileN, kTileK, kStages> {
  static_assert(kTileK == 128 && kTileN % 64 == 0);
  using Base = config::FP8GemmConfig<cute::float_e4m3_t, Tout, kTileM, kTileN, kTileK, kStages>;
  static constexpr int kWarpGroups = kTileN >= 256 || (kTileN == 128 && kTileM == 40) ? 2 : 1;
  static constexpr int kThreads = 128 * kWarpGroups;
  static constexpr int kPanelsPerWarpGroup = kTileN / (64 * kWarpGroups);
  static_assert(kTileN % (64 * kWarpGroups) == 0);
  using WarpGroupLayout = decltype(cute::make_layout(
      cute::make_shape(cute::Int<kWarpGroups>{}, cute::Int<1>{}, cute::Int<1>{})));
  using TiledMMA = decltype(cute::make_tiled_mma(select_rs_mma<kTileM>(), WarpGroupLayout{}));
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
}  // namespace group_gemm_cp_async
}  // namespace hpc

#endif  // SRC_GROUP_GEMM_SM90_CP_ASYNC_W4A8_CONFIG_H_
