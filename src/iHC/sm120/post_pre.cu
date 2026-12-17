// Copyright 2026 Tencent
// Copyright 2026, The FlagOS Contributors.

#include "src/iHC/iHC.h"
#include "src/iHC/post_pre.cuh"

namespace hpc {
namespace iHC {

template <int kHiddenDim, bool kFuseRmsNorm, bool kCastBfloatForNorm, bool kUsePDL>
cudaError_t launch_post_pre_arch(int num_batch, cudaStream_t stream, __nv_bfloat16* y_ptr,
                                 __nv_bfloat16* z_ptr, float* H_post_out_ptr,
                                 const __nv_bfloat16* xa_ptr, const __nv_bfloat16* residual_ptr,
                                 const float* H_post_in_ptr, const float* w_ptr,
                                 const float* hc_scale_ptr, const float* hc_base_ptr,
                                 float norm_eps, float hc_eps, float magnitude,
                                 const __nv_bfloat16* rms_weight_ptr, float rms_eps) {
  constexpr int kPairFmaWaves = kHiddenDim == 3072 ? 2 : 0;
  return launch_post_pre_generic<kHiddenDim, kFuseRmsNorm, kCastBfloatForNorm, kUsePDL,
                                 kPairFmaWaves>(
      num_batch, stream, y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr,
      hc_scale_ptr, hc_base_ptr, norm_eps, hc_eps, magnitude, rms_weight_ptr, rms_eps);
}

cudaError_t fuse_ihc_post_pre_async(__nv_bfloat16* y_ptr, __nv_bfloat16* z_ptr,
                                    float* H_post_out_ptr, const __nv_bfloat16* xa_ptr,
                                    const __nv_bfloat16* residual_ptr, const float* H_post_in_ptr,
                                    const float* w_ptr, const float* hc_scale_ptr,
                                    const float* hc_base_ptr, int num_batch, int hc_mult,
                                    int hidden_dim, float norm_eps, float hc_eps, float magnitude,
                                    cudaStream_t stream, const __nv_bfloat16* rms_weight_ptr,
                                    float rms_eps, bool cast_bfloat_for_norm, bool use_pdl) {
  return dispatch_fuse_ihc_post_pre(y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr,
                                    H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr, num_batch,
                                    hc_mult, hidden_dim, norm_eps, hc_eps, magnitude, stream,
                                    rms_weight_ptr, rms_eps, cast_bfloat_for_norm, use_pdl);
}

}  // namespace iHC
}  // namespace hpc
