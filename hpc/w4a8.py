# Copyright (C) 2026 Tencent.

"""Offline preparation for the SM90 MXFP4-weight / FP8-activation GEMM.

The weight representation is E2M1 with one E8M0 exponent per 32 values.
The kernel decodes ``q4 * 2**(relative_exp - 6)`` before applying a common
scale for each output channel. The encoding is
``relative_exp = adjusted_exp - base + 1`` and ``common_scale = 2**(base - 122)``.
Each output channel has its own exponent window. Preparation can optionally
reject a nonzero group that needs lossy FP4 conversion.

These helpers validate tensor *contents* and can copy metadata from CUDA to
CPU. They are preparation utilities, not CUDA-graph-safe forward operators.
Prepare weights once after loading; forward builds routing metadata on the GPU.
"""

import torch


_MAX_EXPONENT_SPAN = 11
_MAX_COMMON_BASE = 249  # 2**(249 - 122) is finite in FP32.


def _requantize_fp4_groups(groups, affected, delta):
    # E2M1 magnitudes scaled by 2**-delta, with halfway cases rounded away
    # from zero as in Humming 0.1.20. At delta >= 5 every magnitude is zero.
    magnitudes = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 1, 2, 2, 3, 4, 5],
            [0, 0, 1, 1, 1, 2, 2, 3],
            [0, 0, 0, 0, 1, 1, 1, 2],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [0] * 8,
        ],
        dtype=torch.uint8,
        device=groups.device,
    )
    shift = delta[affected].clamp(max=5).long().unsqueeze(-1)

    def convert(codes):
        sign = torch.where(codes == 8, 0, codes & 8)
        return magnitudes[shift, (codes & 7).long()] | sign

    codes = groups[affected]
    rounded = groups.clone()
    rounded[affected] = convert(codes & 15) | (convert(codes >> 4) << 4)
    return rounded.flatten(-2)


def prepare_mxfp4_w4a8(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    strict: bool = False,
):
    """Prepare MXFP4 weights using a fused E8M0 exponent window.

    Args:
        weight_packed: Contiguous ``[E,N,K/2]`` uint8 tensor, low nibble first.
            A contiguous int32 ``[E,N,K/8]`` view of the same bytes is accepted.
        weight_scale: Contiguous ``[E,N,K/32]`` E8M0 exponent bytes (uint8), or
            a ``torch.float8_e8m0fnu`` view of those bytes. Both inputs must be
            on the same device. CPU preparation is supported.
        strict: If true, reject any nonzero group that would be requantized.
            By default, groups more than 11 steps below their row maximum
            are requantized to fit the FP8 dequantization window.

    Returns:
        ``(weight_uint8, relative_exp_uint8, common_scale_float32)``. The
        shapes are ``[E,N,K/2]``, ``[E,N,K/32]``, and ``[E,N]``.
        The weight is a byte view unless an affected group was requantized.

    Raises:
        ValueError: Invalid shape, noncontiguous storage, E8M0 NaN code 255,
            or an out-of-window nonzero row group when ``strict=True``.
            N must be a multiple of 64 and K a multiple of 128.
        TypeError: An input has an unsupported dtype.

    This function synchronizes when its inputs are on CUDA. Prepare weights
    outside inference forward and CUDA Graph capture.
    """
    if weight_packed.dtype not in (torch.uint8, torch.int32):
        raise TypeError("weight_packed must have uint8 or int32 dtype")
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if weight_scale.dtype != torch.uint8 and weight_scale.dtype != e8m0_dtype:
        raise TypeError("weight_scale must have uint8 or float8_e8m0fnu dtype")
    if weight_packed.ndim != 3 or weight_scale.ndim != 3:
        raise ValueError("weight_packed and weight_scale must be rank-3 tensors")
    if not weight_packed.is_contiguous() or not weight_scale.is_contiguous():
        raise ValueError("weight_packed and weight_scale must be contiguous")
    if weight_packed.device != weight_scale.device:
        raise ValueError("weight_packed and weight_scale must be on the same device")
    packed = weight_packed.view(torch.uint8)
    e, n, packed_k = packed.shape
    k = packed_k * 2
    if e < 1 or n < 1 or k < 1 or n % 64 or k % 128:
        raise ValueError("Require E>0, N a positive multiple of 64, K a positive multiple of 128")
    if weight_scale.shape != (e, n, k // 32):
        raise ValueError("weight_scale must have shape [E,N,K/32]")
    exponents = weight_scale.view(torch.uint8).to(torch.int16)
    minimum, maximum = torch.aminmax(exponents, dim=-1, keepdim=True)
    if bool((maximum == 255).any()):
        raise ValueError("E8M0 exponent byte 255 encodes NaN and is not supported")

    base = minimum.maximum(maximum - _MAX_EXPONENT_SPAN).clamp(max=_MAX_COMMON_BASE)
    delta = base - exponents
    below_window = delta > 0
    if bool(below_window.any()):
        # Humming includes all scales in the window calculation. Only groups
        # with nonzero weights need requantization when raised to the base.
        groups = packed.unflatten(-1, (-1, 16))
        nonzero = (groups & 0x77).any(dim=-1).bool()
        affected = below_window & nonzero
        if bool(affected.any()):
            if strict:
                raise ValueError(
                    "Per-row E8M0 exponent range exceeds 11 for a nonzero weight group"
                )
            packed = _requantize_fp4_groups(groups, affected, delta)

    relative = (exponents.maximum(base) - base + 1).to(torch.uint8).contiguous()
    common = torch.exp2(base.squeeze(-1).float() - 122).contiguous()
    return packed, relative, common


def _pack_w4a8_operands(raw: torch.Tensor, relative: torch.Tensor):
    """Pack validated uint8 [E,N,K/2] and [E,N,K/32], outside inference.

    Returns int32 [E,K/64,8*N] and opaque uint8 [E,K/32,N]. Weights remain
    four bits each; no tensor-wide FP8/FP16 dequantization is performed.
    """
    e, n, half_k = raw.shape
    k = half_k * 2
    thread = torch.arange(128, device=raw.device)
    row0 = (thread // 4) % 8 + (thread // 32) * 16
    rows = torch.stack((row0, row0 + 8), dim=1)
    columns = (thread % 4)[:, None] * 2 + torch.tensor((0, 1, 8, 9), device=raw.device)[None, :]
    tiles = raw.reshape(e, n // 64, 64, k // 32, 16).permute(0, 1, 3, 2, 4)
    lane_bytes = tiles[..., rows[..., None], columns[:, None, :]].contiguous()
    # Magnitudes stay in their ordinary nibble positions. The signs for
    # nibble values 0..7 become [s0,s4,s1,s5,s2,s6,s3,s7], so register decode
    # can merge all four byte signs with one mask per output uint32.
    interleaved = lane_bytes & 0x77
    for i in range(4):
        lower = (lane_bytes[..., i // 2] >> ((i % 2) * 4)) & 0x08
        upper = (lane_bytes[..., 2 + i // 2] >> ((i % 2) * 4)) & 0x08
        interleaved[..., i] |= lower | (upper << 4)
    words = interleaved.contiguous().view(torch.int32).squeeze(-1)
    # [E,N64,K32,thread,channel-pair] -> [E,K64,N64,thread,K32-pair,channel-pair].
    packed = words.reshape(e, n // 64, k // 64, 2, 128, 2)
    packed = packed.permute(0, 2, 1, 4, 3, 5).contiguous().reshape(e, k // 64, n * 8)
    # Physical scales: [E,K128,N64,warp4,lane_group8,K32_4,rowpair2].
    # One aligned 8B vector holds all four K32 scales for an RS row pair.
    # Warp-major pairs give each warp eight consecutive vectors.
    scales = relative.reshape(e, n // 64, 4, 2, 8, k // 128, 4)
    scales = scales.permute(0, 5, 1, 2, 4, 6, 3).contiguous().reshape(e, k // 32, n)
    return packed, scales


def prepare_w4a8_weights(
    weight_packed: torch.Tensor, weight_scale: torch.Tensor, *, strict: bool = False
):
    """Prepare MXFP4 weights for the native H20 W4A8 MoE, offline.

    Inputs are canonical uint8 [E,N,K/2] and E8M0 [E,N,K/32]. Returns packed
    int32 [E,K/64,8*N], uint8 relative exponents [E,K/32,N], and FP32 common
    scales [E,N] in logical output-channel order.
    See ``prepare_mxfp4_w4a8`` for the exponent window and strict mode.
    """
    raw, relative, common = prepare_mxfp4_w4a8(weight_packed, weight_scale, strict=strict)
    packed, relative = _pack_w4a8_operands(raw, relative)
    return packed, relative, common
