# Copyright (C) 2026 Tencent.

import pytest
import torch

from hpc.w4a8 import prepare_mxfp4_w4a8, prepare_w4a8_weights


def test_prepare_mxfp4_strict_scale_identity_and_views():
    packed = torch.arange(256, dtype=torch.uint8).repeat(2 * 64 * 64 // 256).reshape(2, 64, 64)
    scale = torch.full((2, 64, 4), 120, dtype=torch.uint8)
    scale[0, :, 1] = 131  # The full legal relative-exponent range, 1..12.
    scale[1, :, :] = 127
    weight, relative, common = prepare_mxfp4_w4a8(packed, scale, strict=True)
    assert torch.equal(weight, packed)
    assert relative.dtype == torch.uint8 and common.dtype == torch.float32
    assert common.shape == (2, 64) and common.is_contiguous()
    assert int(relative.min()) == 1 and int(relative.max()) == 12
    # q4 * 2**(rel-6) * common equals q4 * the original E8M0 group scale.
    restored = torch.exp2(relative.float() - 6) * common[..., None]
    torch.testing.assert_close(restored, torch.exp2(scale.float() - 127), rtol=0, atol=0)
    viewed = prepare_mxfp4_w4a8(packed.view(torch.int32), scale.view(torch.float8_e8m0fnu))
    for actual, expected in zip(viewed, (weight, relative, common)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("strict", [True, False])
def test_prepare_mxfp4_rejects_nan_exponents_even_in_zero_groups(strict):
    packed = torch.zeros(2, 64, 64, dtype=torch.uint8)
    scales = torch.full((2, 64, 4), 120, dtype=torch.uint8)
    scales[0, 0, 0] = 255
    with pytest.raises(ValueError, match="255"):
        prepare_mxfp4_w4a8(packed, scales, strict=strict)


def test_prepare_mxfp4_ignores_zero_only_underflow_but_uses_zero_group_maximum():
    packed = torch.zeros(1, 64, 64, dtype=torch.uint8)
    packed[0, 0, 16:32] = 0x88
    packed[0, 0, 32:] = 0xA2
    scales = torch.zeros(1, 64, 4, dtype=torch.uint8)
    scales[0, 0] = torch.tensor([0, 0, 120, 131], dtype=torch.uint8)

    weight, relative, common = prepare_mxfp4_w4a8(packed, scales, strict=True)
    assert torch.equal(weight, packed)
    assert common.shape == (1, 64)
    assert relative[0, 0].tolist() == [1, 1, 1, 12]

    # A high scale on an all-zero group in another row leaves this row intact.
    scales[0, 1, 0] = 132
    weight, relative, common = prepare_mxfp4_w4a8(packed, scales, strict=True)
    assert torch.equal(weight, packed)
    assert relative[0, 0].tolist() == [1, 1, 1, 12]
    torch.testing.assert_close(common[0, 0], torch.tensor(0.25), rtol=0, atol=0)

    # Humming's window includes high scales on zero groups in the same row.
    scales[0, 0, 0] = 132
    with pytest.raises(ValueError, match="exponent range"):
        prepare_mxfp4_w4a8(packed, scales, strict=True)
    weight, relative, common = prepare_mxfp4_w4a8(packed, scales)
    assert relative[0, 0].tolist() == [12, 1, 1, 11]
    assert weight[0, 0, 32:48].tolist() == [0x91] * 16
    torch.testing.assert_close(common[0, 0], torch.tensor(0.5), rtol=0, atol=0)


@pytest.mark.parametrize("strict", [True, False])
def test_prepare_mxfp4_row_scales_preserve_cross_row_weights(strict):
    packed = torch.full((2, 64, 64), 0xA2, dtype=torch.uint8)
    bases = torch.full((2, 64), 120, dtype=torch.int16)
    bases[:, 1::2] = 136
    bases[1, -1] = 251
    scales = (bases[..., None] + torch.arange(4)).to(torch.uint8)

    weight, relative, common = prepare_mxfp4_w4a8(packed, scales, strict=strict)
    assert torch.equal(weight, packed)
    assert common.shape == (2, 64) and bool(torch.isfinite(common).all())
    restored = common[..., None] * torch.exp2(relative.float() - 6)
    torch.testing.assert_close(restored, torch.exp2(scales.float() - 127), rtol=0, atol=0)
    _, _, packed_common = prepare_w4a8_weights(packed, scales, strict=strict)
    torch.testing.assert_close(packed_common, common, rtol=0, atol=0)


def test_prepare_mxfp4_humming_requantization_ties_and_signs():
    codes = torch.arange(16, dtype=torch.uint8).repeat(2)
    group = codes[::2] | (codes[1::2] << 4)
    packed = torch.full((1, 64, 64), 0x88, dtype=torch.uint8)
    for i in range(3):
        packed[0, 0, i * 16 : (i + 1) * 16] = group
    scales = torch.zeros(1, 64, 4, dtype=torch.uint8)
    scales[0, 0] = torch.tensor([120, 119, 132, 0], dtype=torch.uint8)
    original_weight, original_scale = packed.clone(), scales.clone()

    with pytest.raises(ValueError):
        prepare_mxfp4_w4a8(packed, scales, strict=True)
    adjusted, relative, common = prepare_mxfp4_w4a8(packed, scales)
    assert common.shape == (1, 64)
    fp4_magnitudes = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
    for group_index, divisor in enumerate((2, 4)):
        expected = []
        for code in codes.tolist():
            magnitude = fp4_magnitudes[code & 7] / divisor
            nearest = min(range(8), key=lambda i: (abs(fp4_magnitudes[i] - magnitude), -i))
            # Humming canonicalizes an existing negative zero in updated
            # groups, and preserves the sign of nonzero codes rounded to zero.
            expected.append(0 if code == 8 else nearest | (code & 8))
        quantized = torch.tensor(expected, dtype=torch.uint8)
        start = group_index * 16
        assert torch.equal(
            adjusted[0, 0, start : start + 16], quantized[::2] | (quantized[1::2] << 4)
        )
    assert torch.equal(adjusted[0, 0, 32:], packed[0, 0, 32:])
    assert torch.equal(adjusted[0, 1:], packed[0, 1:])
    restored = common[0, 0] * torch.exp2(relative[0, 0, :3].float() - 6)
    torch.testing.assert_close(
        restored, torch.exp2(torch.tensor([-6.0, -6.0, 5.0])), rtol=0, atol=0
    )
    assert torch.equal(packed, original_weight)
    assert torch.equal(scales, original_scale)


@pytest.mark.parametrize("n,k", [(64, 128), (128, 256)])
def test_prepare_w4a8_packed_operand_coordinates(n, k):
    generator = torch.Generator().manual_seed(431)
    raw = torch.randint(256, (2, n, k // 2), dtype=torch.uint8, generator=generator)
    # Force every FP4 code, including positive/negative zero, into the fixture.
    raw[:, 0, :8] = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    expert_offsets = torch.tensor([0, 243], dtype=torch.int16)
    exponents = torch.arange(n * (k // 32)).reshape(1, n, k // 32) % 12
    exponents = (exponents + expert_offsets[:, None, None]).to(torch.uint8)
    packed, relative, common = prepare_w4a8_weights(raw, exponents)
    assert packed.shape == (2, k // 64, n * 8) and packed.dtype == torch.int32
    assert relative.shape == (2, k // 32, n) and relative.dtype == torch.uint8
    assert common.shape == (2, n) and common.dtype == torch.float32
    assert all(t.device == raw.device and t.is_contiguous() for t in (packed, relative, common))
    row_bases = torch.tensor(
        [[min(min(row), 249) for row in expert] for expert in exponents.tolist()]
    )
    torch.testing.assert_close(common, torch.exp2(row_bases.float() - 122), rtol=0, atol=0)

    # Independent coordinate oracle: CUTLASS GMMA::ALayout_64x32 uses
    # shape ((4,8,4),(4,2,2)), stride ((256,1,16),(64,8,1024)).
    # Inspect decoded FP4 bits, without using the production pack transforms.
    raw_values, words = raw.tolist(), packed.tolist()
    scales, source_scales = relative.reshape(2, -1).tolist(), exponents.tolist()
    for expert in range(2):
        for k64 in range(k // 64):
            for n64 in range(n // 64):
                for thread in range(128):
                    thread_offset = (thread % 4) * 256 + (thread // 4) % 8 + (thread // 32) * 16
                    for slot in range(4):
                        word = words[expert][k64][n64 * 512 + thread * 4 + slot] & 0xFFFFFFFF
                        for value in range(8):
                            fragment_index = value % 4 + (slot % 2) * 4 + (value // 4) * 8
                            offset = thread_offset + (fragment_index % 4) * 64
                            offset += ((fragment_index // 4) % 2) * 8 + (fragment_index // 8) * 1024
                            row = n64 * 64 + offset % 64
                            column = k64 * 64 + (slot // 2) * 32 + offset // 64
                            expected = (
                                raw_values[expert][row][column // 2] >> (column % 2 * 4)
                            ) & 15
                            magnitude = (word >> (value * 4)) & 7
                            sign_bit = value % 4 * 8 + (3 if value < 4 else 7)
                            actual = magnitude | (((word >> sign_bit) & 1) << 3)
                            assert actual == expected, (expert, row, column)
        # Decode each physical byte's coordinates independently of pack permute.
        for position, actual in enumerate(scales[expert]):
            rowpair = position % 2
            slab = position // 2 % 4
            lane_group = position // 8 % 8
            warp = position // 64 % 4
            n64 = position // 256 % (n // 64)
            k128 = position // (4 * n)
            row = n64 * 64 + warp * 16 + lane_group + rowpair * 8
            group = k128 * 4 + slab
            expected = source_scales[expert][row][group] - int(row_bases[expert, row]) + 1
            assert actual == expected, (expert, row, group)
