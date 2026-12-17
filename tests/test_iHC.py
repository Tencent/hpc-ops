import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import hpc
import torch
import torch.nn.functional as F
import pytest
from utils import allclose

torch.backends.cuda.matmul.allow_tf32 = True


HC_MULT = 4
MAGNITUDE = 2.0
HC_EPS = 1e-6
NORM_EPS = 1e-5  # norm_eps: iHC gate computation
RMS_EPS = 1e-6  # rms_eps:  folded output RMSNorm (deliberately different to catch swaps)


def torch_ihc_mixes(channels, weight, norm_eps=NORM_EPS):
    flat = channels.flatten(1).float()
    inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    return F.linear(flat, weight) * inv_rms


def torch_rms_norm(mixed, rms_weight, rms_eps=RMS_EPS):
    mixed_fp32 = mixed.float()
    inv_rms = torch.rsqrt(mixed_fp32.square().mean(dim=-1, keepdim=True) + rms_eps)
    return (mixed_fp32 * inv_rms * rms_weight.float()).to(dtype=torch.bfloat16)


def torch_ihc_pre(channels, weight, hc_scale, hc_base, rms_weight=None):
    pre_mix, post_mix = torch_ihc_mixes(channels, weight, NORM_EPS).split(HC_MULT, dim=-1)
    pre_base, post_base = hc_base.split(HC_MULT)
    pre = torch.sigmoid(hc_scale[0] * pre_mix + pre_base) + HC_EPS
    post = MAGNITUDE * torch.sigmoid(hc_scale[1] * post_mix + post_base) + HC_EPS
    output = torch.sum(pre.unsqueeze(-1) * channels.float(), dim=1).to(channels.dtype)
    if rms_weight is not None:
        output = torch_rms_norm(output, rms_weight)
    return output, post


def torch_ihc_post(hidden, residual, post_gates):
    mixed = post_gates.unsqueeze(-1) * hidden.float().unsqueeze(-2) + residual.float()
    return mixed.to(hidden.dtype)


def torch_ihc_head(channels, weight, hc_scale, hc_base, rms_weight=None):
    pre = torch.sigmoid(hc_scale * torch_ihc_mixes(channels, weight) + hc_base) + HC_EPS
    output = torch.sum(pre.unsqueeze(-1) * channels.float(), dim=1)
    if rms_weight is not None:
        return torch_rms_norm(output, rms_weight)
    return output.to(channels.dtype)


def assert_ihc_close(expected, actual, *, atol, rtol):
    assert expected.shape == actual.shape
    for expected_rows, actual_rows in zip(expected.split(1024), actual.split(1024)):
        assert allclose(expected_rows, actual_rows, atol=atol, rtol=rtol)


@pytest.mark.parametrize("num_batch", [1, 7, 16, 128, 512, 4096, 16384])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre(num_batch, hidden_dim):
    args = make_pre_inputs(num_batch, hidden_dim)
    ref_y, ref_post = torch_ihc_pre(*args)
    got_y, got_post = hpc.fuse_ihc_pre(*args, NORM_EPS, HC_EPS, MAGNITUDE)

    assert_ihc_close(ref_y, got_y, atol=2e-2, rtol=1e-2)
    assert_ihc_close(ref_post, got_post, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("num_batch", [1, 7, 128, 16384])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_post(num_batch, hidden_dim):
    torch.cuda.manual_seed(13)

    x = torch.rand((num_batch, hidden_dim), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )
    residual = torch.rand((num_batch, HC_MULT, hidden_dim), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )
    H_post = torch.rand((num_batch, HC_MULT), dtype=torch.float32, device="cuda")

    ref_y = torch_ihc_post(x, residual, H_post)
    real_y = hpc.fuse_ihc_post(x, residual, H_post)

    assert_ihc_close(ref_y, real_y, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("num_batch", [1, 7, 16, 128, 512, 4096, 16384])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_head(num_batch, hidden_dim):
    args = make_head_inputs(num_batch, hidden_dim)
    ref_y = torch_ihc_head(*args)
    real_y = hpc.fuse_ihc_head(*args, NORM_EPS, HC_EPS)

    assert_ihc_close(ref_y, real_y, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("num_batch", "hidden_dim", "weight_offset", "post_gate_offset"),
    [
        (num_batch, hidden_dim, 0, 0)
        for hidden_dim in (6144, 4096, 3072)
        for num_batch in (1, 7, 128, 512, 513, 545, 16384)
    ]
    + [
        # One valid row in the last 64-row UMMA tile on SM100/103.
        (8961, 3072, 0, 0),
        (8193, 4096, 0, 0),
        (8193, 6144, 0, 0),
        (47, 3072, 0, 0),
        (48, 3072, 0, 0),
        (71, 3072, 0, 0),
        (72, 3072, 0, 0),
        (72, 3072, 4, 0),
        (148, 4096, 0, 0),
        (149, 4096, 0, 0),
        (149, 4096, 4, 0),
        (192, 4096, 0, 0),
        (256, 4096, 0, 0),
        (296, 4096, 0, 0),
        (297, 4096, 0, 0),
        (79, 6144, 0, 0),
        (80, 6144, 0, 0),
        (296, 6144, 0, 0),
        (297, 6144, 0, 0),
        (80, 6144, 4, 0),
        (296, 6144, 4, 0),
        (297, 6144, 4, 0),
        pytest.param(1, 3072, 0, 1, id="unaligned-post-gates-1-3072"),
        pytest.param(1, 4096, 0, 1, id="unaligned-post-gates-1-4096"),
        pytest.param(1, 6144, 0, 1, id="unaligned-post-gates-1-6144"),
        pytest.param(72, 3072, 0, 1, id="unaligned-post-gates-72-3072"),
        pytest.param(149, 4096, 0, 1, id="unaligned-post-gates-149-4096"),
        pytest.param(80, 6144, 0, 1, id="unaligned-post-gates-80-6144"),
    ],
)
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_fuse_ihc_post_pre(num_batch, hidden_dim, fuse_norm, weight_offset, post_gate_offset):
    torch.cuda.manual_seed(13)

    xa = torch.rand((num_batch, hidden_dim), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )
    residual = torch.rand((num_batch, HC_MULT, hidden_dim), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )
    post_gates = torch.rand(
        num_batch * HC_MULT + post_gate_offset, dtype=torch.float32, device="cuda"
    )
    post_gates = post_gates[post_gate_offset:].view(num_batch, HC_MULT)
    assert post_gates.is_contiguous()
    assert post_gates.data_ptr() % 16 == post_gate_offset * post_gates.element_size()
    weight_rows, weight_cols = 2 * HC_MULT, HC_MULT * hidden_dim
    w = torch.rand(weight_rows * weight_cols + weight_offset, dtype=torch.float32, device="cuda")
    w = w[weight_offset:].view(weight_rows, weight_cols).mul_(6e-3)
    assert w.data_ptr() % 32 == weight_offset * w.element_size()
    hc_scale = torch.rand((2,), dtype=torch.float32, device="cuda")
    hc_base = torch.rand((2 * HC_MULT,), dtype=torch.float32, device="cuda")
    rms_weight = (
        torch.rand((hidden_dim,), dtype=torch.float32, device="cuda").to(dtype=torch.bfloat16)
        if fuse_norm
        else None
    )

    ref_y = torch_ihc_post(xa, residual, post_gates)
    ref_z, ref_post = torch_ihc_pre(ref_y, w, hc_scale, hc_base, rms_weight)
    got_y, got_z, got_post = hpc.fuse_ihc_post_pre(
        xa,
        residual,
        post_gates,
        w,
        hc_scale,
        hc_base,
        NORM_EPS,
        HC_EPS,
        MAGNITUDE,
        rms_weight=rms_weight,
        rms_eps=RMS_EPS,
    )

    assert_ihc_close(ref_y, got_y, atol=2e-2, rtol=1e-2)
    assert_ihc_close(ref_z, got_z, atol=2e-2, rtol=1e-2)
    assert_ihc_close(ref_post, got_post, atol=2e-5, rtol=1e-4)


def bit_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Number of elements differing in their raw bit pattern."""
    assert a.dtype == b.dtype and a.shape == b.shape
    view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return int((a.view(view) != b.view(view)).sum().item())


def max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max ULP distance. Only meaningful for same-sign, non-NaN values."""
    view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    ia = a.view(view).to(torch.int64)
    ib = b.view(view).to(torch.int64)
    return int((ia - ib).abs().max().item())


def make_pre_inputs(num_batch, hidden_dim, seed=13):
    torch.manual_seed(seed)
    dev = "cuda"
    x = torch.rand((num_batch, HC_MULT, hidden_dim), device=dev).to(torch.bfloat16)
    w = torch.rand((2 * HC_MULT, HC_MULT * hidden_dim), dtype=torch.float32, device=dev) * 6e-3
    hc_scale = torch.rand((2,), dtype=torch.float32, device=dev)
    hc_base = torch.rand((2 * HC_MULT,), dtype=torch.float32, device=dev)
    return x, w, hc_scale, hc_base


def make_head_inputs(num_batch, hidden_dim, seed=13):
    torch.manual_seed(seed)
    dev = "cuda"
    x = torch.rand((num_batch, HC_MULT, hidden_dim), device=dev).to(torch.bfloat16)
    w = torch.rand((HC_MULT, HC_MULT * hidden_dim), dtype=torch.float32, device=dev) * 6e-3
    hc_scale = torch.rand((1,), dtype=torch.float32, device=dev)
    hc_base = torch.rand((HC_MULT,), dtype=torch.float32, device=dev)
    return x, w, hc_scale, hc_base


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_ihc_input_device():
    if torch.cuda.get_device_capability(0) != torch.cuda.get_device_capability(1):
        pytest.skip("iHC requires homogeneous devices")
    with torch.cuda.device(1):
        x, w, scale, base = make_pre_inputs(7, 3072)
        head_args = make_head_inputs(7, 3072)
        hidden, gates = hpc.fuse_ihc_pre(x, w, scale, base)
        post_args = (hidden, x, gates)
        post = hpc.fuse_ihc_post(*post_args)
        expected = hpc.fuse_ihc_post_pre(*post_args, w, scale, base)
        head = hpc.fuse_ihc_head(*head_args)

    with torch.cuda.device(0):
        torch.testing.assert_close(hpc.fuse_ihc_pre(x, w, scale, base), (hidden, gates))
        torch.testing.assert_close(hpc.fuse_ihc_post(*post_args), post)
        torch.testing.assert_close(hpc.fuse_ihc_post_pre(*post_args, w, scale, base), expected)
        torch.testing.assert_close(hpc.fuse_ihc_head(*head_args), head)
        assert torch.cuda.current_device() == 0
        with pytest.raises(RuntimeError, match="same CUDA device"):
            hpc.fuse_ihc_post(hidden, x, gates.to("cuda:0"))
        with pytest.raises(RuntimeError, match="same CUDA device"):
            hpc.fuse_ihc_pre(x, w, scale, base, rms_weight=hidden[0].to("cuda:0"))
        assert torch.cuda.current_device() == 0


@pytest.mark.parametrize("num_batch", [1, 7, 16, 128, 512, 4096])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_post_bitwise(num_batch, hidden_dim):
    torch.manual_seed(13)
    dev = "cuda"
    x = torch.rand((num_batch, hidden_dim), device=dev).to(torch.bfloat16)
    residual = torch.rand((num_batch, HC_MULT, hidden_dim), device=dev).to(torch.bfloat16)
    H_post = torch.rand((num_batch, HC_MULT), dtype=torch.float32, device=dev) + 0.5

    ref = torch_ihc_post(x, residual, H_post)
    got = hpc.fuse_ihc_post(x, residual, H_post)

    ndiff = bit_diff(ref, got)
    total = ref.numel()
    assert (
        max_ulp(ref, got) <= 1
    ), f"post exceeded 1 ULP: {ndiff}/{total} elements differ, max_ulp={max_ulp(ref, got)}"
    assert ndiff <= total * 1e-4, f"too many 1-ULP diffs: {ndiff}/{total}"


@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_gate_structure(hidden_dim):
    """x=1, w=0, scale=0 isolates the constant terms exactly."""
    dev = "cuda"
    num_batch = 8
    x = torch.ones((num_batch, HC_MULT, hidden_dim), dtype=torch.bfloat16, device=dev)
    w = torch.zeros((2 * HC_MULT, HC_MULT * hidden_dim), dtype=torch.float32, device=dev)
    hc_scale = torch.zeros((2,), dtype=torch.float32, device=dev)
    hc_base = torch.zeros((2 * HC_MULT,), dtype=torch.float32, device=dev)

    y, H_post = hpc.fuse_ihc_pre(x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE)

    assert torch.allclose(
        H_post, torch.full_like(H_post, MAGNITUDE * 0.5 + HC_EPS), atol=1e-6
    ), f"H_post structure wrong: got {H_post[0, 0].item()}"
    expected_y = HC_MULT * (0.5 + HC_EPS)
    assert (
        abs(y[0, 0].float().item() - expected_y) < 2e-2
    ), f"H_pre/eps structure wrong: y={y[0, 0].float().item()} expected {expected_y}"


@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_rsqrt_divisor(hidden_dim):
    """The rsqrt divides by hc_mult*hidden_dim, not hidden_dim (a 2x error otherwise)."""
    x, w, hc_scale, hc_base = make_pre_inputs(64, hidden_dim)
    ref_y, ref_post = torch_ihc_pre(x, w, hc_scale, hc_base)
    got_y, got_post = hpc.fuse_ihc_pre(x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE)
    torch.testing.assert_close(got_post, ref_post, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(got_y.float(), ref_y.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_post_identity(hidden_dim):
    """H_post=0 must leave the residual bit-for-bit untouched."""
    dev = "cuda"
    num_batch = 32
    torch.manual_seed(13)
    x = torch.rand((num_batch, hidden_dim), device=dev).to(torch.bfloat16)
    residual = torch.rand((num_batch, HC_MULT, hidden_dim), device=dev).to(torch.bfloat16)
    H_post = torch.zeros((num_batch, HC_MULT), dtype=torch.float32, device=dev)

    got = hpc.fuse_ihc_post(x, residual, H_post)
    assert torch.equal(got, residual), "H_post=0 must pass the residual through unchanged"


@pytest.mark.parametrize("num_batch", [7, 512])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_deterministic(num_batch, hidden_dim):
    x, w, hc_scale, hc_base = make_pre_inputs(num_batch, hidden_dim)
    first_y, first_post = hpc.fuse_ihc_pre(x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE)
    first_y, first_post = first_y.clone(), first_post.clone()
    for _ in range(5):
        y, post = hpc.fuse_ihc_pre(x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE)
        assert torch.equal(y, first_y), "pre y is not deterministic"
        assert torch.equal(post, first_post), "pre H_post is not deterministic"


@pytest.mark.parametrize("num_batch", [7, 512])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_post_deterministic(num_batch, hidden_dim):
    dev = "cuda"
    torch.manual_seed(13)
    x = torch.rand((num_batch, hidden_dim), device=dev).to(torch.bfloat16)
    residual = torch.rand((num_batch, HC_MULT, hidden_dim), device=dev).to(torch.bfloat16)
    H_post = torch.rand((num_batch, HC_MULT), dtype=torch.float32, device=dev) + 0.5
    first = hpc.fuse_ihc_post(x, residual, H_post).clone()
    for _ in range(5):
        assert torch.equal(
            hpc.fuse_ihc_post(x, residual, H_post), first
        ), "post is not deterministic"


@pytest.mark.parametrize("num_batch", [1, 7, 16, 128, 512, 4096])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_with_rms_weight(num_batch, hidden_dim):
    args = make_pre_inputs(num_batch, hidden_dim)
    rms_weight = torch.rand((hidden_dim,), dtype=torch.float32, device="cuda").bfloat16()
    ref_y, ref_post = torch_ihc_pre(*args, rms_weight=rms_weight)
    got_y, got_post = hpc.fuse_ihc_pre(
        *args, NORM_EPS, HC_EPS, MAGNITUDE, rms_weight=rms_weight, rms_eps=RMS_EPS
    )

    assert_ihc_close(ref_y, got_y, atol=2e-2, rtol=1e-2)
    assert_ihc_close(ref_post, got_post, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("num_batch", [1, 7, 16, 128, 512, 4096])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_head_with_rms_weight(num_batch, hidden_dim):
    args = make_head_inputs(num_batch, hidden_dim)
    rms_weight = torch.rand((hidden_dim,), dtype=torch.float32, device="cuda").bfloat16()
    ref_y = torch_ihc_head(*args, rms_weight=rms_weight)
    got_y = torch.ops.hpc.fuse_ihc_head(
        *args, NORM_EPS, HC_EPS, rms_weight=rms_weight, rms_eps=RMS_EPS
    )

    assert_ihc_close(ref_y, got_y, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("op", "num_batch", "hidden_dim"),
    [
        (op, num_batch, hidden_dim)
        for op in ("pre", "post_pre", "head")
        for num_batch, hidden_dim in (
            (1, 6144),
            (80, 6144),
            (297, 6144),
            (7, 4096),
            (149, 4096),
            (512, 4096),
            (1, 3072),
            (128, 3072),
        )
    ]
    + [
        pytest.param("post_pre", 8192, 6144, id="post_pre-umma-size-8192-6144"),
        pytest.param("post_pre", 8192, 4096, id="post_pre-umma-size-8192-4096"),
        pytest.param("post_pre", 8960, 3072, id="post_pre-umma-size-8960-3072"),
    ],
)
def test_fuse_ihc_cast_bfloat_for_norm(op, num_batch, hidden_dim):
    """Use exact half gates and BF16 midpoints to distinguish the two RMSNorm modes."""
    channels = torch.zeros((num_batch, HC_MULT, hidden_dim), device="cuda", dtype=torch.bfloat16)
    channels[:, 0, :] = 1.0
    channels[:, 1, ::2] = 1.0 + 2**-7
    channels[:, 1, 1::2] = 1.0 - 2**-8

    num_scales = 1 if op == "head" else 2
    num_gates = num_scales * HC_MULT
    weight = torch.zeros((num_gates, HC_MULT * hidden_dim), device="cuda", dtype=torch.float32)
    hc_scale = torch.ones(num_scales, device="cuda", dtype=torch.float32)
    hc_base = torch.zeros(num_gates, device="cuda", dtype=torch.float32)
    rms_weight = torch.ones(hidden_dim, device="cuda", dtype=torch.bfloat16)
    hc_args = (weight, hc_scale, hc_base, NORM_EPS, 0.0)

    mixed = channels[:1].float().sum(dim=1) * 0.5
    ref_fp32 = torch_rms_norm(mixed, rms_weight)
    ref_bfloat = torch_rms_norm(mixed.bfloat16(), rms_weight)
    assert not torch.equal(ref_fp32, ref_bfloat)

    if op == "post_pre":
        post_input = channels.new_zeros((num_batch, hidden_dim))
        post_gates = torch.ones((num_batch, HC_MULT), device="cuda", dtype=torch.float32)

    for cast_bfloat_for_norm, ref_y in [(False, ref_fp32), (True, ref_bfloat)]:
        norm_kwargs = dict(
            rms_weight=rms_weight, rms_eps=RMS_EPS, cast_bfloat_for_norm=cast_bfloat_for_norm
        )
        if op == "pre":
            output, _ = hpc.fuse_ihc_pre(channels, *hc_args, MAGNITUDE, **norm_kwargs)
        elif op == "post_pre":
            _, output, _ = hpc.fuse_ihc_post_pre(
                post_input, channels, post_gates, *hc_args, MAGNITUDE, **norm_kwargs
            )
        else:
            output = torch.ops.hpc.fuse_ihc_head(channels, *hc_args, **norm_kwargs)

        torch.testing.assert_close(output, ref_y.expand(num_batch, hidden_dim), atol=0, rtol=0)


@pytest.mark.parametrize("num_batch", [1, 7, 64, 512])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_splitk_force_matches_row(num_batch, hidden_dim):
    x, w, hc_scale, hc_base = make_pre_inputs(num_batch, hidden_dim)

    args = (x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE)
    row_y, row_post = torch.ops.hpc.fuse_ihc_pre(*args, splitk_mode=2)
    sk_y, sk_post = torch.ops.hpc.fuse_ihc_pre(*args, splitk_mode=1)

    torch.testing.assert_close(sk_y.float(), row_y.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(sk_post, row_post, atol=2e-5, rtol=1e-4)

    if num_batch in (1, 512):
        expected_y, expected_post = (sk_y, sk_post) if num_batch == 1 else (row_y, row_post)
        auto_y, auto_post = hpc.fuse_ihc_pre(*args)
        torch.testing.assert_close(auto_y, expected_y, atol=0, rtol=0)
        torch.testing.assert_close(auto_post, expected_post, atol=0, rtol=0)


@pytest.mark.parametrize("num_batch", [1, 7, 64, 512])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_pre_splitk_force_with_rms_weight(num_batch, hidden_dim):
    """The folded-RMSNorm split-K variant must match the row kernel too."""
    x, w, hc_scale, hc_base = make_pre_inputs(num_batch, hidden_dim)
    rms_weight = torch.rand((hidden_dim,), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )

    args = (x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE, rms_weight, RMS_EPS, True)
    row_y, row_post = torch.ops.hpc.fuse_ihc_pre(*args, splitk_mode=2)
    sk_y, sk_post = torch.ops.hpc.fuse_ihc_pre(*args, splitk_mode=1)

    torch.testing.assert_close(sk_y.float(), row_y.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(sk_post, row_post, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("num_batch", [1, 7, 64, 512])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_head_splitk_force_matches_row(num_batch, hidden_dim):
    x, w, hc_scale, hc_base = make_head_inputs(num_batch, hidden_dim)

    args = (x, w, hc_scale, hc_base, NORM_EPS, HC_EPS)
    row = torch.ops.hpc.fuse_ihc_head(*args, splitk_mode=2)
    sk = torch.ops.hpc.fuse_ihc_head(*args, splitk_mode=1)

    torch.testing.assert_close(sk.float(), row.float(), atol=2e-2, rtol=1e-2)

    if num_batch in (1, 512):
        torch.testing.assert_close(
            hpc.fuse_ihc_head(*args), sk if num_batch == 1 else row, atol=0, rtol=0
        )


@pytest.mark.parametrize("num_batch", [1, 7, 64])
@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
def test_fuse_ihc_head_splitk_force_with_rms_weight(num_batch, hidden_dim):
    x, w, hc_scale, hc_base = make_head_inputs(num_batch, hidden_dim)
    rms_weight = torch.rand((hidden_dim,), dtype=torch.float32, device="cuda").to(
        dtype=torch.bfloat16
    )

    args = (x, w, hc_scale, hc_base, NORM_EPS, HC_EPS, rms_weight, RMS_EPS)
    row = torch.ops.hpc.fuse_ihc_head(*args, splitk_mode=2)
    sk = torch.ops.hpc.fuse_ihc_head(*args, splitk_mode=1)

    torch.testing.assert_close(sk.float(), row.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("op", ["pre", "head"])
def test_fuse_ihc_splitk_invalid_mode(op):
    if op == "pre":
        fn = torch.ops.hpc.fuse_ihc_pre
        args = (*make_pre_inputs(1, 4096), NORM_EPS, HC_EPS, MAGNITUDE)
    else:
        fn = torch.ops.hpc.fuse_ihc_head
        args = (*make_head_inputs(1, 4096), NORM_EPS, HC_EPS)
    with pytest.raises(RuntimeError, match="splitk_mode must be"):
        fn(*args, splitk_mode=3)


@pytest.mark.parametrize("hidden_dim", [6144, 4096, 3072])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_fuse_ihc_empty_batch(hidden_dim, fuse_norm):
    residual, weights, hc_scale, hc_base = make_pre_inputs(0, hidden_dim)
    xa = residual.new_empty((0, hidden_dim))
    h_post = hc_scale.new_empty((0, HC_MULT))
    rms_weight = residual.new_ones((hidden_dim,)) if fuse_norm else None
    norm_kwargs = dict(rms_weight=rms_weight, rms_eps=RMS_EPS)

    pre = hpc.fuse_ihc_pre(
        residual, weights, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE, **norm_kwargs
    )
    torch.testing.assert_close(pre, (xa, h_post))
    torch.testing.assert_close(hpc.fuse_ihc_post(xa, residual, h_post), residual)

    post_pre = hpc.fuse_ihc_post_pre(
        xa, residual, h_post, weights, hc_scale, hc_base, NORM_EPS, HC_EPS, MAGNITUDE, **norm_kwargs
    )
    torch.testing.assert_close(post_pre, (residual, xa, h_post))

    head = torch.ops.hpc.fuse_ihc_head(
        *make_head_inputs(0, hidden_dim), NORM_EPS, HC_EPS, **norm_kwargs
    )
    torch.testing.assert_close(head, xa)
    torch.cuda.synchronize()
