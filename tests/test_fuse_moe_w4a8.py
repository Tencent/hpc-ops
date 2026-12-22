# Copyright (C) 2026 Tencent.

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import hpc
import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from hpc.fuse_moe import fuse_moe_w4a8
from hpc.w4a8 import prepare_w4a8_weights

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="The native W4A8 MoE is implemented only for SM90",
)


@pytest.fixture(scope="module")
def moe_case():
    """Keep two independent raw MXFP4 sets, without a Humming dependency."""
    generator = torch.Generator(device="cuda").manual_seed(1701)
    raw, prepared = {}, []
    for name, n, k in (("w13", 1024, 2048), ("w2", 2048, 512)):
        weight = torch.randint(
            0,
            256,
            (256, n, k // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=generator,
        )
        scale = torch.randint(
            120,
            123,
            (256, n, k // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=generator,
        )
        raw[name] = weight, scale
        prepared.extend(prepare_w4a8_weights(weight, scale))
    source = torch.randn(4096, 2048, device="cuda", generator=generator).bfloat16()
    experts = torch.tensor([0, 1, 17, 31, 63, 127, 192, 255], device="cuda", dtype=torch.int32)
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False

    def get(m=4, top_k=8, zero=False):
        x = source[:m].clone()
        if zero:
            x.zero_()
        positions = torch.arange(m, device="cuda")[:, None] + torch.arange(top_k, device="cuda")
        ids = experts[positions % 8].contiguous()
        weights = (positions.float() % 13 * 0.1).softmax(-1).contiguous()
        return (x, *prepared, ids, weights), raw

    yield get
    torch.backends.cuda.matmul.allow_tf32 = original_tf32


def _quant_dequant(values):
    groups = values.float().reshape(values.shape[0], -1, 128)
    scale = (groups.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30)
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).reshape(values.shape)


def _decode_expert(raw, expert):
    packed, scales = raw
    data = packed[expert].int()
    codes = torch.stack((data & 15, data >> 4), dim=-1).reshape(data.shape[0], -1)
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    return lut[codes] * torch.exp2(scales[expert].float() - 127).repeat_interleave(32, -1)


def _reference(arguments, raw, *, swiglu_limit=None, expert_lookup=None):
    x, *_, ids, weights = arguments
    m, top_k = ids.shape
    intermediate = raw["w13"][0].size(1) // 2
    flat_ids = ids.flatten()
    active = [
        (expert, expert if expert_lookup is None else expert_lookup[expert])
        for expert in flat_ids.unique().cpu().tolist()
    ]
    qx = _quant_dequant(x)
    gate_up = torch.empty(m * top_k, 2 * intermediate, device=x.device, dtype=torch.bfloat16)
    for expert, raw_index in active:
        slots = torch.where(flat_ids == expert)[0]
        gate_up[slots] = (qx[slots // top_k] @ _decode_expert(raw["w13"], raw_index).T).bfloat16()
    gate, up = gate_up.float().chunk(2, dim=-1)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    middle = (F.silu(gate) * up).bfloat16()
    qm = _quant_dequant(middle)
    down = torch.empty(m * top_k, x.size(1), device=x.device, dtype=torch.bfloat16)
    for expert, raw_index in active:
        slots = torch.where(flat_ids == expert)[0]
        down[slots] = (qm[slots] @ _decode_expert(raw["w2"], raw_index).T).bfloat16()
    return (down.reshape(m, top_k, x.size(1)).float() * weights[..., None]).sum(1).bfloat16()


def _assert_reference(actual, reference):
    assert actual.shape == reference.shape and actual.dtype == torch.bfloat16
    assert bool(torch.isfinite(actual).all())
    error = (actual.float() - reference.float()).norm()
    assert float(error / reference.float().norm().clamp_min(1e-30)) < 0.035


@requires_sm90
@pytest.mark.parametrize(
    "m,top_k",
    [
        (1, 1),
        (1, 8),
        (4, 8),
        (16, 8),
        (17, 2),
        (129, 8),
        (1024, 8),
        (2048, 8),
        pytest.param(512, 8, id="before-w2-tma"),
        pytest.param(513, 8, id="first-w2-tma"),
        (4096, 8),
    ],
)
def test_w4a8_moe_original_mxfp4_reference(moe_case, m, top_k):
    arguments, raw = moe_case(m, top_k)
    reference = _reference(arguments, raw)
    output = torch.full_like(reference, float("nan"))
    actual = hpc.fuse_moe_w4a8(*arguments, output=output)
    assert actual.data_ptr() == output.data_ptr()
    _assert_reference(actual, reference)


@requires_sm90
def test_w4a8_moe_default_allocation_and_zero_input(moe_case):
    arguments, _ = moe_case(4, 8, zero=True)
    actual = hpc.fuse_moe_w4a8(*arguments)
    assert actual.shape == (4, 2048) and actual.dtype == torch.bfloat16
    assert torch.equal(actual, torch.zeros_like(actual))


@requires_sm90
def test_w4a8_moe_full_relative_exponent_range(moe_case):
    arguments, raw = moe_case(1, 1)
    extreme, prepared = {}, []
    for name in ("w13", "w2"):
        weight, scales = raw[name]
        scales = scales.clone()
        scales[0].copy_(
            (torch.arange(scales[0].numel(), device=scales.device) % 12 + 120).reshape_as(scales[0])
        )
        extreme[name] = (weight, scales)
        prepared.extend(prepare_w4a8_weights(weight, scales))
    inputs = (arguments[0], *prepared, torch.zeros_like(arguments[-2]), arguments[-1])
    _assert_reference(hpc.fuse_moe_w4a8(*inputs), _reference(inputs, extreme))


@requires_sm90
@pytest.mark.parametrize("m", [1, 8, 11, 16, 64, 128, 129, 256, 1024])
def test_w4a8_moe_graph_updates_routes_and_reuses_output(moe_case, m):
    arguments, raw = moe_case(m, 8)
    x, *_, ids, weights = arguments
    output = torch.empty_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            hpc.fuse_moe_w4a8(*arguments, output=output)
    torch.cuda.current_stream().wait_stream(stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = hpc.fuse_moe_w4a8(*arguments, output=output)
    assert actual.data_ptr() == output.data_ptr()
    distributed = (torch.arange(ids.numel(), device=ids.device).reshape_as(ids) % 256).int()
    concentrated = (
        torch.tensor([255, 255, 17, 0, 17, 1, 1, 255], device=ids.device, dtype=torch.int32)
        if m == 1
        else torch.arange(8, device=ids.device, dtype=torch.int32)
    ).expand_as(ids)
    routes = [distributed, concentrated] * 2
    if m == 11:
        # Changing the active expert count on replay exercises both W13 tail tile widths.
        partial = distributed.remainder(64)
        routes = [distributed, partial, concentrated, partial]
    if m == 1024:
        skewed = distributed.clone()
        donors = (skewed.flatten() >= 128).nonzero().flatten()[:162]
        skewed.flatten()[donors] = torch.arange(18, device=ids.device, dtype=ids.dtype).repeat(9)
        # Uneven expert populations exercise partial M tiles and task-map changes.
        routes = [distributed, concentrated, skewed, concentrated, skewed]
    for route in routes:
        # Change expert histograms and source values inside the captured shapes.
        # Cover repeated slots for M=1 and stale counters/workspaces for large M.
        ids.copy_(route)
        weights.copy_(weights.roll(1, -1))
        x.copy_(x.roll(1, -1))
        reference = _reference(arguments, raw)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _assert_reference(actual, reference)


def _make_shape_case(num_experts, hidden, intermediate, top_k):
    # Exercise both ends of the expert ID space. Pack only the experts selected by
    # the tests so preparation does not allocate temporaries for all 512 experts.
    selected = sorted(set(range(top_k)) | set(range(num_experts - top_k, num_experts)))
    active = torch.tensor(selected, device="cuda", dtype=torch.int64)
    expert_lookup = {expert: index for index, expert in enumerate(selected)}
    generator = torch.Generator(device="cuda").manual_seed(2029)
    raw, prepared = {}, []
    for name, n, k in (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
        weight = torch.randint(
            0,
            256,
            (len(selected), n, k // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=generator,
        )
        scale = torch.randint(
            120,
            123,
            (len(selected), n, k // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=generator,
        )
        # Different channel scales expose wrong row indices in the GEMM
        # epilogue. A few channels cross the 11-step expert-wide window
        # while each individual row still fits without requantization.
        scale[:, 1::7, :] += 2
        scale[:, [0, n // 2 + 7, n - 1], :] -= 13
        raw[name] = weight, scale
        packed, relative, common = prepare_w4a8_weights(weight, scale, strict=True)
        assert common.shape == (len(selected), n)
        for tensor, inactive_value in ((packed, 0), (relative, 1), (common, 1)):
            full = tensor.new_full((num_experts, *tensor.shape[1:]), inactive_value)
            full.index_copy_(0, active, tensor)
            prepared.append(full)

    def get(m):
        x = (8 * torch.randn(m, hidden, device="cuda", generator=generator)).bfloat16()
        ids = active[-top_k:].int().expand(m, -1).contiguous()
        weights = torch.randn(m, top_k, device="cuda", generator=generator).softmax(-1)
        return x, *prepared, ids, weights

    return get, raw, expert_lookup


@pytest.fixture(scope="module")
def hy4_moe_case():
    case = _make_shape_case(512, 1536, 1536, 16)
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield case
    torch.backends.cuda.matmul.allow_tf32 = original_tf32


@requires_sm90
@pytest.mark.parametrize(
    "m",
    [
        pytest.param(1, id="unfused"),
        pytest.param(6, id="fused"),
        pytest.param(16, id="paired-down"),
        pytest.param(32, id="m8-tile-limit"),
        pytest.param(33, id="first-m16-tile"),
        pytest.param(257, id="m40-tile"),
    ],
)
def test_w4a8_hy4_clamped_moe(hy4_moe_case, m):
    get, raw, expert_lookup = hy4_moe_case
    arguments = get(m)
    reference = _reference(arguments, raw, swiglu_limit=10.0, expert_lookup=expert_lookup)
    _assert_reference(hpc.fuse_moe_w4a8(*arguments, swiglu_limit=10.0), reference)
    # A missed clamp must exceed the numerical tolerance by a wide margin.
    unclamped = _reference(arguments, raw, expert_lookup=expert_lookup)
    assert (unclamped.float() - reference.float()).norm() > 0.25 * unclamped.float().norm()


@requires_sm90
def test_w4a8_hy4_clamped_top4(hy4_moe_case):
    get, raw, expert_lookup = hy4_moe_case
    full = get(24)
    ids = full[-2][:, :4].contiguous()
    weights = full[-1][:, :4].contiguous()
    weights = weights / weights.sum(-1, keepdim=True)
    arguments = (*full[:-2], ids, weights)
    reference = _reference(arguments, raw, swiglu_limit=10.0, expert_lookup=expert_lookup)
    _assert_reference(hpc.fuse_moe_w4a8(*arguments, swiglu_limit=10.0), reference)


@requires_sm90
@pytest.mark.parametrize(
    "m",
    [
        pytest.param(256, id="before-tma"),
        pytest.param(257, id="at-tma-threshold"),
        pytest.param(2049, id="tma-partial-tile"),
    ],
)
def test_w4a8_hy4_tma_boundary(hy4_moe_case, m):
    get, raw, expert_lookup = hy4_moe_case
    arguments = get(m)
    reference = _reference(arguments, raw, swiglu_limit=10.0, expert_lookup=expert_lookup)
    _assert_reference(hpc.fuse_moe_w4a8(*arguments, swiglu_limit=10.0), reference)


@requires_sm90
@pytest.mark.parametrize(
    "m",
    [
        pytest.param(6, id="standalone-quant"),
        pytest.param(16, id="paired-down"),
        pytest.param(32, id="m8-tile-limit"),
        pytest.param(64, id="m16-tile"),
        pytest.param(129, id="cp-async"),
        pytest.param(257, id="first-m40-tma"),
        pytest.param(2048, id="tma"),
    ],
)
def test_w4a8_hy4_clamped_graph_updates_high_expert_routes(hy4_moe_case, m):
    get, raw, expert_lookup = hy4_moe_case
    arguments = get(m)
    x, *_, ids, weights = arguments
    output = torch.empty_like(x)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        hpc.fuse_moe_w4a8(*arguments, output=output, swiglu_limit=10.0)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        actual = hpc.fuse_moe_w4a8(*arguments, output=output, swiglu_limit=10.0)
    assert actual.data_ptr() == output.data_ptr()

    high = ids.clone()
    mixed = high.clone()
    mixed[::3].sub_(496)
    # The last expert gets a single row at the end of the grouped activation buffer.
    single_row_tail = high.clone()
    single_row_tail[:-1, -1] = 0
    routes = [mixed, high, single_row_tail, mixed]
    if m <= 64 or m == 257:
        masked = mixed.clone()
        masked[::2, 1::2] = -1
        routes.extend((masked, torch.full_like(masked, -1), mixed))

    for route in routes:
        ids.copy_(route)
        x.copy_(x.roll(1, -1))
        weights.copy_(weights.roll(1, -1))
        invalid = route < 0
        reference_arguments = (
            *arguments[:-2],
            route.masked_fill(invalid, 0),
            weights.masked_fill(invalid, 0),
        )
        reference = _reference(
            reference_arguments, raw, swiglu_limit=10.0, expert_lookup=expert_lookup
        )
        eager = hpc.fuse_moe_w4a8(*arguments, swiglu_limit=10.0)
        output.fill_(float("nan"))
        graph.replay()
        _assert_reference(actual, reference)
        assert torch.equal(actual, eager)


@requires_sm90
@pytest.mark.parametrize("projection", ["w13", "w2"])
def test_w4a8_within_row_humming_rounding_matches_bf16(projection):
    width = 256
    x = torch.zeros((1, width), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    w13 = x.new_zeros((1, 2 * width, width // 2), dtype=torch.uint8)
    w2 = x.new_zeros((1, width, width // 2), dtype=torch.uint8)
    s13 = x.new_full((1, 2 * width, width // 32), 127, dtype=torch.uint8)
    s2 = x.new_full((1, width, width // 32), 127, dtype=torch.uint8)
    ids = x.new_zeros((1, 1), dtype=torch.int32)
    weights = x.new_ones((1, 1), dtype=torch.float32)
    w13[0, 0, 0] = w13[0, width, 0] = w2[0, 0, 0] = 2  # E2M1 +1.
    gate = F.silu(x.new_tensor(1.0, dtype=torch.float32)).bfloat16()
    if projection == "w13":
        x[0, 32] = 2.0**-13
        w13[0, 0, 16] = 2
        s13[0, 0, 1] = 140
        expected_value = F.silu(x.new_tensor(3.0, dtype=torch.float32)).bfloat16()
    else:
        # W13 emits gate and gate*2^-13 into different K32 groups of W2.
        x[0, 1] = 2.0**-13
        w13[0, 32, 0], w13[0, width + 32, 0] = 2, 0x20
        w2[0, 0, 16] = 2
        s2[0, 0, 1] = 140
        expected_value = (gate.float() * 3).bfloat16()

    raw = {"w13": (w13, s13), "w2": (w2, s2)}
    prepared = {name: prepare_w4a8_weights(*tensors) for name, tensors in raw.items()}
    for name, (_, scales, common) in prepared.items():
        assert scales.ndim == 3
        assert common.shape == (1, raw[name][0].size(1))

    # The floor rises from 127 to 129. E2M1 +0.25 is a tie at the new
    # scale, and Humming rounds to +0.5, doubling the low-group weight.
    expected = torch.zeros_like(x)
    expected[0, 0] = expected_value
    assert torch.equal(
        hpc.fuse_moe_w4a8(x, *prepared["w13"], *prepared["w2"], ids, weights), expected
    )


@requires_sm90
def test_w4a8_moe_rejects_invalid_clamp(moe_case):
    arguments, _ = moe_case(1, 8)
    with pytest.raises(RuntimeError, match="swiglu_limit"):
        hpc.fuse_moe_w4a8(*arguments, swiglu_limit=float("nan"))


@requires_sm90
@pytest.mark.parametrize(
    "num_experts,hidden,intermediate,top_k,m",
    [
        (64, 3072, 768, 8, 3),
        (1, 256, 256, 1, 3),
        pytest.param(63, 512, 2048, 3, 171, id="odd-experts-and-top-k"),
        pytest.param(1, 256, 256, 1, 4097, id="short-k-large-m"),
        pytest.param(17, 1536, 512, 8, 513, id="w2-tma-i512"),
        pytest.param(17, 2048, 1536, 8, 513, id="w2-tma-i1536"),
    ],
)
def test_w4a8_moe_other_shapes(num_experts, hidden, intermediate, top_k, m):
    get, raw, expert_lookup = _make_shape_case(num_experts, hidden, intermediate, top_k)
    arguments = get(m)
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        reference = _reference(arguments, raw, expert_lookup=expert_lookup)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32
    _assert_reference(hpc.fuse_moe_w4a8(*arguments), reference)

    if num_experts == 1:
        x, *prepared, ids, weights = arguments
        with pytest.raises(RuntimeError):
            hpc.fuse_moe_w4a8(x, *prepared, ids.repeat(1, 2), weights.repeat(1, 2))


@requires_sm90
def test_w4a8_moe_empty_and_fake_outputs(moe_case, hy4_moe_case):
    original, _ = moe_case(1, 8)
    get_hy4, _, _ = hy4_moe_case
    for arguments, limit in ((original, None), (get_hy4(1), 10.0)):
        x, *prepared, ids, weights = arguments
        actual = hpc.fuse_moe_w4a8(x[:0], *prepared, ids[:0], weights[:0], swiglu_limit=limit)
        assert actual.shape == (0, x.size(1)) and actual.device == x.device
        with FakeTensorMode() as mode:
            fake = tuple(mode.from_tensor(tensor) for tensor in arguments)
            actual = hpc.fuse_moe_w4a8(*fake, swiglu_limit=limit)
            assert actual.shape == x.shape and actual.dtype == torch.bfloat16
            assert actual.device == fake[0].device
            output = torch.empty_like(actual)
            assert hpc.fuse_moe_w4a8(*fake, output=output, swiglu_limit=limit) is output


@requires_sm90
def test_w4a8_moe_torch_compile(moe_case):
    arguments, _ = moe_case(1, 8)
    expected = fuse_moe_w4a8(*arguments, swiglu_limit=10.0)
    compiled = torch.compile(fuse_moe_w4a8, backend="aot_eager", fullgraph=True)

    actual = compiled(*arguments, swiglu_limit=10.0)
    assert torch.equal(actual, expected)

    output = torch.full_like(expected, float("nan"))
    actual = compiled(*arguments, output=output, swiglu_limit=10.0)
    assert actual is output
    assert torch.equal(actual, expected)


@requires_sm90
@pytest.mark.parametrize(
    "experts,hidden,intermediate,message",
    [
        pytest.param(0, 256, 256, r"number of experts must be in \[1,512\]", id="no-experts"),
        pytest.param(
            513, 256, 256, r"number of experts must be in \[1,512\]", id="too-many-experts"
        ),
        pytest.param(
            1, 128, 256, "H and I must be positive multiples of 256", id="unaligned-hidden"
        ),
        pytest.param(
            1, 256, 128, "H and I must be positive multiples of 256", id="unaligned-intermediate"
        ),
    ],
)
def test_w4a8_moe_rejects_unsupported_shape(experts, hidden, intermediate, message):
    x = torch.empty((1, hidden), device="cuda", dtype=torch.bfloat16)
    w13 = x.new_empty((experts, hidden // 64, 16 * intermediate), dtype=torch.int32)
    s13 = x.new_empty((experts, hidden // 32, 2 * intermediate), dtype=torch.uint8)
    w2 = x.new_empty((experts, intermediate // 64, 8 * hidden), dtype=torch.int32)
    s2 = x.new_empty((experts, intermediate // 32, hidden), dtype=torch.uint8)
    common13 = x.new_empty((experts, 2 * intermediate), dtype=torch.float32)
    common2 = x.new_empty((experts, hidden), dtype=torch.float32)
    ids = x.new_zeros((1, 1), dtype=torch.int32)
    weights = x.new_ones((1, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match=message):
        hpc.fuse_moe_w4a8(x, w13, s13, common13, w2, s2, common2, ids, weights)


@requires_sm90
@pytest.mark.parametrize(
    "invalid", ["input_dtype", "weight_dtype", "scale_shape", "expert_scale", "ids", "weights"]
)
def test_w4a8_moe_rejects_invalid_metadata(moe_case, invalid):
    arguments, _ = moe_case(4, 8)
    arguments = list(arguments)
    if invalid == "input_dtype":
        arguments[0] = arguments[0].float()
    elif invalid == "weight_dtype":
        arguments[1] = arguments[1].view(torch.uint8)
    elif invalid == "scale_shape":
        arguments[3] = arguments[3][:-1]
    elif invalid == "expert_scale":
        arguments[6] = arguments[6][:, 0].contiguous()
    elif invalid == "ids":
        arguments[7] = arguments[7].long()
    else:
        arguments[8] = arguments[8].double()
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_w4a8(*arguments)


@requires_sm90
@pytest.mark.parametrize("top_k", [0, 17])
def test_w4a8_moe_rejects_topk_shape(moe_case, top_k):
    arguments, _ = moe_case(4, 8)
    arguments = list(arguments)
    arguments[7] = torch.zeros(4, top_k, dtype=torch.int32, device="cuda")
    arguments[8] = torch.ones(4, top_k, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_w4a8(*arguments)


@requires_sm90
def test_w4a8_moe_rejects_alignment_overlap_and_output(moe_case):
    arguments, _ = moe_case(4, 8)
    x = arguments[0]
    storage = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)
    unaligned = storage[1:].reshape_as(x)
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_w4a8(unaligned, *arguments[1:])
    for output in (x, unaligned, torch.empty_like(x, dtype=torch.float32)):
        with pytest.raises(RuntimeError):
            hpc.fuse_moe_w4a8(*arguments, output=output)
    cpu_ids = (*arguments[:7], arguments[7].cpu(), arguments[8])
    with pytest.raises(RuntimeError):
        hpc.fuse_moe_w4a8(*cpu_ids)
