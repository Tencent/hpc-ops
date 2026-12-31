# Copyright (C) 2026 Tencent.

import torch
from torch import Tensor
from typing import Tuple


def count_and_gather(
    x: Tensor,
    topk_ids: Tensor,
    num_expert: int,
    rank_ep: int,
    intermediate_size: int,
    num_seq_per_group_avg: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Sorts and aggregates token based on expert assignments for MoE layers.

    This function organizes input token according to their assigned expert IDs
    after top-k expert selection, grouping token by expert for efficient
    parallel computation in mixture-of-experts architectures.

    Args:
        x: Input token features tensor
            Shape: [num_seq, hidden_size]
            Dtype: fp8
        topk_ids: Expert assignment indices for each token
            Shape: [num_seq, num_topk]
            Dtype: int32
        num_expert: Number of experts available on the current device
            Shape: scalar
            DType: int
        rank_ep: Current device rank in expert parallelism
            Shape: scalar
            DType: int

    Returns:
        Tuple containing eight tensors:
        - output: Sorted token features grouped by expert
            Shape: [num_seq * num_topk, hidden_size]
            Dtype: fp8
        - output_for_group_gemm: allocate output for group gemm
            Shape: [num_seq * num_topk, intermediate_size]
            Dtype: bfloat16
        - topk_pos: Position indices mapping each expert output back to original sequence
            Shape: [num_seq * num_topk]
            Dtype: int32
        - seqlens: Number of token assigned to each expert
            Shape: [num_expert]
            Dtype: int32
        - cu_seqlens: Cumulative token counts for expert indexing
            Shape: [num_expert + 1]
            Dtype: int32
        - tiles: Number of tiles assigned to each expert
            Shape: [num_expert]
            Dtype: int32
        - cu_tiles: Cumulative tiles counts for expert indexing
            Shape: [num_expert + 1]
            Dtype: int32
        - tmas: Describe the tma info of output
            Shape: [num_expert * 2 * 128]
            Dtype: int8

    Raises:
        RuntimeError: If input tensors have incompatible shapes or types,
            if expert assignments exceed available expert count,
            or if buffer sizes are insufficient for output tensors.

    Note:
        - This function is designed for expert-parallel distributed training
        - All input and output tensors must reside on the same device
        - The function modifies the output buffers in-place when provided
        - Expert assignments in topk_ids should be in range [0, num_expert-1]
    """
    return torch.ops.hpc.count_and_gather(
        x, topk_ids, num_expert, rank_ep, intermediate_size, num_seq_per_group_avg
    )


def reduce(
    x: Tensor,
    topk_pos: Tensor,
    topk_scale: Tensor,
    shared_output: Tensor = None,
) -> Tensor:
    """reduce token based on expert assignments for MoE layers.

    This kernel implements the reduction (scatter-add) operation in the final stage
    of Mixture of Experts (MoE) computation. It aggregates the weighted contributions
    from selected experts back to the original sequence positions.

    Args:
        x: Input token features tensor from expert processing
            Shape: [total_num_seq, hidden_size]
            Dtype: bfloat16
        topk_pos: Position indices mapping each expert output back to original sequence
            Shape: [num_seq, num_topk]
            Dtype: int32
        topk_scale: Scaling factors for expert outputs (typically gating scores)
            Shape: [num_seq, num_topk]
            Dtype: float32
        shared_output: output for shared experts, default is None
            Shape: [num_seq, hidden_size]
            Dtype: bfloat16

    Returns:
        Tensor: Reduced output tensor containing aggregated expert contributions
            Shape: [num_seq, hidden_size]
            Dtype: bfloat16

    Raises:
        RuntimeError: If tensor shapes are incompatible or CUDA kernel execution fails.
        ValueError: If input tensors are on different devices or have unsupported dtypes.

    Note:
        - This is a performance-critical kernel optimized for MoE workloads
        - The operation is equivalent to a weighted scatter-add operation
        - Input tensors must be contiguous and on the same device
        - For best performance, hidden_size should be a multiple of 32
        - topk_pos values must be in range [0, total_num_seq-1]
    """
    return torch.ops.hpc.reduce(x, topk_pos, topk_scale, shared_output)


_CP_ASYNC_N_TP_MAX = 512


def fuse_moe(
    x: Tensor,
    gate_up_weight: Tensor,
    down_weight: Tensor,
    gate_up_scale: Tensor,
    down_scale: Tensor,
    act_and_mul_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    rank_ep: int,
    num_expert_total: int,
    use_bf16_mul: bool = True,
    shared_output: Tensor = None,
    output: Tensor = None,
) -> Tensor:
    """Run per-tensor FP8 FusedMoE."""
    return torch.ops.hpc.fuse_moe(
        x,
        gate_up_weight,
        down_weight,
        gate_up_scale,
        down_scale,
        act_and_mul_scale,
        topk_ids,
        topk_scale,
        shared_output,
        rank_ep,
        num_expert_total,
        use_bf16_mul,
        output,
    )


def fuse_moe_pertensor_fp8(
    x: Tensor,
    gate_up_weight: Tensor,
    down_weight: Tensor,
    gate_up_scale: Tensor,
    down_scale: Tensor,
    act_and_mul_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    rank_ep: int,
    num_expert_total: int,
    use_bf16_mul: bool = True,
    shared_output: Tensor = None,
) -> Tensor:
    """Run per-tensor FP8 FusedMoE."""

    return torch.ops.hpc.fuse_moe_pertensor_fp8(
        x,
        gate_up_weight,
        down_weight,
        gate_up_scale,
        down_scale,
        act_and_mul_scale,
        topk_ids,
        topk_scale,
        shared_output,
        rank_ep,
        num_expert_total,
        use_bf16_mul,
        None,
    )


def fuse_moe_blockwise_fp8(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    rank_ep: int,
    num_expert_total: int,
    shared_output: Tensor = None,
) -> Tensor:
    """Run blockwise FP8 FusedMoE."""
    return torch.ops.hpc.fuse_moe_blockwise_fp8(
        x,
        x_scale,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        topk_ids,
        topk_scale,
        shared_output,
        rank_ep,
        num_expert_total,
        None,
    )


def fuse_moe_blockwise(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    rank_ep: int,
    num_expert_total: int,
    shared_output: Tensor = None,
    output: Tensor = None,
) -> Tensor:
    """Run blockwise FP8 FusedMoE."""
    return torch.ops.hpc.fuse_moe_blockwise(
        x,
        x_scale,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        topk_ids,
        topk_scale,
        shared_output,
        rank_ep,
        num_expert_total,
        output,
    )


def pack_mxfp4_moe_weights(
    gate_up_weight: Tensor,
    gate_up_scale: Tensor,
    down_weight: Tensor,
    down_scale: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Prepare packed MXFP4 experts once at load time for fuse_moe_mxfp8.

    Inputs are row-major uint8 tensors. Weights contain two E2M1 values per
    byte, low nibble first. Scale bytes are UE8M0, one per 32 values.
    For E experts, hidden H and local intermediate I, pass [E, 2*I, H/2]
    in [gate; up] order, [E, 2*I, H/32], [E, H, I/2] and [E, H, I/32].
    H must be a multiple of 128 and I a multiple of 32.

    Returns the four weight arguments in operator order. Each half is padded
    independently to a multiple of 64 before gate/up interleaving. For I=288
    this stores 640 gate/up rows and 320 down columns per expert. When the
    padded width is not a multiple of 128, down weights pair rows r and r+64
    within each 128-row tile. Down scales stay in logical row order.
    """
    for t in (gate_up_weight, gate_up_scale, down_weight, down_scale):
        if t.dtype != torch.uint8 or t.ndim != 3 or t.device != down_weight.device:
            raise ValueError("expected 3D uint8 tensors on one device")
    e, h, packed_k = down_weight.shape
    inter = 2 * packed_k
    if min(e, h, inter) == 0 or h % 128 or inter % 32:
        raise ValueError(
            "expected positive dimensions, hidden % 128 == 0 and intermediate % 32 == 0"
        )
    if gate_up_weight.shape != (e, 2 * inter, h // 2):
        raise ValueError("gate_up_weight must have shape [E, 2*I, H/2]")
    if gate_up_scale.shape != (e, 2 * inter, h // 32) or down_scale.shape != (e, h, inter // 32):
        raise ValueError("expected one scale per 32 weight elements")

    width = (inter + 63) // 64 * 64

    def interleave(t, fill):
        # Write directly into [gate16, up16, ...] so no padded dense copy is needed.
        out = t.new_full((e, width // 16, 2, 16, t.size(2)), fill)
        out[:, : inter // 16].copy_(t.reshape(e, 2, inter // 16, 16, -1).transpose(1, 2))
        return out.view(e, 2 * width, -1)

    def swizzle(t):
        # layout_128x4 stores complete 512-byte blocks, including a short final K tile.
        rows, cols = t.shape[1:]
        if cols % 4:
            t = torch.nn.functional.pad(t, (0, 4 - cols % 4), value=127)
        return (
            t.reshape(e, rows // 128, 4, 32, -1, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .view(e, rows, -1)
        )

    if width % 128:
        # TMA needs both the inner extent and the start of each load aligned
        # to 128 FP4 values. Put the two 64-value tails in one aligned tile.
        pairs = down_weight.new_zeros((e, h // 128, 64, 2, width // 2))
        rows = down_weight.reshape(e, h // 128, 2, 64, packed_k)
        full = width // 2 - 32  # bytes before the last 64 FP4 values
        pairs[..., 0, :packed_k].copy_(rows[:, :, 0])
        pairs[..., 1, : packed_k - full].copy_(rows[:, :, 1, :, full:])
        pairs[..., 1, 32:].copy_(rows[:, :, 1, :, :full])
        down_weight = pairs.view(e, h // 2, width)
    elif width != inter:
        down_weight = torch.nn.functional.pad(down_weight, (0, (width - inter) // 2))
    return (
        interleave(gate_up_weight, 0),
        swizzle(interleave(gate_up_scale, 127)),
        down_weight.contiguous(),
        swizzle(down_scale),
    )


def fuse_moe_mxfp8(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    rank_ep: int,
    num_expert_total: int,
    limit: float = float("inf"),
    shared_output: Tensor = None,
    output: Tensor = None,
) -> Tensor:
    """MXFP8 fused MoE forward (weights may be mxfp8 or mxfp4), sm120.

    Args:
        x: Input activation, fp8_e4m3, [num_seq, hidden]
        x_scale: Per-32K UE8M0 scale, uint8, [num_seq, hidden//32]
        gate_up_weight: Either fp8_e4m3 [num_expert_local, 2 * intermediate, hidden] (mxfp8) or
            uint8 packed e2m1 [num_expert_local, 2 * intermediate, hidden//2] (mxfp4, two values
            per byte, the even index in the low 4 bits). Precision is detected from the dtype.
            Rows are interleaved 16 at a time (gate16, up16, ...).
        gate_up_weight_scale: uint8 UE8M0 in flashinfer ``layout_128x4`` of
            [num_expert_local, 2 * intermediate, hidden//32], interleaved like the weight.
        down_weight: fp8_e4m3 [num_expert_local, hidden, intermediate] (mxfp8) or uint8 packed
            e2m1 [num_expert_local, hidden, intermediate//2] (mxfp4). For mxfp4 with
            intermediate % 128 == 64, pass the paired [num_expert_local, hidden//2, intermediate]
            tensor returned by ``pack_mxfp4_moe_weights``. Must share precision with gate_up_weight.
        down_weight_scale: uint8 UE8M0 in ``layout_128x4`` of
            [num_expert_local, hidden, intermediate//32], padding the scale
            columns to a multiple of four before swizzling.
        topk_ids: int32, [num_seq, num_topk], GLOBAL expert ids (out-of-rank ids are filtered)
        topk_scale: float32, [num_seq, num_topk]
        rank_ep: int -- this rank within the EP group
        num_expert_total: int -- total experts across all EP ranks
        limit: SwiGLU clamp bound: gate is clamped above at ``limit``, up to [-limit, limit].
            ``inf`` (or <= 0) keeps the unclamped SwiGLU.
        shared_output: optional bf16, [num_seq, hidden], added to the result (only read).
        output: optional bf16, [num_seq, hidden], written and returned.

    Returns:
        bf16 tensor [num_seq, hidden]

    Note:
        hidden must be a multiple of 128. The intermediate width must be a multiple of
        64 for mxfp4 or 128 for mxfp8. See ``pack_mxfp4_moe_weights`` for load-time packing.
        x must be 16B aligned, num_expert_local at most 512, and mxfp4 weights 32B aligned.
        The top-k reduce is fused into the down
        epilogue as a bf16 atomic add, so the output is not bit-reproducible across runs.
    """
    return torch.ops.hpc.fuse_moe_mxfp8(
        x,
        x_scale,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        topk_ids,
        topk_scale,
        shared_output,
        rank_ep,
        num_expert_total,
        limit,
        output,
    )


@torch.library.register_fake("hpc::count_and_gather")
def count_and_gather_fake(
    x, topk_ids, num_expert, rank_ep, intermediate_size, num_seq_per_group_avg
):
    return (
        torch.empty((topk_ids.shape[0] * topk_ids.shape[1], x.shape[1]), dtype=torch.float8_e4m3fn),
        torch.empty(
            (topk_ids.shape[0] * topk_ids.shape[1], intermediate_size), dtype=torch.bfloat16
        ),
        torch.empty((topk_ids.shape[0] * topk_ids.shape[1]), dtype=torch.int32),
        torch.empty((num_expert), dtype=torch.int32),
        torch.empty((num_expert + 1), dtype=torch.int32),
        torch.empty((num_expert), dtype=torch.int32),
        torch.empty((num_expert + 1), dtype=torch.int32),
        torch.empty((num_expert * 2 * 128), dtype=torch.int8),
    )


@torch.library.register_fake("hpc::reduce")
def reduce_fake(x, topk_pos, topk_scale, shared_output):
    return torch.empty((topk_pos.shape[0], x.shape[1]), dtype=torch.bfloat16)


@torch.library.register_fake("hpc::fuse_moe")
def fuse_moe_fake(
    x,
    gate_up_weight,
    down_weight,
    gate_up_scale,
    down_scale,
    act_and_mul_scale,
    topk_ids,
    topk_scale,
    shared_output,
    rank_ep,
    num_expert_total,
    use_bf16_mul,
    output,
):
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16)
    )


@torch.library.register_fake("hpc::fuse_moe_pertensor_fp8")
def fuse_moe_pertensor_fp8_fake(
    x,
    gate_up_weight,
    down_weight,
    gate_up_scale,
    down_scale,
    act_and_mul_scale,
    topk_ids,
    topk_scale,
    shared_output,
    rank_ep,
    num_expert_total,
    use_bf16_mul,
    output,
):
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16)
    )


@torch.library.register_fake("hpc::fuse_moe_blockwise")
def fuse_moe_blockwise_fake(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    shared_output,
    rank_ep: int,
    num_expert_total: int,
    output,
):
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16)
    )


@torch.library.register_fake("hpc::fuse_moe_blockwise_fp8")
def fuse_moe_blockwise_fp8_fake(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    shared_output,
    rank_ep: int,
    num_expert_total: int,
    output,
):
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16)
    )


@torch.library.register_fake("hpc::fuse_moe_mxfp8")
def fuse_moe_mxfp8_fake(
    x: Tensor,
    x_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    topk_ids: Tensor,
    topk_scale: Tensor,
    shared_output,
    rank_ep: int,
    num_expert_total: int,
    limit: float,
    output,
):
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16, device=x.device)
    )
