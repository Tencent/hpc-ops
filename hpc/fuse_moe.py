# Copyright (C) 2026 Tencent.

import torch
from torch import Tensor
from typing import Optional, Tuple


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
            e2m1 [num_expert_local, hidden, intermediate//2] (mxfp4). Must share precision with
            gate_up_weight.
        down_weight_scale: uint8 UE8M0 in ``layout_128x4`` of
            [num_expert_local, hidden, intermediate//32]
        topk_ids: int32, [num_seq, num_topk], GLOBAL expert ids (out-of-rank ids are filtered);
            num_topk is 8 or 16
        topk_scale: float32, [num_seq, num_topk]
        rank_ep: int -- this rank within the EP group
        num_expert_total: int -- total experts across all EP ranks
        limit: SwiGLU clamp bound: gate is clamped above at ``limit``, up to [-limit, limit].
            ``inf`` (or <= 0) keeps the unclamped SwiGLU.
        shared_output: optional bf16, [num_seq, hidden]. The result accumulates into it in place
            and it is returned.
        output: optional bf16, [num_seq, hidden], zeroed and written when shared_output is None.

    Returns:
        bf16 tensor [num_seq, hidden]

    Note:
        hidden and intermediate must be multiples of 128, x 16B aligned, and mxfp4 weights 32B
        aligned. The top-k reduce is fused into the down epilogue as a bf16 atomic add, so the
        output is not bit-reproducible across runs.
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


def fuse_moe_w4a8(
    x: Tensor,
    w13: Tensor,
    s13: Tensor,
    ss13: Tensor,
    w2: Tensor,
    s2: Tensor,
    ss2: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    output: Optional[Tensor] = None,
    *,
    swiglu_limit: Optional[float] = None,
) -> Tensor:
    """Run single-GPU SM90 W4A8 fused MoE.

    Args:
        x: BF16 activations, [M, H].
        w13: Packed int32 gate-up weights from ``prepare_w4a8_weights``, [E, H//64, 16*I].
        s13: Gate-up relative scales, uint8, [E, H//32, 2*I].
        ss13: Gate-up common scales, float32, [E, 2*I], in gate-then-up order.
        w2: Packed int32 down weights from ``prepare_w4a8_weights``, [E, I//64, 8*H].
        s2: Down relative scales, uint8, [E, I//32, H].
        ss2: Down common scales, float32, [E, H].
        topk_ids: Expert IDs in [0, E), int32, [M, K].
        topk_weights: Routing weights, float32, [M, K].
        output: Optional BF16 [M, H] buffer written and returned by the operator.
        swiglu_limit: Optional positive clamp bound. The gate is capped above, and
            the up projection is clamped to [-swiglu_limit, swiglu_limit].

    Returns:
        BF16 tensor [M, H].

    Note:
        H and I are positive multiples of 256, E is in [1, 512], and
        1 <= K <= min(16, E).
    """
    if output is None:
        return torch.ops.hpc.fuse_moe_w4a8.default(
            x,
            w13,
            s13,
            ss13,
            w2,
            s2,
            ss2,
            topk_ids,
            topk_weights,
            swiglu_limit,
        )
    torch.ops.hpc.fuse_moe_w4a8.out(
        x,
        w13,
        s13,
        ss13,
        w2,
        s2,
        ss2,
        topk_ids,
        topk_weights,
        output,
        swiglu_limit,
    )
    return output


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
    if shared_output is not None:
        return shared_output
    return (
        output
        if output is not None
        else torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16)
    )


@torch.library.register_fake("hpc::fuse_moe_w4a8")
def fuse_moe_w4a8_fake(x, w13, s13, ss13, w2, s2, ss2, topk_ids, topk_weights, swiglu_limit=None):
    return x.new_empty(x.shape, dtype=torch.bfloat16)


@torch.library.register_fake("hpc::fuse_moe_w4a8.out")
def _fuse_moe_w4a8_out_fake(
    x, w13, s13, ss13, w2, s2, ss2, topk_ids, topk_weights, output, swiglu_limit=None
):
    return None
