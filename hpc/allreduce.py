import torch
from typing import Optional, Any, Sequence, Tuple

from hpc.multicast_handle import MulticastHandle


def fuse_allreduce_rmsnorm_high_throughput(
    x: torch.Tensor,
    multicast_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rms_norm_eps: float,
    signal: torch.Tensor,
    rank: int,
    world_size: int,
    num_max_blocks: int,
    output_x: Optional[torch.Tensor] = None,
    output_multicast_x: Optional[torch.Tensor] = None,
    output_residual: Optional[torch.Tensor] = None,
) -> None:
    """High-throughput fused Allreduce + Residual Add + RMSNorm GPU kernel.

    Executes RMSNorm((Allreduce(x)+residual), weight, rms_norm_eps)
    in a custom GPU kernel for optimized performance using NVLink multicast.

    Args:
        x: input tensor,
            Shape: [batch, hidden_size], hidden_size > 0 and hidden_size % 8 == 0
            Dtype: torch.bfloat16 or torch.float16
        multicast_x: the multicast ptr of x
            Shape: [batch, hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
        residual: residual tensor,
            Shape: [batch, hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
        weight: rmsnorm weight tensor,
            Shape: [hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
        rms_norm_eps: argument of rmsnorm
        signal: the signal buffer pointer of all rank in device
            Shape: [>= world_size]
            Dtype: torch.int64
        rank: the idx of parallel group
        world_size: the number of rank in parallel group
        num_max_blocks: the max number of ctas using by kernel
        output_x: output tensor
            Shape: [batch, hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
        output_multicast_x: the multicast ptr of output_x
            Shape: [batch, hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
        output_residual: output residual tensor
            Shape: [batch, hidden_size]
            Dtype: torch.bfloat16 or torch.float16 (matching x)
    """
    if output_x is None:
        output_x = x
    if output_multicast_x is None:
        output_multicast_x = multicast_x
    if output_residual is None:
        output_residual = residual
    torch.ops.hpc.fuse_allreduce_rmsnorm_high_throughput(
        x,
        multicast_x,
        residual,
        weight,
        signal,
        rank,
        world_size,
        num_max_blocks,
        rms_norm_eps,
        output_x,
        output_multicast_x,
        output_residual,
    )


def fuse_allreduce_rmsnorm_low_latency(
    input_x: torch.Tensor,
    multicast_x: torch.Tensor,
    data_buffer_ptrs: torch.Tensor,
    multinode_x: torch.Tensor,
    buffer_flags: torch.Tensor,
    world_size: int,
    rank: int,
    residual_in: Optional[torch.Tensor] = None,
    weight_gamma: Optional[torch.Tensor] = None,
    rms_norm_eps: float = 1e-6,
    num_max_blocks: int = 78,
    output_x: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    launch_with_pdl: bool = True,
    rmsnorm_fusion: bool = True,
) -> None:
    """Low-latency fused Allreduce + Residual Add + RMSNorm GPU kernel.

    Executes two-shot Lamport AllReduce and (when ``rmsnorm_fusion=True``) fuses
    ``RMSNorm(AllReduce(input_x) + residual_in, weight_gamma, rms_norm_eps)``
    with PDL overlap. When ``rmsnorm_fusion=False``, runs standalone two-shot
    AllReduce writing the reduced result into ``output_x``.

    Args:
        input_x: local input shard, shape ``[num_tokens, token_dim]``,
            dtype ``bfloat16`` or ``float16``, ``token_dim % 8 == 0``.
        multicast_x: NVLink multicast workspace view.
        data_buffer_ptrs: peer P2P workspace pointers, shape ``[world_size]``, ``int64``.
        multinode_x: local rank symmetric Lamport workspace tensor.
        buffer_flags: Lamport state and byte-clear counters, ``uint32`` or ``int32``.
        world_size: number of participating ranks (power of two in ``[2, 64]``).
        rank: current rank index in ``[0, world_size)``.
        residual_in: residual input tensor (required if ``rmsnorm_fusion=True``).
        weight_gamma: RMSNorm weight tensor of shape ``[token_dim]`` (required if ``rmsnorm_fusion=True``).
        rms_norm_eps: epsilon added inside RMSNorm variance.
        num_max_blocks: kept for API symmetry with the high-throughput wrapper.
        output_x: output tensor (defaults to ``input_x`` in-place).
        residual_out: post-residual output tensor when ``rmsnorm_fusion=True``
            (defaults to ``residual_in`` in-place).
        launch_with_pdl: whether to enable Programmatic Dependent Launch (PDL).
        rmsnorm_fusion: whether to fuse Residual Add + RMSNorm after AllReduce.
    """
    _ = num_max_blocks
    if output_x is None:
        output_x = input_x
    if rmsnorm_fusion:
        if residual_in is None or weight_gamma is None:
            raise ValueError(
                "residual_in and weight_gamma must be provided when rmsnorm_fusion=True"
            )
        if residual_out is None:
            residual_out = residual_in
    else:
        empty_buf = torch.empty((0,), dtype=input_x.dtype, device=input_x.device)
        if residual_in is None:
            residual_in = empty_buf
        if residual_out is None:
            residual_out = empty_buf
        if weight_gamma is None:
            weight_gamma = empty_buf

    torch.ops.hpc.fuse_allreduce_rmsnorm_low_latency(
        input_x,
        multicast_x,
        data_buffer_ptrs,
        multinode_x,
        buffer_flags,
        world_size,
        rank,
        rmsnorm_fusion,
        launch_with_pdl,
        True,  # use two-Shot AllReduce
        output_x,
        residual_out,
        residual_in,
        weight_gamma,
        rms_norm_eps,
    )


@torch.library.register_fake("hpc::fuse_allreduce_rmsnorm_high_throughput")
def fuse_allreduce_rmsnorm_high_throughput_fake(
    input: torch.Tensor,
    mc_input: torch.Tensor,
    in_residual: torch.Tensor,
    weight: torch.Tensor,
    signal: torch.Tensor,
    rank: int,
    world_size: int,
    num_max_blocks: int,
    rms_norm_eps: float,
    output: torch.Tensor,
    mc_output: torch.Tensor,
    out_residual: torch.Tensor,
) -> None:
    return None


@torch.library.register_fake("hpc::fuse_allreduce_rmsnorm_low_latency")
def fuse_allreduce_rmsnorm_low_latency_fake(
    input_x: torch.Tensor,
    multicast_x: torch.Tensor,
    data_buffer_ptrs: torch.Tensor,
    multinode_x: torch.Tensor,
    buffer_flags: torch.Tensor,
    world_size: int,
    rank: int,
    rmsnorm_fusion: bool,
    launch_with_pdl: bool,
    use_two_shot: bool,
    output_x: torch.Tensor,
    residual_out: torch.Tensor,
    residual_in: torch.Tensor,
    weight_gamma: torch.Tensor,
    rms_norm_eps: float,
) -> None:
    return None


def empty_multimem(
    multicomm,
    *size: Any,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, MulticastHandle]:
    """Allocate a symmetric multicast (multimem) buffer over single-node NVLink.

    Returns the local tensor for this rank plus a :class:`MulticastHandle` that
    exposes the multicast pointer and the per-rank buffer pointers needed by the
    fused allreduce kernels. No NVSHMEM dependency.
    """
    if len(size) == 1 and isinstance(size[0], Sequence):
        size = tuple(size[0])
    else:
        size = tuple(size)

    if dtype is None:
        dtype = torch.get_default_dtype()

    if device is None:
        device = torch.get_default_device()

    def device_to_num(device):
        if device.type == "cuda":
            return device.index if device.index is not None else 0
        else:
            return -1

    assert device_to_num(device) == multicomm.GetDeviceId(), (
        f"device(got {device_to_num(device)}) of alloc buffer must be same with "
        f"multicomm(got {multicomm.GetDeviceId()})"
    )

    hdl = MulticastHandle(multicomm, size, dtype)

    return hdl.get_buffer(hdl.rank, size, dtype=dtype), hdl
