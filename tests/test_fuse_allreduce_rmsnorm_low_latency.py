import math
import multiprocessing
import os
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, os.path.realpath(list(Path(__file__).parent.glob("../build/lib.*/"))[0]))

import hpc
from utils import allclose


def rmsnorm(x, w, rms_norm_eps):
    mean_square = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(mean_square + rms_norm_eps)).to(x.dtype) * w.reshape(1, -1)


def ref_allreduce_rmsnorm(input_list, residual, weight, rms_norm_eps):
    input_sum = torch.zeros_like(input_list[0])
    for x in input_list:
        input_sum += x
    output_residual = input_sum + residual
    output = rmsnorm(output_residual, weight, rms_norm_eps)
    return output_residual, output


def ref_allreduce(input_list):
    input_sum = torch.zeros_like(input_list[0])
    for x in input_list:
        input_sum += x
    return input_sum


def run_task(
    rank,
    world_size,
    N,
    H,
    num_max_blocks,
    dtype=torch.bfloat16,
    rmsnorm_fusion=True,
    scale_inputs=1.0,
):
    device = torch.device("cuda", index=rank)
    torch.cuda.set_device(rank)
    torch.set_default_device(device)

    torch.manual_seed(10001)
    N_pad = (N + world_size - 1) // world_size * world_size
    input_list = [
        (torch.randn((N_pad, H), dtype=dtype) * scale_inputs).to(device=device)
        for _ in range(world_size)
    ]
    residual = (torch.randn((N_pad, H), dtype=dtype) * scale_inputs).to(device=device)
    weight = torch.randn((H,), dtype=dtype).to(device=device)
    rms_norm_eps = 1e-6

    dtype_tag = "bf16" if dtype == torch.bfloat16 else "fp16"
    # Single-node NVLink multicast communicator (no NVSHMEM).
    comm = hpc.MulticastCommunicator(
        rank,
        world_size,
        rank,
        f"hpc_ar_ll_ws{world_size}_N{N}_H{H}_blk{num_max_blocks}_{dtype_tag}_f{int(rmsnorm_fusion)}_s{int(scale_inputs)}",
    )

    NUM_LAMPORT_BUFFERS = 3
    M_pad = 2 * math.ceil(N / world_size) * world_size * NUM_LAMPORT_BUFFERS
    workspace_size = [M_pad, H]

    elem_size = torch.tensor([], dtype=dtype).element_size()
    workspace_size_bytes = M_pad * H * elem_size

    # multinode_x is this rank's local symmetric buffer; multicast_x is the
    # multimem view of the same workspace; data_buffer_ptrs holds every rank's
    # local buffer pointer (peer P2P over NVLink).
    multinode_x, workspace_hdl = hpc.empty_multimem(
        comm, workspace_size, dtype=dtype, device=device
    )
    multinode_x.view(torch.uint32).fill_(0x80000000)
    multicast_x = workspace_hdl.get_multimem_buff(workspace_size, dtype=dtype)
    data_buffer_ptrs = workspace_hdl.data_buffer_ptrs_dev

    Lamport_buffer_size_bytes = math.floor(workspace_size_bytes / NUM_LAMPORT_BUFFERS) // 16 * 16
    num_bytes_to_clear = [0] * 4
    buffer_flags = torch.tensor(
        [0, 2, Lamport_buffer_size_bytes, 0, *num_bytes_to_clear, 0],
        dtype=torch.uint32,
        device=device,
    )

    input = input_list[rank]
    output = torch.empty_like(input)
    out_residual = torch.empty_like(residual) if rmsnorm_fusion else None

    if rmsnorm_fusion:
        ref_residual, ref_output = ref_allreduce_rmsnorm(
            [x[:N, :] for x in input_list], residual[:N, :], weight, rms_norm_eps
        )
    else:
        ref_output = ref_allreduce([x[:N, :] for x in input_list])

    comm.Barrier()
    torch.cuda.synchronize()

    atol = 1e-01 if dtype == torch.bfloat16 else 5e-02
    rtol = 1e-01 if dtype == torch.bfloat16 else 5e-02
    if scale_inputs > 1.0:
        atol = 2e-01

    hpc.fuse_allreduce_rmsnorm_low_latency(
        input,
        multicast_x,
        data_buffer_ptrs,
        multinode_x,
        buffer_flags,
        world_size,
        rank,
        residual if rmsnorm_fusion else None,
        weight if rmsnorm_fusion else None,
        rms_norm_eps,
        num_max_blocks,
        output,
        out_residual,
        True,  # launch kernel with PDL
        rmsnorm_fusion=rmsnorm_fusion,
    )
    torch.cuda.synchronize()

    if rmsnorm_fusion:
        assert allclose(
            ref_residual[:N, :],
            out_residual[:N, :],
            atol=atol,
            rtol=rtol,
        ), "out_residual mismatch"
    assert torch.isfinite(output[:N, :]).all(), "output contains non-finite values"
    assert allclose(ref_output, output[:N, :], atol=atol, rtol=rtol), "output mismatch"


def _spawn_run(
    world_size,
    N,
    H,
    num_max_blocks,
    dtype=torch.bfloat16,
    rmsnorm_fusion=True,
    scale_inputs=1.0,
):
    ctx = multiprocessing.get_context("spawn")
    processes = [
        ctx.Process(
            target=run_task,
            args=(rank, world_size, N, H, num_max_blocks, dtype, rmsnorm_fusion, scale_inputs),
        )
        for rank in range(world_size)
    ]
    for p in processes:
        p.start()
    exitcode_list = []
    for p in processes:
        p.join()
        exitcode_list.append(p.exitcode)
    for rank, exitcode in enumerate(exitcode_list):
        assert exitcode == 0, f"rank {rank} subprocess failed"


# twoshotAllreduceKernel only supports power-of-two world sizes {2,4,8,16,32,64}.
@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("N", [128, 77])
@pytest.mark.parametrize("H", [5120, 7168])
@pytest.mark.parametrize("num_max_blocks", [16, 78])
def test_fuse_allreduce_rmsnorm_low_latency(world_size, N, H, num_max_blocks):
    _spawn_run(world_size, N, H, num_max_blocks, torch.bfloat16)


@pytest.mark.parametrize(
    "N,H,dtype,rmsnorm_fusion,scale_inputs",
    [
        (8, 2048, torch.bfloat16, True, 1.0),
        (32, 4096, torch.float16, True, 1.0),
        (77, 7168, torch.float16, True, 40.0),
        (8, 8200, torch.bfloat16, True, 1.0),
        (16, 10240, torch.float16, True, 1.0),
        (32, 4096, torch.bfloat16, False, 1.0),
        (32, 4096, torch.float16, False, 1.0),
    ],
)
def test_fuse_allreduce_rmsnorm_low_latency_generalized_and_fp16(
    N, H, dtype, rmsnorm_fusion, scale_inputs
):
    _spawn_run(8, N, H, 78, dtype, rmsnorm_fusion, scale_inputs)


def _run_bounds_check_task(rank, world_size):
    device = torch.device("cuda", index=rank)
    torch.cuda.set_device(rank)
    comm = hpc.MulticastCommunicator(rank, world_size, rank, f"hpc_mc_bounds_ws{world_size}")
    _, hdl = hpc.empty_multimem(comm, [8, 128], dtype=torch.bfloat16, device=device)
    with pytest.raises(AssertionError):
        hdl.get_buffer(world_size, [8, 128], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        hdl.get_signal(world_size, [4])
    comm.Barrier()


def test_multicast_handle_rank_bounds():
    ctx = multiprocessing.get_context("spawn")
    processes = [ctx.Process(target=_run_bounds_check_task, args=(rank, 2)) for rank in range(2)]
    for p in processes:
        p.start()
    for rank, p in enumerate(processes):
        p.join()
        assert p.exitcode == 0, f"rank {rank} subprocess failed"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rmsnorm_fusion", [True, False])
def test_fuse_allreduce_rmsnorm_low_latency_fake_tensor(dtype, rmsnorm_fusion):
    with FakeTensorMode():
        input_x = torch.empty((16, 4096), dtype=dtype, device="cuda")
        multicast_x = torch.empty((96, 4096), dtype=dtype, device="cuda")
        data_buffer_ptrs = torch.empty((8,), dtype=torch.int64, device="cuda")
        multinode_x = torch.empty((96, 4096), dtype=dtype, device="cuda")
        buffer_flags = torch.empty((9,), dtype=torch.int32, device="cuda")
        output_x = torch.empty_like(input_x)
        residual_in = torch.empty_like(input_x) if rmsnorm_fusion else None
        residual_out = torch.empty_like(input_x) if rmsnorm_fusion else None
        weight_gamma = torch.empty((4096,), dtype=dtype, device="cuda") if rmsnorm_fusion else None

        ret = hpc.fuse_allreduce_rmsnorm_low_latency(
            input_x,
            multicast_x,
            data_buffer_ptrs,
            multinode_x,
            buffer_flags,
            8,
            0,
            residual_in,
            weight_gamma,
            1e-6,
            78,
            output_x,
            residual_out,
            True,
            rmsnorm_fusion=rmsnorm_fusion,
        )
        assert ret is None


if __name__ == "__main__":
    test_fuse_allreduce_rmsnorm_low_latency(8, 256, 4096, 78)
    print("fuse_allreduce_rmsnorm_low_latency passed")
