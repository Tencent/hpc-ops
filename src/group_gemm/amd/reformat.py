# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl


# Each group's destination starts at the running sum of tile-aligned lengths, so
# the gaps that alignment leaves are never written.
@triton.jit
def _group_offsets(LENGTHS, OFFSETS, GROUPS: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr):
    groups = tl.arange(0, BLOCK)
    lengths = tl.load(LENGTHS + groups, groups < GROUPS, other=0).to(tl.int64)
    aligned = tl.cdiv(lengths, TILE) * TILE
    offsets = tl.cumsum(aligned) - aligned
    tl.store(OFFSETS + groups, offsets, groups < GROUPS)


@triton.jit
def _reformat_kernel(
    X,
    Y,
    LENGTHS,
    CU,
    OFFSETS,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    TILE: tl.constexpr,
    FUSE_OFFSETS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    group = tl.program_id(0)
    local_rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    length = tl.load(LENGTHS + group)
    source = tl.load(CU + group).to(tl.int64)
    if FUSE_OFFSETS:
        preceding = tl.arange(0, BLOCK_GROUPS)
        lengths = tl.load(LENGTHS + preceding, preceding < group, other=0).to(tl.int64)
        destination = tl.sum(tl.cdiv(lengths, TILE) * TILE, 0)
    else:
        destination = tl.load(OFFSETS + group)
    # Partition each group without assuming a uniform group length.
    for start in range(tl.program_id(1) * BLOCK_ROWS, length, tl.num_programs(1) * BLOCK_ROWS):
        rows = start + local_rows
        valid = (rows[:, None] < length) & (cols[None, :] < COLS)
        value = tl.load(X + (source + rows[:, None]) * COLS + cols[None, :], valid, other=0)
        tl.store(Y + cols[None, :].to(tl.int64) * ROWS + destination + rows[:, None], value, valid)


def get_reformat_tile_size(num_seq_per_group_avg):
    return next((size for size in (8, 16, 32, 48) if num_seq_per_group_avg <= size), 64)


def reformat_x_scale_async(x_scale, output, seqlens, cu_seqlens, num_seq_per_group_avg):
    rows, cols = x_scale.shape
    groups = seqlens.numel()
    tile = get_reformat_tile_size(num_seq_per_group_avg)
    block_rows = 32 if rows // groups <= 32 else 64
    parts = min(16, triton.cdiv(rows // groups, block_rows))
    fuse_offsets = groups <= 16
    block_groups = triton.next_power_of_2(groups)
    with torch.cuda.device(x_scale.device):
        offsets = None
        if not fuse_offsets:
            offsets = torch.empty(groups, device=x_scale.device, dtype=torch.int64)
            _group_offsets[(1,)](seqlens, offsets, groups, tile, block_groups, num_warps=4)
        _reformat_kernel[(groups, parts)](
            x_scale,
            output,
            seqlens,
            cu_seqlens,
            offsets,
            rows,
            cols,
            tile,
            fuse_offsets,
            block_groups,
            block_rows,
            triton.next_power_of_2(cols),
            num_warps=4,
        )
