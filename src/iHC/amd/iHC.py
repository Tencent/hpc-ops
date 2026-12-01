# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import os

import torch
import triton
import triton.language as tl
from triton.experimental.tle import require_tle
from triton.experimental.tle import language as tle

USE_TLE = os.getenv("HPC_TRITON_USE_TLE", "0") == "1"


# Split a [4, BLOCK] tile into its four rows without a transpose in memory; the
# TLE path does the same with extract_tile.
@triton.jit
def _split_channels(x, BLOCK: tl.constexpr):
    first, second = tl.split(tl.permute(tl.reshape(x, (2, 2, BLOCK)), (1, 2, 0)))
    x0, x1 = tl.split(tl.trans(first))
    x2, x3 = tl.split(tl.trans(second))
    return x0, x1, x2, x3


@triton.jit
def _project(w, x, channels, cols, HIDDEN: tl.constexpr, PROJECTION: tl.constexpr):
    weights = tl.load(
        w + PROJECTION * 4 * HIDDEN + channels[:, None] * HIDDEN + cols[None, :],
        cols[None, :] < HIDDEN,
        other=0,
    )
    return tl.sum(tl.sum(x * weights, 1), 0)


@triton.jit
def _pre_head_kernel(
    X,
    W,
    SCALE,
    BASE,
    Y,
    POST,
    RMS_WEIGHT,
    XA,
    POST_IN,
    RESIDUAL_OUT,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD: tl.constexpr,
    NORM: tl.constexpr,
    CAST_BF16: tl.constexpr,
    USE_TLE: tl.constexpr,
    FUSE_POST: tl.constexpr,
    norm_eps,
    hc_eps,
    magnitude,
    rms_eps,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    channels = tl.arange(0, 4)
    x = tl.load(
        X + row.to(tl.int64) * 4 * HIDDEN + channels[:, None] * HIDDEN + cols[None, :],
        cols[None, :] < HIDDEN,
        other=0,
    ).to(tl.float32)
    # The fused post output is rounded to BF16 before it feeds the projections,
    # so this matches running post and pre as two kernels.
    if FUSE_POST:
        xa = tl.load(XA + row.to(tl.int64) * HIDDEN + cols, cols < HIDDEN, other=0).to(tl.float32)
        gates = tl.load(POST_IN + row * 4 + channels)
        x = (gates[:, None] * xa[None, :] + x).to(tl.bfloat16)
        tl.store(
            RESIDUAL_OUT + (row.to(tl.int64) * 4 + channels[:, None]) * HIDDEN + cols[None, :],
            x,
            cols[None, :] < HIDDEN,
        )
        x = x.to(tl.float32)
    # One scale for all four channels: the norm runs over the whole [4, HIDDEN] row.
    inv_rms = tl.rsqrt(tl.sum(tl.sum(x * x, 1), 0) / (4 * HIDDEN) + norm_eps)
    scale = tl.load(SCALE)
    p0 = (
        tl.sigmoid(_project(W, x, channels, cols, HIDDEN, 0) * inv_rms * scale + tl.load(BASE))
        + hc_eps
    )
    p1 = (
        tl.sigmoid(_project(W, x, channels, cols, HIDDEN, 1) * inv_rms * scale + tl.load(BASE + 1))
        + hc_eps
    )
    p2 = (
        tl.sigmoid(_project(W, x, channels, cols, HIDDEN, 2) * inv_rms * scale + tl.load(BASE + 2))
        + hc_eps
    )
    p3 = (
        tl.sigmoid(_project(W, x, channels, cols, HIDDEN, 3) * inv_rms * scale + tl.load(BASE + 3))
        + hc_eps
    )
    # Projections 0-3 gate this layer's mix; 4-7 are the gates the post stage
    # will apply, scaled by magnitude. The head variant has only the first four.
    if not HEAD:
        for p in tl.static_range(4, 8):
            value = _project(W, x, channels, cols, HIDDEN, p) * inv_rms
            gate = magnitude * tl.sigmoid(value * tl.load(SCALE + 1) + tl.load(BASE + p)) + hc_eps
            tl.store(POST + row * 4 + p - 4, gate)
    if USE_TLE:
        x0 = tle.extract_tile(x, (0, 0), (1, BLOCK)).reshape((BLOCK,))
        x1 = tle.extract_tile(x, (1, 0), (1, BLOCK)).reshape((BLOCK,))
        x2 = tle.extract_tile(x, (2, 0), (1, BLOCK)).reshape((BLOCK,))
        x3 = tle.extract_tile(x, (3, 0), (1, BLOCK)).reshape((BLOCK,))
    else:
        x0, x1, x2, x3 = _split_channels(x, BLOCK)
    y = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3
    if NORM:
        if CAST_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        square = tl.where(cols < HIDDEN, y * y, 0)
        y = y * tl.rsqrt(tl.sum(square, 0) / HIDDEN + rms_eps)
        y *= tl.load(RMS_WEIGHT + cols, cols < HIDDEN, other=0).to(tl.float32)
    tl.store(Y + row.to(tl.int64) * HIDDEN + cols, y, cols < HIDDEN)


@triton.jit
def _post_kernel(
    X,
    RESIDUAL,
    GATES,
    Y,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT_CHANNELS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    channels = tl.arange(0, 4)
    offsets = (row.to(tl.int64) * 4 + channels[:, None]) * HIDDEN + cols[None, :]
    x = tl.load(X + row.to(tl.int64) * HIDDEN + cols, cols < HIDDEN, other=0).to(tl.float32)
    residual = tl.load(RESIDUAL + offsets, cols[None, :] < HIDDEN, other=0).to(tl.float32)
    if SPLIT_CHANNELS:
        r0, r1, r2, r3 = _split_channels(residual, BLOCK)
        for channel in tl.static_range(4):
            if channel == 0:
                value = r0
            elif channel == 1:
                value = r1
            elif channel == 2:
                value = r2
            else:
                value = r3
            gate = tl.load(GATES + row * 4 + channel)
            offset = (row.to(tl.int64) * 4 + channel) * HIDDEN + cols
            tl.store(Y + offset, x * gate + value, cols < HIDDEN)
    else:
        gates = tl.load(GATES + row * 4 + channels)
        tl.store(Y + offsets, x[None, :] * gates[:, None] + residual, cols[None, :] < HIDDEN)


@triton.jit
def _post_flat_kernel(X, RESIDUAL, GATES, Y, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < 4 * HIDDEN
    offset = row.to(tl.int64) * 4 * HIDDEN + cols
    x = tl.load(X + row.to(tl.int64) * HIDDEN + cols % HIDDEN, valid, other=0).to(tl.float32)
    residual = tl.load(RESIDUAL + offset, valid, other=0).to(tl.float32)
    gates = tl.load(GATES + row * 4 + cols // HIDDEN, valid, other=0)
    tl.store(Y + offset, x * gates + residual, valid)


@triton.jit
def _pre_partials_kernel(
    X,
    W,
    XA,
    POST_IN,
    RESIDUAL_OUT,
    PARTIAL,
    batch,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    ROWS: tl.constexpr,
    PROJECTIONS: tl.constexpr,
    FUSE_POST: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    SPLIT_FIRST: tl.constexpr,
):
    if SPLIT_FIRST:
        tile, group = tl.program_id(0), tl.program_id(1)
    else:
        group, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    projections = tl.arange(0, PROJECTIONS)
    # A workgroup loads one K slice of the weights for all its token rows.
    weights = tl.load(W + projections[:, None] * (4 * HIDDEN) + cols[None, :])
    for index in tl.static_range(ROWS):
        row = group * ROWS + index
        active = row < batch if HAS_TAIL else True
        offset = row.to(tl.int64) * 4 * HIDDEN + cols
        x = tl.load(X + offset, active, other=0).to(tl.float32)
        if FUSE_POST:
            xa = tl.load(XA + row.to(tl.int64) * HIDDEN + cols % HIDDEN, active, other=0).to(
                tl.float32
            )
            gate = tl.load(POST_IN + row * 4 + tile // (HIDDEN // BLOCK), active, other=0)
            residual = (xa * gate + x).to(tl.bfloat16)
            tl.store(RESIDUAL_OUT + offset, residual, active)
            x = residual.to(tl.float32)
        dot = tl.sum(weights * x[None, :], 1)
        partial = PARTIAL + row.to(tl.int64) * (PROJECTIONS + 1) * TILES + tile
        tl.store(partial + projections * TILES, dot, active)
        tl.store(partial + PROJECTIONS * TILES, tl.sum(x * x, 0), active)


@triton.jit
def _write_pre_output(
    X,
    RMS_WEIGHT,
    Y,
    row,
    active,
    cols,
    gate,
    rms_eps,
    HIDDEN: tl.constexpr,
    NORM: tl.constexpr,
    CAST_BF16: tl.constexpr,
):
    channels = tl.arange(0, 4)
    valid = active & (cols < HIDDEN)
    source = X + (row.to(tl.int64) * 4 + channels[:, None]) * HIDDEN + cols[None, :]
    values = tl.load(source, valid[None, :], other=0).to(tl.float32)
    y = tl.sum(gate[:, None] * values, 0)
    if NORM:
        if CAST_BF16:
            y = y.to(tl.bfloat16).to(tl.float32)
        squares = tl.where(valid, y * y, 0.0)
        inv = tl.rsqrt(tl.sum(squares, 0) / HIDDEN + rms_eps)
        weight = tl.load(RMS_WEIGHT + cols, cols < HIDDEN, other=0).to(tl.float32)
        y = y * inv * weight
    tl.store(Y + row.to(tl.int64) * HIDDEN + cols, y, valid)


@triton.jit
def _pre_finish_kernel(
    X,
    PARTIAL,
    SCALE,
    BASE,
    Y,
    POST,
    RMS_WEIGHT,
    norm_eps,
    hc_eps,
    magnitude,
    rms_eps,
    HIDDEN: tl.constexpr,
    TILES: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    PROJECTIONS: tl.constexpr,
    NORM: tl.constexpr,
    CAST_BF16: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    channels = tl.arange(0, 4)
    partial = PARTIAL + row.to(tl.int64) * (PROJECTIONS + 1) * TILES
    squares = tl.load(partial + PROJECTIONS * TILES + splits, splits < TILES, other=0.0)
    inv = tl.rsqrt(tl.sum(squares, 0) / (4 * HIDDEN) + norm_eps)
    pre = tl.load(partial + channels[:, None] * TILES + splits[None, :], splits[None, :] < TILES, 0)
    pre = tl.sum(pre, 1) * inv
    gate = tl.sigmoid(pre * tl.load(SCALE) + tl.load(BASE + channels)) + hc_eps
    if PROJECTIONS == 8 and tile == 0:
        post = tl.load(
            partial + (channels[:, None] + 4) * TILES + splits[None, :], splits[None, :] < TILES, 0
        )
        post = tl.sum(post, 1) * inv
        post = (
            magnitude * tl.sigmoid(post * tl.load(SCALE + 1) + tl.load(BASE + channels + 4))
            + hc_eps
        )
        tl.store(POST + row * 4 + channels, post)

    cols = tile * BLOCK + tl.arange(0, BLOCK)
    _write_pre_output(X, RMS_WEIGHT, Y, row, True, cols, gate, rms_eps, HIDDEN, NORM, CAST_BF16)


@triton.jit
def _pre_row_group_kernel(
    X,
    W,
    SCALE,
    BASE,
    Y,
    POST,
    RMS_WEIGHT,
    batch,
    norm_eps,
    hc_eps,
    magnitude,
    rms_eps,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS: tl.constexpr,
    PROJECTIONS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    NORM: tl.constexpr,
    CAST_BF16: tl.constexpr,
):
    row_base = tl.program_id(0) * ROWS
    lanes = tl.arange(0, ROWS)
    rows = row_base + lanes
    active = rows < batch if HAS_TAIL else tl.full((ROWS,), True, tl.int1)
    projections = tl.arange(0, PROJECTIONS)
    k = tl.arange(0, BLOCK_K)
    dots = tl.full((ROWS, PROJECTIONS, BLOCK_K), 0, tl.float32)
    squares = tl.full((ROWS, BLOCK_K), 0, tl.float32)
    # Accumulate every K tile locally, reusing its weights across the token rows.
    for start in tl.range(0, 4 * HIDDEN, BLOCK_K, loop_unroll_factor=2):
        cols = start + k
        w = tl.load(W + projections[:, None] * (4 * HIDDEN) + cols[None, :])
        x = tl.load(
            X + rows[:, None].to(tl.int64) * (4 * HIDDEN) + cols[None, :], active[:, None], other=0
        ).to(tl.float32)
        dots = tl.fma(w[None, :, :], x[:, None, :], dots)
        squares = tl.fma(x, x, squares)
    inv = tl.rsqrt(tl.sum(squares, 1) / (4 * HIDDEN) + norm_eps)
    scale = tl.load(SCALE + projections // 4)
    bias = tl.load(BASE + projections)
    gates = tl.sigmoid(tl.sum(dots, 2) * inv[:, None] * scale[None, :] + bias[None, :])
    if PROJECTIONS == 8:
        tl.store(
            POST + rows[:, None] * 4 + projections[None, :] - 4,
            magnitude * gates + hc_eps,
            active[:, None] & (projections[None, :] >= 4),
        )
    cols = tl.arange(0, BLOCK_D)
    channels = tl.arange(0, 4)
    for lane in tl.static_range(ROWS):
        row = row_base + lane
        row_gates = tl.sum(tl.where((lanes == lane)[:, None], gates, 0.0), 0)
        gate = tl.gather(row_gates, channels, 0) + hc_eps
        _write_pre_output(
            X,
            RMS_WEIGHT,
            Y,
            row,
            row < batch if HAS_TAIL else True,
            cols,
            gate,
            rms_eps,
            HIDDEN,
            NORM,
            CAST_BF16,
        )


def _split_k_config(batch, hidden, head, fuse_post):
    if head:
        return (1, 1024, 4) if hidden == 6144 and batch <= 8 else None
    if batch <= 8:
        block = 1024 if hidden == 6144 and (batch > 1 or not fuse_post) else 512
        return 1, block, 4
    if batch <= 32:
        if hidden == 4096:
            return 1, 512, 2
        return (2 if fuse_post else 1), 2048, 4
    if fuse_post and 64 <= batch <= 1024:
        return 2, 2048, 4
    if not fuse_post and (256 if hidden == 4096 else 512) <= batch <= 1024:
        return 2, 2048, 4
    return None


def fuse_ihc_pre_head_async(
    x,
    w,
    hc_scale,
    hc_base,
    y,
    post,
    norm_eps,
    hc_eps,
    magnitude,
    rms_weight,
    rms_eps,
    cast_bfloat_for_norm,
    head,
    post_inputs,
):
    if USE_TLE:
        require_tle("amd", tle.extract_tile)
    batch, _, hidden = x.shape
    xa, post_in, residual_out = post_inputs if post_inputs is not None else (None, None, None)
    if batch:
        with torch.cuda.device(x.device):
            if (
                not USE_TLE
                and post_inputs is None
                and batch >= 2048
                and (not head or hidden == 4096)
            ):
                rows = 4
                _pre_row_group_kernel[(triton.cdiv(batch, rows),)](
                    x,
                    w,
                    hc_scale,
                    hc_base,
                    y,
                    post,
                    rms_weight,
                    batch,
                    norm_eps,
                    hc_eps,
                    magnitude,
                    rms_eps,
                    hidden,
                    triton.next_power_of_2(hidden),
                    512 if head else 256,
                    rows,
                    4 if head else 8,
                    batch % rows != 0,
                    rms_weight is not None,
                    cast_bfloat_for_norm,
                    num_warps=4 if head else 8,
                    enable_fp_fusion=False,
                )
                return
            config = (
                None if USE_TLE else _split_k_config(batch, hidden, head, post_inputs is not None)
            )
            if config is not None:
                rows, block, waves = config
                tiles = 4 * hidden // block
                groups = triton.cdiv(batch, rows)
                projections = 4 if head else 8
                split_first = batch < 256 and (hidden == 4096 or batch <= 32)
                grid = (tiles, groups) if split_first else (groups, tiles)
                partial = torch.empty(
                    (batch, projections + 1, tiles), dtype=torch.float32, device=x.device
                )
                _pre_partials_kernel[grid](
                    x,
                    w,
                    xa,
                    post_in,
                    residual_out,
                    partial,
                    batch,
                    hidden,
                    block,
                    tiles,
                    rows,
                    projections,
                    post_inputs is not None,
                    batch % rows != 0,
                    split_first,
                    num_warps=waves,
                    enable_fp_fusion=False,
                )
                block = triton.next_power_of_2(hidden) if rms_weight is not None else 1024
                _pre_finish_kernel[(batch, triton.cdiv(hidden, block))](
                    residual_out if post_inputs is not None else x,
                    partial,
                    hc_scale,
                    hc_base,
                    y,
                    post,
                    rms_weight,
                    norm_eps,
                    hc_eps,
                    magnitude,
                    rms_eps,
                    hidden,
                    tiles,
                    triton.next_power_of_2(tiles),
                    block,
                    projections,
                    rms_weight is not None,
                    cast_bfloat_for_norm,
                    num_warps=8 if rms_weight is not None else 4,
                    enable_fp_fusion=False,
                )
                return
            _pre_head_kernel[(batch,)](
                x,
                w,
                hc_scale,
                hc_base,
                y,
                post,
                rms_weight,
                xa,
                post_in,
                residual_out,
                hidden,
                triton.next_power_of_2(hidden),
                head,
                rms_weight is not None,
                cast_bfloat_for_norm,
                USE_TLE,
                post_inputs is not None,
                norm_eps,
                hc_eps,
                magnitude,
                rms_eps,
                num_warps=16 if hidden == 6144 and (USE_TLE or post_inputs is not None) else 8,
                enable_fp_fusion=False,
            )


def fuse_ihc_post_async(x, residual, H_post, y):
    batch, hidden = x.shape
    if batch:
        if 64 <= batch < 512:
            with torch.cuda.device(x.device):
                _post_flat_kernel[(batch, triton.cdiv(4 * hidden, 1024))](
                    x, residual, H_post, y, hidden, 1024, num_warps=4, enable_fp_fusion=False
                )
            return
        if batch <= 16:
            block, waves = 512, 8
        elif batch < 512:
            block, waves = 256, 1
        else:
            block, waves = 1024, 2
        with torch.cuda.device(x.device):
            _post_kernel[(batch, triton.cdiv(hidden, block))](
                x,
                residual,
                H_post,
                y,
                hidden,
                block,
                batch > 16,
                num_warps=waves,
                enable_fp_fusion=False,
            )
