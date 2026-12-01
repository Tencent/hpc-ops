# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl


# Order-preserving uint32 key for an FP32 value, so comparing keys compares the
# floats: negatives invert, non-negatives flip the sign bit, NaN sorts above all.
@triton.jit
def _ordered(x):
    bits = x.to(tl.uint32, bitcast=True)
    key = tl.where(bits & 0x80000000 != 0, ~bits, bits ^ 0x80000000)
    return tl.where(x != x, 0xFFFFFFFF, key).to(tl.uint32)


@triton.jit
def _count_at_pivots(keys, valid, first, last):
    # Register-resident selections have at most 8192 keys, so two counts
    # fit into one 32-bit reduction.
    a = (valid & (keys >= first)).to(tl.uint32)
    b = (valid & (keys >= last)).to(tl.uint32)
    counts = tl.sum(a | (b << 16), 0)
    return (counts & 65535).to(tl.int32), (counts >> 16).to(tl.int32)


@triton.jit
def _rank_threshold(keys, valid, rank):
    low = tl.min(tl.where(valid, keys, 0xFFFFFFFF))
    high = tl.max(tl.where(valid, keys, 0))
    exact = False
    while low < high:
        span = high - low
        step = tl.maximum(span // 3, 1)
        first = low + step
        last = high - step + 1
        a, b = _count_at_pivots(keys, valid, first, last)
        low = tl.where(b >= rank, last, tl.where(a >= rank, first, low))
        high = tl.where(a < rank, first - 1, tl.where(b < rank, last - 1, high))
        exact = (a == rank) | (b == rank)
        high = tl.where(exact, low, high)
    return low, exact


@triton.jit
def _add_moments(a, aa, b, bb):
    return a + b, aa + bb


@triton.jit
def _sample_moments(X, length, SAMPLES: tl.constexpr, SHORT_ROW: tl.constexpr):
    # Adjacent samples keep each group of loads coalesced.
    samples = tl.arange(0, SAMPLES)
    group = samples // 4
    if not SHORT_ROW:
        group = group.to(tl.int64)
    start = group * length // (SAMPLES // 4)
    indices = start // 4 * 4 + samples % 4
    x = tl.load(X + indices, indices < length, other=0)
    finite = (indices < length) & (tl.abs(x) < float("inf"))
    if SHORT_ROW:
        count = SAMPLES
    else:
        count = tl.maximum(tl.sum(finite.to(tl.int32), 0), 1)
    x = tl.where(finite, x, 0.0)
    total, squares = tl.reduce((x, x * x), 0, _add_moments)
    mean = total / count
    variance = squares / count - mean * mean
    return mean, tl.sqrt(tl.maximum(variance, 0))


@triton.jit
def _normal_quantile(tail):
    t = tl.sqrt(-2 * tl.log(tail))
    return t - (2.515517 + t * (0.802853 + t * 0.010328)) / (
        1 + t * (1.432788 + t * (0.189269 + t * 0.001308))
    )


@triton.jit
def _short_rank_threshold(X, keys, valid, length, TOPK: tl.constexpr):
    mean, std = _sample_moments(X, length, 128, True)
    fraction = TOPK / length.to(tl.float32)
    z = _normal_quantile(tl.minimum(fraction, 1.0 - fraction))
    z = tl.where(fraction > 0.5, -z, z)
    low = _ordered(mean + std * (z - 0.18))
    high = _ordered(mean + std * (z + 0.18))
    a, b = _count_at_pivots(keys, valid, low, high)
    # Check the bracket against the full row before using interpolation.
    if (low < high) & (a >= TOPK) & (b < TOPK):
        exact = a == TOPK
        iteration = 0
        while (high - low > 1) & ~exact:
            span = high - low
            ratio = (a - TOPK).to(tl.float32) / (a - b).to(tl.float32)
            delta = (span.to(tl.float32) * ratio).to(tl.uint32)
            step = tl.maximum(1, tl.minimum(span - 1, delta))
            # Use bisection if interpolation has not converged quickly.
            pivot = low + tl.where(iteration < 8, step, span >> 1)
            count = tl.sum((valid & (keys >= pivot)).to(tl.int32), 0)
            low = tl.where(count >= TOPK, pivot, low)
            high = tl.where(count >= TOPK, high, pivot)
            a = tl.where(count >= TOPK, count, a)
            b = tl.where(count >= TOPK, b, count)
            exact = count == TOPK
            iteration += 1
        threshold = low
    else:
        threshold, exact = _rank_threshold(keys, valid, TOPK)
    return threshold, exact


@triton.jit
def _emit_topk(Y, keys, indices, valid, threshold, exact, TOPK: tl.constexpr):
    if exact:
        take = valid & (keys >= threshold)
    else:
        above = valid & (keys > threshold)
        ties = valid & (keys == threshold)
        quota = TOPK - tl.sum(above.to(tl.int32), 0)
        take = above | (ties & (tl.cumsum(ties.to(tl.int32), 0) <= quota))
    rank = tl.cumsum(take.to(tl.int32), 0) - 1
    tl.store(Y + rank, indices, take)


@triton.jit
def _select_long_row(X, Y, length, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    # Exact bounded-memory fallback for rows whose samples under- or over-select.
    cols = tl.arange(0, BLOCK)
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    prefix_mask = tl.full((), 0, tl.uint32)
    remaining = tl.full((), TOPK, tl.int32)
    for shift in range(24, -1, -8):
        histogram = tl.full((256,), 0, tl.int32)
        for start in range(0, length, BLOCK):
            indices = start + cols
            value = tl.load(X + indices, indices < length, other=0)
            key = _ordered(value)
            active = (indices < length) & ((key & prefix_mask) == prefix)
            histogram += tl.histogram(((key >> shift) & 255).to(tl.int32), 256, active)
        # bucket is the highest byte whose keys-at-or-above still cover
        # the quota; remaining is then the quota left for prefix matches.
        counts = tl.cumsum(histogram, 0, reverse=True)
        bucket = tl.max(tl.where(counts >= remaining, bins, 0), 0)
        remaining -= tl.sum(tl.where(bins > bucket, histogram, 0), 0)
        prefix |= bucket.to(tl.uint32) << shift
        prefix_mask |= tl.full((), 255, tl.uint32) << shift
    # Keys above the threshold all go in; keys equal to it fill the
    # remaining quota in column order, so exact ties cannot overflow.
    written = tl.full((), 0, tl.int32)
    ties_seen = tl.full((), 0, tl.int32)
    for start in range(0, length, BLOCK):
        indices = start + cols
        value = tl.load(X + indices, indices < length, other=0)
        key = _ordered(value)
        ties = (indices < length) & (key == prefix)
        tie_rank = tl.cumsum(ties.to(tl.int32), 0)
        selected = (indices < length) & (
            (key > prefix) | (ties & (ties_seen + tie_rank <= remaining))
        )
        ranks = tl.cumsum(selected.to(tl.int32), 0)
        tl.store(Y + written + ranks - 1, indices, selected)
        written += tl.sum(selected.to(tl.int32), 0)
        ties_seen += tl.sum(ties.to(tl.int32), 0)


@triton.jit
def _select_kernel(
    X,
    LENGTHS,
    LIVE,
    Y,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    SHORT_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        destination = Y + row.to(tl.int64) * OUT_STRIDE
        if length <= TOPK:
            direct = tl.arange(0, TOPK)
            tl.store(destination + direct, direct, direct < length)
        else:
            source = X + row.to(tl.int64) * STRIDE
            if SHORT_ROW:
                # Keep the keys in registers across the threshold reductions.
                indices = tl.arange(0, BLOCK)
                valid = indices < length
                keys = _ordered(tl.load(source + indices, valid, other=0))
                if BLOCK >= 4096:
                    threshold, exact = _short_rank_threshold(source, keys, valid, length, TOPK)
                else:
                    threshold, exact = _rank_threshold(keys, valid, TOPK)
                _emit_topk(destination, keys, indices, valid, threshold, exact, TOPK)
            else:
                _select_long_row(source, destination, length, TOPK, BLOCK)


@triton.jit
def _sample_cutoff(
    X,
    LENGTHS,
    LIVE,
    CUTOFF,
    COUNT,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    SAMPLES: tl.constexpr,
):
    local = tl.program_id(0)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        tl.store(COUNT + local, 0)
        if length > TOPK:
            mean, std = _sample_moments(X + row.to(tl.int64) * STRIDE, length, SAMPLES, False)
            # A normal-tail estimate is only a hint to collect candidates.
            # Their count is checked before any result is accepted.
            fraction = tl.minimum(0.495, 2.0 * TOPK / length.to(tl.float32))
            tl.store(CUTOFF + local, _ordered(mean + std * _normal_quantile(fraction)))


@triton.jit
def _gather_candidates(
    X,
    LENGTHS,
    LIVE,
    CUTOFF,
    COUNT,
    CANDIDATES,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile, local = tl.program_id(0), tl.program_id(1)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        start = tile * BLOCK
        if (length > TOPK) & (start < length):
            indices = start + tl.arange(0, BLOCK)
            valid = indices < length
            keys = _ordered(tl.load(X + row.to(tl.int64) * STRIDE + indices, valid, other=0))
            selected = valid & (keys >= tl.load(CUTOFF + local))
            count = tl.sum(selected.to(tl.int32), 0)
            if count > 0:
                base = tl.atomic_add(COUNT + local, count, sem="relaxed")
                rank = base + tl.cumsum(selected.to(tl.int32), 0) - 1
                pairs = (keys.to(tl.uint64) << 32) | indices.to(tl.uint64)
                tl.store(
                    CANDIDATES + local.to(tl.int64) * CAPACITY + rank,
                    pairs,
                    selected & (rank < CAPACITY),
                )


@triton.jit
def _select_candidates(
    X,
    LENGTHS,
    LIVE,
    COUNT,
    CANDIDATES,
    Y,
    row_base,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    CAPACITY: tl.constexpr,
    FALLBACK_BLOCK: tl.constexpr,
):
    local = tl.program_id(0)
    row = row_base + local
    if row < tl.load(LIVE):
        length = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), WIDTH)
        destination = Y + row.to(tl.int64) * OUT_STRIDE
        if length <= TOPK:
            direct = tl.arange(0, TOPK)
            tl.store(destination + direct, direct, direct < length)
        else:
            count = tl.load(COUNT + local)
            if (count >= TOPK) & (count <= CAPACITY):
                slots = tl.arange(0, CAPACITY)
                valid = slots < count
                pairs = tl.load(CANDIDATES + local.to(tl.int64) * CAPACITY + slots, valid, other=0)
                keys = (pairs >> 32).to(tl.uint32)
                indices = pairs.to(tl.int32)
                threshold, exact = _rank_threshold(keys, valid, TOPK)
                _emit_topk(destination, keys, indices, valid, threshold, exact, TOPK)
            else:
                # An underfull sample or a truncated candidate buffer can never
                # be used to emit a partial answer.
                source = X + row.to(tl.int64) * STRIDE
                _select_long_row(source, destination, length, TOPK, FALLBACK_BLOCK)


_SHORT_ROW_WIDTH = 8192
_FALLBACK_BLOCK = 4096
_MAX_WORKSPACE_ROWS = 128
_MAX_TOPK = 2048
_CANDIDATE_MULTIPLIER = 4


def _scratch_bytes(capacity):
    return 8 * capacity + 8


def topk_filtered_workspace_size(num_rows, max_kv_len):
    if max_kv_len <= _SHORT_ROW_WIDTH or num_rows == 0:
        return 4, 4
    rows = min(num_rows, _MAX_WORKSPACE_ROWS)
    return 4, rows * _scratch_bytes(_MAX_TOPK * _CANDIDATE_MULTIPLIER)


def topk_filtered_min_workspace_size(max_kv_len):
    return 4


def topk_filtered_peak_workspace_size(max_kv_len):
    return topk_filtered_workspace_size(_MAX_WORKSPACE_ROWS, max_kv_len)[1]


def topk_filtered_async(logits, ke, output, topk, num_valid_rows, workspace):
    rows = ke.numel()
    if not rows:
        return
    width = logits.shape[1]
    stride, out_stride = logits.stride(0), output.stride(0)
    short = width <= _SHORT_ROW_WIDTH
    capacity = topk * _CANDIDATE_MULTIPLIER
    pool = 0
    if not short and workspace is not None and workspace.data_ptr() % 8 == 0:
        pool = min(rows, _MAX_WORKSPACE_ROWS, workspace.numel() // _scratch_bytes(capacity))

    with torch.cuda.device(logits.device):
        if not pool:
            block = triton.next_power_of_2(max(width, 1)) if short else _FALLBACK_BLOCK
            _select_kernel[(rows,)](
                logits,
                ke,
                num_valid_rows,
                output,
                width,
                stride,
                out_stride,
                topk,
                block,
                short,
                num_warps=16 if short and block >= 4096 else 4,
            )
            return

        workspace = workspace.view(-1)
        pairs_bytes = pool * capacity * 8
        candidates = workspace[:pairs_bytes].view(torch.uint64)
        cutoff = workspace[pairs_bytes : pairs_bytes + pool * 4].view(torch.uint32)
        count = workspace[pairs_bytes + pool * 4 : pairs_bytes + pool * 8].view(torch.int32)
        block = 512
        for row_base in range(0, rows, pool):
            active = min(pool, rows - row_base)
            _sample_cutoff[(active,)](
                logits,
                ke,
                num_valid_rows,
                cutoff,
                count,
                row_base,
                width,
                stride,
                topk,
                1024,
                num_warps=4,
            )
            _gather_candidates[(triton.cdiv(width, block), active)](
                logits,
                ke,
                num_valid_rows,
                cutoff,
                count,
                candidates,
                row_base,
                width,
                stride,
                topk,
                capacity,
                block,
                num_warps=1,
            )
            _select_candidates[(active,)](
                logits,
                ke,
                num_valid_rows,
                count,
                candidates,
                output,
                row_base,
                width,
                stride,
                out_stride,
                topk,
                capacity,
                _FALLBACK_BLOCK,
                num_warps=8,
            )
