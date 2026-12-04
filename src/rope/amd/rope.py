# Copyright (C) 2026 Tencent.
# Copyright 2026, The FlagOS Contributors.

import torch
import triton
import triton.language as tl


# RMSNorm over one 128-wide head held as two 64-wide halves, so the weight for
# the second half sits 64 elements further on.
@triton.jit
def _norm_pair(first, second, weight, offsets):
    inv = tl.rsqrt(tl.sum(first * first + second * second, 1) / 128 + 1e-6)
    first = first * inv[:, None] * tl.load(weight + offsets)[None, :]
    second = second * inv[:, None] * tl.load(weight + offsets + 64)[None, :]
    return first, second


@triton.jit
def _store_pair(destination, first, second, offsets):
    tl.store(destination[:, None] + offsets[None, :], first)
    tl.store(destination[:, None] + offsets[None, :] + 64, second)


# Head groups reuse the token's request metadata and RoPE coefficients. The
# programs after the token groups clear the unused tail of each last block.
@triton.jit
def _rope_kernel(
    QKV,
    COS_SIN,
    LENGTHS,
    QINDEX,
    BLOCK_IDS,
    Q_WEIGHT,
    K_WEIGHT,
    Q,
    KCACHE,
    VCACHE,
    OUT_K,
    OUT_V,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    TAIL_TILE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    POLICY: tl.constexpr,
    SEPARATE_K: tl.constexpr,
    SEPARATE_V: tl.constexpr,
):
    groups: tl.constexpr = (Q_HEADS + KV_HEADS) // HEAD_TILE
    program = tl.program_id(0)
    if program >= ROWS * groups:
        tail = program - ROWS * groups
        request = tail // TAIL_SPLITS
        length = tl.load(LENGTHS + request)
        used = (length - 1) % BLOCK_SIZE + 1
        if (length > 0) & (used < BLOCK_SIZE):
            physical = tl.load(
                BLOCK_IDS + request.to(tl.int64) * MAX_BLOCKS + (length - 1) // BLOCK_SIZE
            ).to(tl.int64)
            page_width: tl.constexpr = KV_HEADS * 128
            first = used * page_width + (tail % TAIL_SPLITS) * TAIL_TILE
            for start in range(first, BLOCK_SIZE * page_width, TAIL_SPLITS * TAIL_TILE):
                idx = start + tl.arange(0, TAIL_TILE)
                tl.store(KCACHE + physical * K_STRIDE + idx, 0, idx < BLOCK_SIZE * page_width)
                tl.store(VCACHE + physical * V_STRIDE + idx, 0, idx < BLOCK_SIZE * page_width)
    else:
        row = program // groups
        first_head = program % groups * HEAD_TILE
        heads = first_head + tl.arange(0, HEAD_TILE)
        is_query = first_head < Q_HEADS
        # Find the request owning this row: the last QINDEX entry at or below it.
        lo = tl.full((), 0, tl.int32)
        hi = tl.full((), REQUESTS + 1, tl.int32)
        while lo < hi:
            mid = (lo + hi) // 2
            boundary = tl.load(QINDEX + mid)
            lo = tl.where(boundary <= row, mid + 1, lo)
            hi = tl.where(boundary <= row, hi, mid)
        request = lo - 1
        if request >= 0 and request < REQUESTS:
            length = tl.load(LENGTHS + request)
            if length > 0:
                position = row + length - tl.load(QINDEX + request + 1)
                if position >= 0:
                    offsets = tl.arange(0, 64)
                    input_offset = row.to(tl.int64) * (Q_HEADS + 2 * KV_HEADS) * 128
                    source = QKV + input_offset + heads[:, None] * 128 + offsets[None, :]
                    first = tl.load(source).to(tl.float32)
                    second = tl.load(source + 64).to(tl.float32)
                    if POLICY != 0:
                        weight = tl.where(is_query, Q_WEIGHT, K_WEIGHT)
                    if POLICY == 2:
                        first, second = _norm_pair(first, second, weight, offsets)
                    # NeoX pairing: element i rotates against element i + 64.
                    cosine = tl.load(COS_SIN + position.to(tl.int64) * 128 + offsets)
                    sine = tl.load(COS_SIN + position.to(tl.int64) * 128 + offsets + 64)
                    rotated_first = first * cosine[None, :] - second * sine[None, :]
                    second = second * cosine[None, :] + first * sine[None, :]
                    first = rotated_first
                    if POLICY == 1:
                        first, second = _norm_pair(first, second, weight, offsets)
                    if is_query:
                        _store_pair(
                            Q + (row.to(tl.int64) * Q_HEADS + heads) * 128, first, second, offsets
                        )
                    else:
                        kv_heads = heads - Q_HEADS
                        if not SEPARATE_K or not SEPARATE_V:
                            physical = tl.load(
                                BLOCK_IDS
                                + request.to(tl.int64) * MAX_BLOCKS
                                + position // BLOCK_SIZE
                            ).to(tl.int64)
                            kv_offset = (position % BLOCK_SIZE * KV_HEADS + kv_heads) * 128
                        row_offset = (row.to(tl.int64) * KV_HEADS + kv_heads) * 128
                        if SEPARATE_K:
                            _store_pair(OUT_K + row_offset, first, second, offsets)
                        else:
                            _store_pair(
                                KCACHE + physical * K_STRIDE + kv_offset, first, second, offsets
                            )
                        vi = tl.arange(0, 128)
                        value = tl.load(
                            QKV
                            + input_offset
                            + (Q_HEADS + KV_HEADS + kv_heads[:, None]) * 128
                            + vi[None, :]
                        )
                        if SEPARATE_V:
                            destination = OUT_V + row_offset
                        else:
                            destination = VCACHE + physical * V_STRIDE + kv_offset
                        tl.store(destination[:, None] + vi[None, :], value)


def rope_norm_store_kv_async(
    kcache,
    vcache,
    qkv,
    cos_sin,
    num_seqlen_per_req,
    q_index,
    kvcache_indices,
    q_norm_weight,
    k_norm_weight,
    q,
    out_k,
    out_v,
    qk_norm_policy,
):
    rows = qkv.shape[0]
    requests = num_seqlen_per_req.shape[0]
    q_heads = q.shape[1]
    kv_heads = kcache.shape[2]
    if requests:
        head_tile = 4 if kv_heads == 8 else 1
        groups = (q_heads + kv_heads) // head_tile
        # Split the wide cache tails when too few requests can fill the GPU.
        tail_splits = (
            min(16, triton.cdiv(kcache.shape[1] * kv_heads * 128, 4096))
            if kv_heads == 8 and requests <= 16
            else 1
        )
        tail_tile = 4096 if tail_splits > 1 else 512
        with torch.cuda.device(qkv.device):
            _rope_kernel[(rows * groups + requests * tail_splits,)](
                qkv,
                cos_sin,
                num_seqlen_per_req,
                q_index,
                kvcache_indices,
                q_norm_weight if qk_norm_policy else None,
                k_norm_weight if qk_norm_policy else None,
                q,
                kcache,
                vcache,
                out_k,
                out_v,
                rows,
                requests,
                q_heads,
                kv_heads,
                head_tile,
                tail_splits,
                tail_tile,
                kcache.shape[1],
                kvcache_indices.shape[1],
                kcache.stride(0),
                vcache.stride(0),
                qk_norm_policy,
                out_k is not None,
                out_v is not None,
                num_warps=1,
                enable_fp_fusion=False,
            )
