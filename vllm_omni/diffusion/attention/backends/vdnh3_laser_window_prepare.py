# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare indexed Laser Q and K/V from one window plan in one launch."""

import math

import torch
import triton
import triton.language as tl

_ALIGNMENT = 256
_ROW_TILE = 8
_DIM = 128
_OFFSET_LIMIT = 2**31 - _ROW_TILE * _DIM


@triton.jit
def _laser_indexed_window_prepare(
    query,
    bank,
    indices,
    q_out,
    kv_out,
    start,
    inverse_scale,
    q_batch_stride: tl.constexpr,
    q_row_stride: tl.constexpr,
    q_head_stride: tl.constexpr,
    q_rows: tl.constexpr,
    q_pad: tl.constexpr,
    kv_pad: tl.constexpr,
    bank_rows: tl.constexpr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    q_tiles: tl.constexpr,
    row_tile: tl.constexpr,
    dim: tl.constexpr,
):
    tile = tl.program_id(0)
    lane = tl.program_id(1)
    channel = tl.arange(0, dim)
    local_row = tl.arange(0, row_tile)
    if tile < q_tiles:
        row = tile * row_tile + local_row
        source = (lane // heads) * q_batch_stride + (start + row) * q_row_stride + (lane % heads) * q_head_stride
        payload = tl.load(query + source[:, None] + channel[None, :], row[:, None] < q_rows, other=0)
        q = (payload.to(tl.float32) * inverse_scale).to(tl.bfloat16)
        target = (lane * q_pad + row[:, None]) * dim + channel[None, :]
        tl.store(q_out + target, q, row[:, None] < q_pad)
    else:
        row = (tile - q_tiles) * row_tile + local_row
        valid = row < kv_pad
        index = tl.load(indices + row, valid, other=0).to(tl.int32)
        source = (lane * bank_rows + index[:, None]) * dim + channel[None, :]
        target = (lane * kv_pad + row[:, None]) * dim + channel[None, :]
        key = tl.load(bank + source, valid[:, None], other=0)
        value = tl.load(bank + source + batch * heads * bank_rows * dim, valid[:, None], other=0)
        tl.store(kv_out + target, key, valid[:, None])
        tl.store(kv_out + target + batch * heads * kv_pad * dim, value, valid[:, None])


def _is_nd(*tensors):
    device = tensors[0].device
    if device.type != "npu" or any(t.device != device for t in tensors):
        return False
    from torch_npu import get_npu_format

    return all(get_npu_format(t) in (0, 2) for t in tensors)


def prepare_indexed_laser_window(query, packed_bank, indices, start, stop, padded_q_rows, input_scale):
    """Return BNSD BF16 Q/K and FP16 V, or None before dispatch.

    Indices come from the padded window plan. Every entry, including the zero
    row used for padding, must index a row inside the joint bank.
    """
    if (
        query.ndim != 4
        or min(query.shape) <= 0
        or query.dtype != torch.bfloat16
        or query.shape[-1] != _DIM
        or query.stride(-1) != 1
        or any(s <= 0 for s in query.stride())
        or not 0 <= start < stop <= query.shape[1]
        or padded_q_rows < stop - start
        or padded_q_rows % _ALIGNMENT
        or not 1 <= input_scale <= 2**64
        or math.frexp(input_scale)[0] != 0.5
        or packed_bank.ndim != 4
        or packed_bank.dtype != torch.int16
        or not packed_bank.is_contiguous()
        or indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or not indices.is_contiguous()
        or indices.numel() == 0
        or indices.numel() % _ALIGNMENT
    ):
        return None
    batch, _, heads, dim = query.shape
    bank_rows = packed_bank.shape[2]
    kv_rows = indices.numel()
    if (
        packed_bank.shape != (2 * batch, heads, bank_rows, dim)
        or bank_rows == 0
        or packed_bank.numel() >= _OFFSET_LIMIT
        or 2 * batch * heads * kv_rows * dim >= _OFFSET_LIMIT
        or batch * heads * padded_q_rows * dim >= _OFFSET_LIMIT
        or sum((extent - 1) * stride for extent, stride in zip((batch, stop, heads, dim), query.stride(), strict=True))
        >= _OFFSET_LIMIT
        or not _is_nd(query, packed_bank, indices)
    ):
        return None

    q = query.new_empty((batch, heads, padded_q_rows, dim))
    kv = packed_bank.new_empty((2 * batch, heads, kv_rows, dim))
    q_tiles = triton.cdiv(padded_q_rows, _ROW_TILE)
    kv_tiles = triton.cdiv(kv_rows, _ROW_TILE)
    _laser_indexed_window_prepare[(q_tiles + kv_tiles, batch * heads)](
        query,
        packed_bank,
        indices,
        q,
        kv,
        start,
        1.0 / input_scale,
        *query.stride()[:3],
        stop - start,
        padded_q_rows,
        kv_rows,
        bank_rows,
        batch,
        heads,
        q_tiles,
        _ROW_TILE,
        dim,
    )
    return q, kv[:batch].view(torch.bfloat16), kv[batch:].view(torch.float16)
