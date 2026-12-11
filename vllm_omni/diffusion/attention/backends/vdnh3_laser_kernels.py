# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Tiled layout and dtype conversion for Ascend Laser attention."""

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _prepare_laser_banks(
        key,
        value,
        key_bank,
        value_bank,
        key_inverse,
        value_inverse,
        KEY_ROW: tl.constexpr,
        KEY_HEAD: tl.constexpr,
        VALUE_ROW: tl.constexpr,
        VALUE_HEAD: tl.constexpr,
        HEADS: tl.constexpr,
        USED: tl.constexpr,
        PADDED: tl.constexpr,
        ROW_TILE: tl.constexpr,
        HEAD_TILE: tl.constexpr,
    ):
        row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        head = tl.program_id(1) * HEAD_TILE + tl.arange(0, HEAD_TILE)
        channel = tl.arange(0, 128)
        source_valid = (row[:, None, None] < USED) & (head[None, :, None] < HEADS)
        target = (head[:, None, None] * PADDED + row[None, :, None]) * 128 + channel[None, None, :]
        target_valid = (head[:, None, None] < HEADS) & (row[None, :, None] < PADDED)

        key_indices = row[:, None, None] * KEY_ROW + head[None, :, None] * KEY_HEAD + channel[None, None, :]
        key_scaled = (tl.load(key + key_indices, source_valid, other=0).to(tl.float32) * key_inverse).to(tl.bfloat16)
        tl.store(key_bank + target, tl.permute(key_scaled, (1, 0, 2)), target_valid)

        value_indices = row[:, None, None] * VALUE_ROW + head[None, :, None] * VALUE_HEAD + channel[None, None, :]
        value_scaled = (tl.load(value + value_indices, source_valid, other=0).to(tl.float32) * value_inverse).to(
            tl.bfloat16
        )
        tl.store(value_bank + target, tl.permute(value_scaled.to(tl.float16), (1, 0, 2)), target_valid)

    @triton.jit
    def _prepare_query(
        source,
        destination,
        inverse_scale,
        start,
        ROW_STRIDE: tl.constexpr,
        HEAD_STRIDE: tl.constexpr,
        ROWS: tl.constexpr,
        PADDED_ROWS: tl.constexpr,
        HEADS: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        ROW_TILE: tl.constexpr,
    ):
        row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        head = tl.arange(0, HEAD_TILE)
        channel = tl.arange(0, 128)
        source_offset = (
            (start + row[:, None, None]) * ROW_STRIDE + head[None, :, None] * HEAD_STRIDE + channel[None, None, :]
        )
        source_valid = (row[:, None, None] < ROWS) & (head[None, :, None] < HEADS)
        q = tl.load(source + source_offset, source_valid, other=0).to(tl.float32)
        packed = tl.permute((q * inverse_scale).to(tl.bfloat16), (1, 0, 2))
        offset = (head[:, None, None] * PADDED_ROWS + row[None, :, None]) * 128 + channel[None, None, :]
        target_valid = (head[:, None, None] < HEADS) & (row[None, :, None] < PADDED_ROWS)
        tl.store(destination + offset, packed, target_valid)

    @triton.jit
    def _restore_tiled(
        source,
        destination,
        scale,
        start_row,
        REAL_ROWS: tl.constexpr,
        PADDED_ROWS: tl.constexpr,
        HEADS: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        ROW_TILE: tl.constexpr,
    ):
        head = tl.arange(0, HEAD_TILE)
        row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        channel = tl.arange(0, 128)
        src = (head[:, None, None] * PADDED_ROWS + row[None, :, None]) * 128 + channel[None, None, :]
        source_mask = (head[:, None, None] < HEADS) & (row[None, :, None] < REAL_ROWS)
        tile = tl.load(source + src, source_mask, other=0).to(tl.float32)
        tile = tl.permute((tile * scale).to(tl.bfloat16), (1, 0, 2))
        dst = ((start_row + row[:, None, None]) * HEADS + head[None, :, None]) * 128 + channel[None, None, :]
        target_mask = (row[:, None, None] < REAL_ROWS) & (head[None, :, None] < HEADS)
        tl.store(destination + dst, tile, target_mask)


def split_key_value(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return packed[:1].view(torch.bfloat16), packed[1:].view(torch.float16)


def _exact_scale(scale: float) -> bool:
    return 1 <= scale <= 2**64 and math.frexp(scale)[0] == 0.5


def _supports_strided_kernel(tensor: torch.Tensor) -> bool:
    import torch_npu

    get_npu_format = getattr(torch_npu, "get_npu_format", None)
    return (
        get_npu_format is not None
        and get_npu_format(tensor) in (0, 2)
        and all(stride > 0 for stride in tensor.stride())
        and sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)) < 2**31
    )


def pack_key_value(
    key: torch.Tensor,
    value: torch.Tensor,
    used: int,
    padded: int,
    key_scale: float,
    value_scale: float,
) -> torch.Tensor | None:
    """Store BF16 K and FP16 V bit patterns in one buffer for a shared gather."""
    if not (
        HAS_TRITON
        and _exact_scale(key_scale)
        and _exact_scale(value_scale)
        and key.stride(-1) == value.stride(-1) == 1
        and _supports_strided_kernel(key)
        and _supports_strided_kernel(value)
    ):
        return None
    heads, dim = key.shape[2:]
    if not 0 < heads * padded * dim < 2**31:
        return None

    packed = torch.empty((2, heads, padded, dim), dtype=torch.int16, device=key.device)
    key_bank, value_bank = split_key_value(packed)
    row_tile = 16
    head_tile = triton.next_power_of_2(min(heads, 8))
    _prepare_laser_banks[(triton.cdiv(padded, row_tile), triton.cdiv(heads, head_tile))](
        key,
        value,
        key_bank,
        value_bank,
        1.0 / key_scale,
        1.0 / value_scale,
        *key.stride()[1:3],
        *value.stride()[1:3],
        heads,
        used,
        padded,
        row_tile,
        head_tile,
    )
    return packed


def pack_query(source: torch.Tensor, start: int, stop: int, padded_rows: int, scale: float) -> torch.Tensor | None:
    heads, dim = source.shape[2:]
    if not (
        HAS_TRITON
        and 1 <= heads <= 8
        and heads * padded_rows * dim < 2**31
        and source.stride(-1) == 1
        and _exact_scale(scale)
        and _supports_strided_kernel(source)
    ):
        return None
    result = torch.empty((1, heads, padded_rows, dim), dtype=source.dtype, device=source.device)
    row_tile = 16
    _prepare_query[(triton.cdiv(padded_rows, row_tile),)](
        source,
        result,
        1.0 / scale,
        start,
        source.stride(1),
        source.stride(2),
        stop - start,
        padded_rows,
        heads,
        triton.next_power_of_2(heads),
        row_tile,
    )
    return result


def restore_output(result: torch.Tensor, output: torch.Tensor, start: int, stop: int, scale: float) -> bool:
    count = stop - start
    heads, dim = output.shape[2:]
    if not (
        HAS_TRITON
        and 1 <= heads <= 8
        and output.numel() < 2**31
        and result.numel() < 2**31
        and result.ndim == 4
        and result.shape[:2] == (1, heads)
        and result.shape[-1] == dim
        and result.shape[2] >= count
        and result.dtype in (torch.bfloat16, torch.float16)
        and result.is_contiguous()
        and output.is_contiguous()
        and _supports_strided_kernel(result)
        and _supports_strided_kernel(output)
    ):
        return False
    row_tile = 16
    _restore_tiled[(triton.cdiv(count, row_tile),)](
        result, output, scale, start, count, result.shape[2], heads, triton.next_power_of_2(heads), row_tile
    )
    return True
