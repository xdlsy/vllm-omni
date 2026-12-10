# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Prepare aligned Laser K and V and store their bit patterns in one bank."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_laser_banks(
    key,
    value,
    key_bank,
    value_bank,
    key_inverse,
    value_inverse,
    KEY_BATCH: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_HEAD: tl.constexpr,
    VALUE_BATCH: tl.constexpr,
    VALUE_ROW: tl.constexpr,
    VALUE_HEAD: tl.constexpr,
    HEADS: tl.constexpr,
    USED: tl.constexpr,
    PADDED: tl.constexpr,
    ROW_TILE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    SPECULATIVE: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    head = tl.program_id(1) * HEAD_TILE + tl.arange(0, HEAD_TILE)
    channel = tl.arange(0, 128)
    source_valid = (row[:, None, None] < USED) & (head[None, :, None] < HEADS)
    target = ((batch * HEADS + head[:, None, None]) * PADDED + row[None, :, None]) * 128 + channel[None, None, :]
    target_valid = (head[:, None, None] < HEADS) & (row[None, :, None] < PADDED)

    key_indices = (
        batch * KEY_BATCH + row[:, None, None] * KEY_ROW + head[None, :, None] * KEY_HEAD + channel[None, None, :]
    )
    key_scaled = (tl.load(key + key_indices, source_valid, other=0).to(tl.float32) * key_inverse).to(tl.bfloat16)
    tl.store(key_bank + target, tl.permute(key_scaled, (1, 0, 2)), target_valid)

    value_indices = (
        batch * VALUE_BATCH + row[:, None, None] * VALUE_ROW + head[None, :, None] * VALUE_HEAD + channel[None, None, :]
    )
    value_scaled = (tl.load(value + value_indices, source_valid, other=0).to(tl.float32) * value_inverse).to(
        tl.bfloat16
    )
    if SPECULATIVE:
        numeric = value_scaled.to(tl.float32)
        numeric = tl.where(numeric == numeric, numeric, 0.0)
        numeric = tl.where(numeric < -32768.0, -32768.0, numeric)
        numeric = tl.where(numeric > 32768.0, 32768.0, numeric)
        value_scaled = numeric.to(tl.bfloat16)
    tl.store(value_bank + target, tl.permute(value_scaled.to(tl.float16), (1, 0, 2)), target_valid)


def split_banks(packed):
    batch = packed.shape[0] // 2
    return packed[:batch].view(torch.bfloat16), packed[batch:].view(torch.float16)


def _exact_scale(scale):
    return 1 <= scale <= 2**64 and math.frexp(scale)[0] == 0.5


def _offset_fits(shape, strides):
    return sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True)) < 2**31


def prepare_joint_banks(key, value, used, padded, key_scale, value_scale, *, speculative, row_tile=None):
    if not (
        key.device.type == "npu"
        and key.device == value.device
        and key.dtype == value.dtype == torch.bfloat16
        and key.ndim == 4
        and key.shape == value.shape
        and min(key.shape) > 0
        and key.shape[-1] == 128
        and key.stride(-1) == value.stride(-1) == 1
        and all(stride > 0 for tensor in (key, value) for stride in tensor.stride())
        and 0 < used <= key.shape[1]
        and used <= padded
        and padded % 256 == 0
        and _exact_scale(key_scale)
        and _exact_scale(value_scale)
    ):
        return None
    batch, _, heads, dim = key.shape
    from torch_npu import get_npu_format

    if (
        any(
            get_npu_format(tensor) not in (0, 2) or not _offset_fits((batch, used, heads, dim), tensor.stride())
            for tensor in (key, value)
        )
        or batch * heads * padded * dim > 2**31
    ):
        return None
    head_tile = triton.next_power_of_2(min(heads, 8))
    if row_tile is None:
        # Speculative clamping needs more FP32 temporaries in the vector buffer.
        row_tile = min(16, 64 // head_tile) if speculative else 16
    packed = torch.empty((2 * batch, heads, padded, dim), dtype=torch.int16, device=key.device)
    key_bank, value_bank = split_banks(packed)
    _prepare_laser_banks[(triton.cdiv(padded, row_tile), triton.cdiv(heads, head_tile), batch)](
        key,
        value,
        key_bank,
        value_bank,
        1.0 / key_scale,
        1.0 / value_scale,
        *key.stride()[:3],
        *value.stride()[:3],
        heads,
        used,
        padded,
        row_tile,
        head_tile,
        speculative,
    )
    return packed
