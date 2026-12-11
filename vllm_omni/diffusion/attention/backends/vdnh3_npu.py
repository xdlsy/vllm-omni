# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend providers for the VDN window softmax branch."""

import logging
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan, windowed_attention
from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import _pool

logger = init_logger(__name__)
_LASER_ALIGNMENT = 256
_LASER_FULL_LENGTH = 2**31 - 1
_LASER_MAX_RETRIES = 4
_LASER_JOINT_BANK_MIN_BYTES = 16 * 2**20
_EAGLE_BLOCK_SIZE = 128


def _mindie_ops():
    try:
        from mindiesd.layers import _custom_ops
    except ImportError as exc:
        raise ImportError("VDN Laser and Eagle BSA require MindIE-SD with Ascend custom operators") from exc
    return _custom_ops


def prepare_vdn_npu_provider(provider: str) -> None:
    """Register the selected MindIE-SD operator before CANN takes its registry snapshot."""
    if provider == "laser":
        from vllm_omni.platforms.npu import is_a5

        if is_a5():
            raise ValueError("VDN Laser is unavailable on Ascend A5. Select the flash_attn provider.")
    try:
        ops = _mindie_ops()
    except (ImportError, OSError) as exc:
        raise ImportError(f"VDNH3_ATTN provider {provider!r} requires a compatible MindIE-SD build") from exc
    operator = "laser_attention" if provider == "laser" else "eagle_block_sparse_attention"
    if not callable(getattr(ops, operator, None)):
        raise ImportError(f"VDNH3_ATTN provider {provider!r} requires MindIE-SD operator {operator}")


@lru_cache(maxsize=16)
def _padded_laser_plan(
    window: VDNLayout, device: torch.device
) -> tuple[tuple[int, int, torch.Tensor | None, int], ...]:
    groups = []
    for start, stop, indices in window_plan(window, device):
        rows = window.used if indices is None else indices.numel()
        padding = -rows % _LASER_ALIGNMENT
        if indices is not None and padding:
            indices = F.pad(indices, (0, padding), value=window.used)
        groups.append((start, stop, indices, padding))
    return tuple(groups)


def _laser_window(query, key, value, window, scale, input_scale):
    if query.shape[-1] != 128:
        raise ValueError("VDN Laser requires head dimension 128")
    if not math.isfinite(input_scale) or input_scale < 1:
        raise ValueError("VDN Laser requires a finite input scale >= 1")
    kernels = None
    if query.device.type == "npu":
        from mindiesd.utils.get_platform import is_a5_device

        if is_a5_device():
            raise ValueError("VDN Laser is unavailable on Ascend A5. Select the flash_attn provider.")
        from . import vdnh3_laser_kernels

        kernels = vdnh3_laser_kernels
    laser_attention = _mindie_ops().laser_attention

    used_value = value[:, : window.used]
    peak = used_value.abs().amax().item()
    if not math.isfinite(peak):
        raise FloatingPointError("VDN Laser received non-finite V in the valid prefix")
    value_scale = max(input_scale, 2.0 ** math.ceil(math.log2(max(peak / 32768, 1.0))))

    plan = _padded_laser_plan(window, query.device)
    dense_padding = -window.used % _LASER_ALIGNMENT
    bank_padding = dense_padding
    if not dense_padding and any(indices is not None and padding for _, _, indices, padding in plan):
        bank_padding = _LASER_ALIGNMENT
    bank_bytes = used_value.numel() * used_value.element_size()
    packed = None
    if kernels is not None and bank_bytes >= _LASER_JOINT_BANK_MIN_BYTES:
        packed = kernels.pack_key_value(key, value, window.used, window.used + bank_padding, input_scale, value_scale)
    if kernels is not None and packed is not None:
        key_bank, value_bank = kernels.split_key_value(packed)
    else:
        key_bank = (key[:, : window.used] / input_scale).transpose(1, 2)
        value_bank = (used_value / value_scale).transpose(1, 2).to(torch.float16)
        key_bank = F.pad(key_bank, (0, 0, 0, bank_padding)).contiguous()
        value_bank = F.pad(value_bank, (0, 0, 0, bank_padding)).contiguous()

    dense_key, dense_value = key_bank, value_bank
    if bank_padding != dense_padding and any(indices is None for _, _, indices, _ in plan):
        dense_rows = window.used + dense_padding
        dense_key = key_bank[:, :, :dense_rows].contiguous()
        dense_value = value_bank[:, :, :dense_rows].contiguous()

    output = torch.zeros_like(query, memory_format=torch.contiguous_format)
    base_score_scale = scale * input_scale * input_scale

    def run_group(start, stop, indices, kv_padding, attempt):
        query_scale = 2**attempt
        score_scale = base_score_scale * query_scale
        if not 0 < score_scale <= torch.finfo(torch.float16).max:
            raise FloatingPointError(f"VDN Laser score scale exceeds the FP16 range for Q rows [{start}, {stop})")

        if indices is None:
            key_slice, value_slice = dense_key, dense_value
        elif kernels is not None and packed is not None:
            key_slice, value_slice = kernels.split_key_value(packed.index_select(2, indices))
        else:
            key_slice, value_slice = key_bank.index_select(2, indices), value_bank.index_select(2, indices)

        query_padding = (start - stop) % _LASER_ALIGNMENT
        query_slice = None
        if kernels is not None:
            query_slice = kernels.pack_query(query, start, stop, stop - start + query_padding, input_scale)
        if query_slice is None:
            query_slice = (query[:, start:stop] / input_scale).transpose(1, 2)
            query_slice = F.pad(query_slice, (0, 0, 0, query_padding)).contiguous()
        if attempt:
            query_slice = query_slice / query_scale
        _, result = laser_attention(
            query_slice,
            key_slice,
            value_slice,
            scale_value=score_scale,
            head_num=query_slice.shape[1],
            input_layout="BNSD",
            pre_tokens=kv_padding or _LASER_FULL_LENGTH,
        )
        if kernels is None or not kernels.restore_output(result, output, start, stop, value_scale):
            restored = (result[:, :, : stop - start].float() * value_scale).to(query.dtype)
            output[:, start:stop] = restored.transpose(1, 2)

    for group in plan:
        run_group(*group, attempt=0)
    if torch.isfinite(output).all().item():
        return output

    for group in plan:
        start, stop, _, _ = group
        if torch.isfinite(output[:, start:stop]).all().item():
            continue
        for attempt in range(1, _LASER_MAX_RETRIES + 1):
            run_group(*group, attempt=attempt)
            if torch.isfinite(output[:, start:stop]).all().item():
                break
        else:
            raise FloatingPointError(f"VDN Laser produced non-finite output for Q rows [{start}, {stop})")
    return output


def _eagle_mask(query, key, key_rows, start, window, scale, sparsity):
    block = _EAGLE_BLOCK_SIZE
    q_blocks, kv_blocks = math.ceil(query.shape[1] / block), math.ceil(key.shape[1] / block)
    if not sparsity or key_rows is None:
        return torch.ones((1, query.shape[2], q_blocks, kv_blocks), dtype=torch.int8, device=query.device)

    q_pool, k_pool = _pool(query, block), _pool(key, block)
    scores = (torch.einsum("bqhd,bkhd->bhqk", q_pool, k_pool) * scale).softmax(dim=-1)
    keep = math.ceil(kv_blocks * (1 - sparsity))
    threshold = scores.topk(keep, dim=-1).values[..., -1:]
    selected = scores >= threshold

    protected = (key_rows < window.video_start) | (key_rows >= window.video_end)
    for frame in window.dense_column_frames:
        left, right = window.frame_rows(frame)
        protected |= (key_rows >= left) & (key_rows < right)
    protected_cols = F.pad(protected, (0, (-len(key_rows)) % block)).view(kv_blocks, block).any(dim=-1)

    q_first = start + torch.arange(0, query.shape[1], block, device=query.device)
    q_last = (q_first + block - 1).clamp(max=start + query.shape[1] - 1)
    frame_size = window.tokens_per_frame
    left = ((q_first - window.video_start) // frame_size) * frame_size + window.video_start
    right = ((q_last - window.video_start) // frame_size + 1) * frame_size + window.video_start
    k_first = key_rows[::block]
    k_last = key_rows[(torch.arange(1, kv_blocks + 1, device=query.device) * block - 1).clamp(max=len(key_rows) - 1)]
    local = (k_first[None, :] < right[:, None]) & (k_last[None, :] >= left[:, None])
    protected_blocks = local | protected_cols[None, :]
    selected |= protected_blocks[None, None]
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "VDN Eagle Q rows [%d, %d): protected=%d/%d blocks, actual sparsity=%.3f",
            start,
            start + query.shape[1],
            protected_blocks.sum().item(),
            protected_blocks.numel(),
            1 - selected.float().mean().item(),
        )
    return selected.to(torch.int8).contiguous()


def _eagle_window(query, key, value, window, scale, sparsity):
    if not 0 <= sparsity < 1:
        raise ValueError("VDN Eagle requires a sparsity in [0, 1)")
    eagle_attention = _mindie_ops().eagle_block_sparse_attention
    out = torch.zeros_like(query)
    key, value = key[:, : window.used], value[:, : window.used]
    for start, stop, indices in window_plan(window, query.device):
        q = query[:, start:stop]
        k = key if indices is None else key.index_select(1, indices)
        v = value if indices is None else value.index_select(1, indices)
        mask = _eagle_mask(q, k, indices, start, window, scale, sparsity)
        result, _ = eagle_attention(
            q[0].contiguous(),
            k[0].contiguous(),
            v[0].contiguous(),
            block_sparse_mask=mask,
            block_shape=[_EAGLE_BLOCK_SIZE, _EAGLE_BLOCK_SIZE],
            q_input_layout="TND",
            kv_input_layout="TND",
            num_key_value_heads=k.shape[2],
            scale_value=scale,
            actual_seq_lengths=[q.shape[1]],
            actual_seq_lengths_kv=[k.shape[1]],
        )
        out[:, start:stop] = result.unsqueeze(0)
    return out


def vdn_window_attention_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: VDNLayout,
    *,
    provider: str,
    softmax_scale: float,
    laser_input_scale: float = 1.0,
    sparsity: float = 0.0,
) -> torch.Tensor:
    """Apply the VDN window to one packed BSND request."""
    if (
        query.ndim != 4
        or query.shape[0] != 1
        or query.shape != key.shape
        or query.shape != value.shape
        or not 0 < window.used <= query.shape[1]
    ):
        raise ValueError("VDNH3_ATTN on NPU expects one packed BSND document with matching Q/K/V shapes")
    if any(t.dtype != torch.bfloat16 or t.device != query.device for t in (query, key, value)):
        raise ValueError("VDNH3_ATTN on NPU requires BF16 Q/K/V on the same device")

    if provider == "flash_attn":

        def attend(q, k, v):
            logger.debug("VDN Flash BSND Q/KV lengths: %d/%d", q.shape[1], k.shape[1])
            return FlashAttentionImpl._npu_fusion_attention(
                q, k, v, atten_mask=None, sparse_mode=0, softmax_scale=softmax_scale
            )

        return windowed_attention(query, key, value, window, attend)
    if provider == "laser":
        return _laser_window(query, key, value, window, softmax_scale, laser_input_scale)
    if provider == "eagle_bsa":
        return _eagle_window(query, key, value, window, softmax_scale, sparsity)
    raise ValueError(f"Unsupported VDN NPU provider {provider!r}")
