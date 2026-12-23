# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend providers for the VDN window softmax branch."""

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan, windowed_attention

logger = init_logger(__name__)


def _window_sdk():
    try:
        from mindiesd.layers.flash_attn import validate_window_backend, vdn_window_attention
    except ImportError as exc:
        raise ImportError("VDN Laser and Eagle require MindIE-SD with vdn_window_attention") from exc
    return validate_window_backend, vdn_window_attention


def prepare_vdn_npu_provider(provider: str, head_size: int, sparsity: float) -> None:
    """Check operator registration before CANN takes its registry snapshot."""
    validate, _ = _window_sdk()
    validate(provider, sparsity, 1.0, head_size)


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

    _, execute = _window_sdk()
    protected = [(0, window.video_start), (window.video_end, window.used)]
    protected.extend(window.frame_rows(frame) for frame in window.dense_column_frames)
    return execute(
        query[0],
        key[0],
        value[0],
        window_plan(window, query.device),
        window.used,
        backend=provider,
        scale=softmax_scale,
        laser_input_scale=laser_input_scale,
        sparsity=sparsity,
        frame_size=window.tokens_per_frame,
        video_start=window.video_start,
        protected_columns=protected,
    ).unsqueeze(0)
