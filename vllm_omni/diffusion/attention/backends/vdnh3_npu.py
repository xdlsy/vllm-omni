# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapt one packed VDN window to the MindIE-SD API."""

import torch

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan


def _window_sdk():
    try:
        from mindiesd.layers.flash_attn import resolve_vdn_backends, vdn_window_attention
    except ImportError as exc:
        raise ImportError(
            "VDN on Ascend requires MindIE-SD with resolve_vdn_backends and vdn_window_attention"
        ) from exc
    return resolve_vdn_backends, vdn_window_attention


def prepare_vdn_npu_provider(
    provider: str | None,
    head_size: int,
    sparsity: float,
) -> tuple[str, float]:
    """Resolve the native window before CANN takes its registry snapshot."""
    resolve, _ = _window_sdk()
    policy = resolve(
        window_backend=provider,
        head_dim=head_size,
        sparsity=sparsity,
        is_npu=True,
    )
    return policy.window_backend, policy.sparsity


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

    _, execute = _window_sdk()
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
        window=window,
    ).unsqueeze(0)
