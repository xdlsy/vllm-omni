# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN attention computed by MindIE-SD's ``vdn_attention``.

Omni keeps the input projection, weight loading and scheduling. The SDK resolves
both branches at startup and returns one [L, hidden] tensor on each forward.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from mindiesd.layers.flash_attn import vdn_attention
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

from vllm_omni.diffusion.attention.layer import build_attention
from vllm_omni.diffusion.distributed.parallel_state import get_sequence_parallel_world_size, get_sp_group
from vllm_omni.diffusion.layers.norm import RMSNorm

from ..minimax_h3_blocks import (
    MINIMAX_H3_LASER_INPUT_SCALE,
    MiniMaxH3AttentionBase,
    MiniMaxH3DiTArchConfig,
    _norm,
    _vdn_requires_vdnh3_candidate,
)
from ..vdnh3 import VDNConfig, _column, _replicated

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
    from vllm_omni.diffusion.attention.layer import ScheduleCandidate
    from vllm_omni.diffusion.attention.strategy import AttentionOperation


class MindIEVDN(TypedDict):
    """Shared MindIE-SD constructor arguments for the DiT blocks."""

    config: dict[str, Any]
    window_backend: str | None
    linear_backend: str | None
    streaming: bool
    parallel: dict[str, Any] | None


def sdk_config(
    config: VDNConfig, arch: Any, *, linear_backend: str | None, spec: Any, streaming: bool
) -> MindIEVDN:
    tp = get_tp_group().device_group if get_tensor_model_parallel_world_size() > 1 else None
    ulysses = get_sp_group().ulysses_group if get_sequence_parallel_world_size() > 1 else None
    return MindIEVDN(
        config=dict(
            hidden_size=arch.hidden_size,
            num_heads=arch.num_attention_heads,
            head_dim=arch.attention_head_dim,
            qk_norm_eps=arch.qk_norm_eps,
            rotary_dim=6 * arch.rope_inv_freq_len,
            scale=arch.attention_head_dim**-0.5,
            **asdict(config),
        ),
        window_backend=getattr(spec, "vdn_npu_provider", None),
        linear_backend=linear_backend,
        streaming=streaming,
        parallel=None if tp is None and ulysses is None else dict(tp_group=tp, ulysses_group=ulysses),
    )


def _layer_factory(prefix: str, quant_config: QuantizationConfig | None) -> Callable:
    """vLLM TP layers for the SDK's gates and projections; ``name`` is relative to the attention layer."""

    def factory(kind: str, in_features: int, out_features: int, *, bias: bool, name: str) -> torch.nn.Module:
        layer_prefix = f"{prefix}.{name}"
        if kind == "column":
            return _column(in_features, out_features, bias=bias, prefix=layer_prefix)
        if kind == "row":
            return RowParallelLinear(
                in_features,
                out_features,
                bias=bias,
                input_is_parallel=True,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=layer_prefix,
            )
        if kind == "replicated" and not bias:
            return _replicated(in_features, out_features, prefix=layer_prefix)
        raise ValueError(f"MindIE-SD VDN requested an unsupported {kind} layer with bias={bias}")

    def shard(param: torch.nn.Parameter, dim: int) -> None:
        """Bind the TP shard loader of a head-major parameter such as ``A_log``."""
        param.weight_loader = sharded_weight_loader(dim)

    factory.shard = shard
    return factory


class OmniVDNAttention(vdn_attention, MiniMaxH3AttentionBase):
    """Build the H3 projections and SD hybrid directly at the original checkpoint paths."""

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        runtime: MindIEVDN,
        prefix: str,
        operation: AttentionOperation | None,
        role: str,
        role_category: str,
    ) -> None:
        dim, heads = arch.attention_head_dim, arch.num_attention_heads
        factory = _layer_factory(prefix, quant_config)
        super().__init__(
            **runtime,
            laser_input_scale=MINIMAX_H3_LASER_INPUT_SCALE,
            layer_factory=factory,
            q_norm=_norm(dim, eps=arch.qk_norm_eps),
            k_norm=_norm(dim, eps=arch.qk_norm_eps),
            out_proj=factory("row", heads * dim, arch.hidden_size, bias=False, name="out_proj"),
        )
        self._prefix = prefix
        self.qkv_proj = QKVParallelLinear(
            hidden_size=arch.hidden_size,
            head_size=dim,
            total_num_heads=heads,
            total_num_kv_heads=heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            return_bias=True,
        )
        self.attention = build_attention(
            operation=operation,
            num_heads=self.local_heads,
            num_kv_heads=self.local_heads,
            head_size=dim,
            softmax_scale=dim**-0.5,
            causal=False,
            qkv_layout="BSND",
            role=role,
            role_category=role_category,
            skip_sequence_parallel=self.sp_size > 1,
            prefix=prefix,
        )
        backend = self.attention.attn_backend.get_name()
        if backend != "VDNH3_ATTN":
            raise ValueError(f"VDN-H3 attention needs the VDNH3_ATTN backend, but {prefix} resolved {backend}")
        self.attention.add_schedule_candidate_check(self._check_vdn_candidate)

    def rms_norm_eps(self, norm: torch.nn.Module) -> float | None:
        if norm.__class__ is RMSNorm:
            return norm.variance_epsilon
        return super().rms_norm_eps(norm)

    def _matches_window(self, spec: Any) -> bool:
        requested = getattr(spec, "vdn_npu_provider", None)
        if requested in (None, "auto"):
            return self.options.window_backend == "flash_attn"
        return self.options.window_backend == requested

    def _check_vdn_candidate(self, record: ScheduleCandidate) -> str | None:
        reason = _vdn_requires_vdnh3_candidate(record)
        if reason is not None:
            return reason
        if not self._matches_window(record.spec):
            return f"{self._prefix} delegates VDN to MindIE-SD only for its configured VDNH3_ATTN window"
        return None

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        max_seqlen: int,
        vdn_window: VDNLayout,
        packed_total: int | None = None,
        num_requests: int = 1,
        reference_kv_state: Any = None,
        reference_kv_compact: bool = False,
        reference_isolation: Any = None,
        **unused: Any,
    ) -> torch.Tensor:
        total = packed_total if packed_total is not None else x.shape[0] * self.sp_size
        if (
            vdn_window is None
            or num_requests != 1
            or reference_kv_state is not None
            or reference_kv_compact
            or reference_isolation is not None
            or total != x.shape[0] * self.sp_size
            or not 0 < vdn_window.used == max_seqlen <= total
        ):
            raise ValueError(f"{self._prefix} needs one complete VDN window without reference KV shortcuts")
        _, backend, spec = self.attention.effective_attention()
        if backend is None or backend.get_name() != "VDNH3_ATTN" or not self._matches_window(spec):
            raise ValueError(f"{self._prefix} delegates VDN to MindIE-SD only for its configured VDNH3_ATTN window")
        qkv = self.qkv_proj(x)
        qkv = qkv[0] if isinstance(qkv, tuple) else qkv
        q, k, v = qkv.unflatten(-1, (-1, self.head_dim)).split([self.local_heads] * 3, dim=1)
        return super().forward(
            hidden_states=x,
            q=q,
            k=k,
            v=v,
            rope=rope_table,
            layout=dict(
                used=vdn_window.used,
                text_len=vdn_window.text_len,
                video_start=vdn_window.video_start,
                grid=(vdn_window.num_frames, vdn_window.frame_height, vdn_window.frame_width),
            ),
        )
