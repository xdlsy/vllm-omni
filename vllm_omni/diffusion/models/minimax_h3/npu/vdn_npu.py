# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU helpers for VDN-H3."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
    from vllm_omni.diffusion.attention.layer import ScheduleCandidate
    from vllm_omni.diffusion.attention.strategy import AttentionOperation

    from ..minimax_h3_blocks import MiniMaxH3AttentionBase, MiniMaxH3DiTArchConfig
    from ..vdnh3 import VDNConfig, VDNRuntimeConfig

DEFAULT_INVERSE_ITERATIONS = 16


def newton_schulz_inverse(matrix: torch.Tensor, iterations: int = DEFAULT_INVERSE_ITERATIONS) -> torch.Tensor:
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    inf_norm = matrix.abs().sum(-1).amax(-1, keepdim=True).unsqueeze(-1)
    frob_norm = torch.linalg.matrix_norm(matrix, ord="fro", keepdim=True)
    scale = torch.minimum(inf_norm, frob_norm).clamp_min(1.0)
    x = (2.0 / (1.0 + scale)) * eye
    two_i = 2.0 * eye
    for _ in range(iterations):
        x = x @ (two_i - matrix @ x)
    return 0.5 * (x + x.transpose(-1, -2))


def delta_factors_npu(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor,
    *,
    iterations: int = DEFAULT_INVERSE_ITERATIONS,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    inverse = newton_schulz_inverse(a + eye, iterations)
    return alpha.unsqueeze(-1) * inverse, b @ inverse


def bsnd_attention_npu(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        head_num=query.shape[2],
        input_layout="BSND",
        scale=float(softmax_scale),
        keep_prob=1.0,
    )[0]


def _layer_factory(prefix: str, quant_config: QuantizationConfig | None) -> Callable:
    """vLLM TP layers for the SDK's gates and projections; ``name`` is relative to the attention layer."""

    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

    from ..vdnh3 import _column, _replicated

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


def build_vdn_attention(
    config: VDNConfig,
    arch: MiniMaxH3DiTArchConfig,
    *,
    linear_backend: str | None,
    spec: Any,
    streaming: bool,
    options: VDNRuntimeConfig | None = None,
) -> type[MiniMaxH3AttentionBase]:
    """Bind the optional SD implementation once per DiT, keeping native NPU helpers independent."""
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

    from vllm_omni.diffusion.attention import layer as attention_layer
    from vllm_omni.diffusion.distributed.parallel_state import get_sequence_parallel_world_size, get_sp_group
    from vllm_omni.diffusion.layers.norm import RMSNorm

    from ..minimax_h3_blocks import (
        MINIMAX_H3_LASER_INPUT_SCALE,
        MiniMaxH3AttentionBase,
        _norm,
        _vdn_requires_vdnh3_candidate,
    )
    from ..vdnh3 import VDN_MINDIESD

    try:
        from mindiesd.layers.flash_attn import vdn_attention
    except ImportError as exc:
        raise ImportError(f"{VDN_MINDIESD}={linear_backend!r} requires MindIE-SD with vdn_attention: {exc}") from exc

    tp = get_tp_group().device_group if get_tensor_model_parallel_world_size() > 1 else None
    ulysses = get_sp_group().ulysses_group if get_sequence_parallel_world_size() > 1 else None
    parallel = dict(tp_group=tp, ulysses_group=ulysses)
    if ulysses is not None:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_window_return_group

        if (window_group := get_sp_window_return_group()) is not None:
            parallel["window_return_group"] = window_group
    runtime = dict(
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
        parallel=parallel if tp is not None or ulysses is not None else None,
    )

    if options is not None:
        if options.kv_layout != "contiguous":
            if options.kv_layout not in getattr(vdn_attention, "supported_kv_layouts", ()):
                raise ValueError(f"MindIE-SD does not support VDN kv_layout={options.kv_layout!r}")
            runtime["kv_layout"] = options.kv_layout
            runtime["bsa_sparsity"] = options.bsa_sparsity
        if ulysses is not None and not options.split_qkv_aux:
            parallel["split_qkv_aux"] = False
        runtime.update(
            options.model_dump(
                include={
                    "fused_linear_output", "verify_linear_output", "linear_output_rounding",
                    "fused_qk_norm_rope", "laser_guard", "laser_reuse_kv", "laser_batch_q",
                },
                exclude_defaults=True,
            )
        )

    class NPUVDNAttention(vdn_attention, MiniMaxH3AttentionBase):
        """Build the H3 projections and SD hybrid directly at the original checkpoint paths."""

        def __init__(
            self,
            arch: MiniMaxH3DiTArchConfig,
            quant_config: QuantizationConfig | None,
            *,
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
            self.vdn_runtime = options
            self._prefix = prefix
            self.qkv_proj = self._build_qkv(arch, quant_config, prefix)
            self.attention = attention_layer.build_attention(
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
            total = x.shape[0] * self.sp_size
            if (
                vdn_window is None
                or num_requests != 1
                or reference_kv_state is not None
                or reference_kv_compact
                or reference_isolation is not None
                or packed_total not in (None, total)
                or not 0 < vdn_window.used == max_seqlen <= total
            ):
                raise ValueError(f"{self._prefix} needs one complete VDN window without reference KV shortcuts")
            _, backend, spec = self.attention.effective_attention()
            if backend is None or backend.get_name() != "VDNH3_ATTN" or not self._matches_window(spec):
                raise ValueError(f"{self._prefix} delegates VDN to MindIE-SD only for its configured VDNH3_ATTN window")
            if self.vdn_runtime is not None and self.vdn_runtime.reuse_activation_quant:
                from vllm_omni.quantization.activation_cache import reuse_dynamic_int8

                with reuse_dynamic_int8(x, enabled=True):
                    return self._forward_vdn(x, rope_table, vdn_window)
            return self._forward_vdn(x, rope_table, vdn_window)

        def _forward_vdn(self, x, rope_table, vdn_window):
            layout = dict(
                used=vdn_window.used,
                text_len=vdn_window.text_len,
                video_start=vdn_window.video_start,
                grid=(vdn_window.num_frames, vdn_window.frame_height, vdn_window.frame_width),
            )
            weight = getattr(self.qkv_proj, "w8_weight", None)
            if hasattr(weight, "_vdn_qkv_parts"):
                project_one = self.qkv_proj.project_qkv_parts(x, self.local_heads, self.head_dim)
                return super().forward_qkv_pipeline(x, project_one, rope=rope_table, layout=layout)
            frame_stats = self.prepare_frame_stats(x, layout=layout) if self.sp_size > 1 else None
            qkv = self.qkv_proj(x)
            qkv = qkv[0] if isinstance(qkv, tuple) else qkv
            q, k, v = qkv.unflatten(-1, (3, self.local_heads, self.head_dim)).unbind(1)
            return super().forward(
                hidden_states=x,
                q=q,
                k=k,
                v=v,
                rope=rope_table,
                layout=layout,
                frame_stats=frame_stats,
            )

    return NPUVDNAttention
