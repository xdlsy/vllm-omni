# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN attention computed by MindIE-SD's ``VDNAttention``.

Importing this module imports the SDK, so only an explicit
``additional_config.minimax_h3_vdn_mindiesd`` reaches it through
``vdnh3.resolve_vdn_mindiesd``. Omni keeps the input projection, weight loading and
scheduling; the SDK runs both VDN branches and returns one ``[L, hidden]`` tensor.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from mindiesd.layers.flash_attn import VDNAttention
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

from vllm_omni.diffusion.distributed.parallel_state import (
    get_sequence_parallel_world_size,
    get_sp_group,
    get_sp_window_return_group,
)
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.quantization.activation_cache import reuse_dynamic_int8

from .ascend_vdn_config import MindIEVDNRuntimeConfig
from .minimax_h3_blocks import MINIMAX_H3_LASER_INPUT_SCALE, MiniMaxH3Attention, _vdn_requires_vdnh3_candidate
from .vdnh3 import VDNConfig, _column, _replicated

logger = init_logger(__name__)

_RMS_NORM_FORWARD = RMSNorm.forward
_RMS_NORM_FORWARD_NPU = RMSNorm.forward_npu

_QUANTIZED_VDN_PROJECTIONS = frozenset(
    {
        "vdn.linear_attention.beta_proj",
        "vdn.linear_attention.output_gate.down",
        "vdn.linear_attention.output_gate.up",
        "vdn.to_out_linear",
        "vdn.softmax_gate.up",
    }
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
    from vllm_omni.diffusion.attention.layer import ScheduleCandidate


class WindowOptions(NamedTuple):
    provider: str
    sparsity: float
    kv_layout: str
    dense_backend: str


def window_options(spec: Any, legacy_dense: str | None = None) -> WindowOptions:
    """Normalize startup and scheduled windows using the same frozen defaults."""
    provider = getattr(spec, "vdn_npu_provider", None) or "flash_attn"
    layout = getattr(spec, "vdn_kv_layout", None)
    dense = getattr(spec, "vdn_dense_backend", None)
    if provider == "eagle_bsa" and layout is None and legacy_dense is not None:
        layout, dense = "paged", dense or legacy_dense
    return WindowOptions(
        provider,
        float(getattr(spec, "vdn_npu_sparsity", None) or 0.0),
        layout or "contiguous",
        dense or "flash_attn",
    )


def _sdk_window_kwargs(window: WindowOptions, legacy_dense: str | None) -> dict[str, str]:
    """Translate explicit layout options without silently downgrading a paged request."""
    caps = getattr(VDNAttention, "window_capabilities", ())
    window_kwargs = {}
    if window.kv_layout == "paged" and "paged_adapter" not in caps:
        raise ValueError("Paged VDN requires a MindIE-SD build with the paged window adapter")
    if window.provider == "eagle_bsa":
        if "explicit_layout" in caps:
            window_kwargs = dict(kv_layout=window.kv_layout, dense_backend=window.dense_backend)
        elif legacy_dense is not None or window.kv_layout == "paged":
            raise ValueError("MindIE-SD cannot guarantee the requested explicit VDN layout")
    return window_kwargs


def sdk_config(config: VDNConfig, arch: Any) -> dict[str, Any]:
    """The checkpoint's window and recurrence options over the DiT dimensions."""
    return dict(
        hidden_size=arch.hidden_size,
        num_heads=arch.num_attention_heads,
        head_dim=arch.attention_head_dim,
        qk_norm_eps=arch.qk_norm_eps,
        rotary_dim=6 * arch.rope_inv_freq_len,
        scale=arch.attention_head_dim**-0.5,
        chunk=config.chunk,
        radius=config.radius,
        anchor_frames=config.anchor_frames,
        bridge=config.bridge,
        enable_text_state=config.enable_text_state,
        short_conv=config.short_conv,
        enable_softmax_gate=config.enable_softmax_gate,
    )


def _layer_factory(prefix: str, quant_config: QuantizationConfig | None) -> Callable:
    """vLLM TP layers for the SDK's gates and projections; ``name`` is relative to the attention layer."""

    online = getattr(quant_config, "vdn_streamed_projections_only", False)

    def factory(kind: str, in_features: int, out_features: int, *, bias: bool, name: str) -> torch.nn.Module:
        layer_prefix = f"{prefix}.{name}"
        if online and name in _QUANTIZED_VDN_PROJECTIONS:
            # Online VDN is TP1 and already materializes its weights per rank.
            return ReplicatedLinear(
                in_features,
                out_features,
                bias=bias,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=layer_prefix,
            )
        if kind == "column":
            return _column(in_features, out_features, bias=bias, prefix=layer_prefix)
        if kind == "replicated" and not bias:
            return _replicated(in_features, out_features, prefix=layer_prefix)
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
        raise ValueError(f"MindIE-SD VDN requested an unsupported {kind} layer with bias={bias}")

    def shard(param: torch.nn.Parameter, dim: int) -> None:
        """Bind the TP shard loader of a head-major parameter such as ``A_log``."""
        param.weight_loader = sharded_weight_loader(dim)

    factory.shard = shard
    return factory


def _sdk_parallel(sp_size: int) -> dict[str, Any] | None:
    """The resident TP and Ulysses process groups; an absent group means size one."""
    tp = get_tp_group().device_group if get_tensor_model_parallel_world_size() > 1 else None
    ulysses = get_sp_group().ulysses_group if sp_size > 1 else None
    if tp is None and ulysses is None:
        return None
    options = dict(tp_group=tp, ulysses_group=ulysses)
    if ulysses is not None and (group := get_sp_window_return_group()) is not None:
        options["window_return_group"] = group
    return options


@dataclass(frozen=True)
class MindIEVDN:
    """Startup options every DiT layer shares when it delegates VDN to MindIE-SD."""

    config: dict[str, Any]
    linear_backend: str
    window: WindowOptions
    dynamic_video: bool
    parallel: dict[str, Any] | None
    sp_size: int
    options: MindIEVDNRuntimeConfig = field(default_factory=MindIEVDNRuntimeConfig)
    legacy_dense: str | None = None

    @classmethod
    def from_config(
        cls,
        config: VDNConfig,
        arch: Any,
        *,
        linear_backend: str,
        spec: Any,
        dynamic_video: bool,
        runtime: MindIEVDNRuntimeConfig | None = None,
    ) -> MindIEVDN:
        runtime = runtime or MindIEVDNRuntimeConfig()
        sp_size = get_sequence_parallel_world_size()
        if arch.num_attention_heads % sp_size:
            raise ValueError(f"VDN attention heads must be divisible by Ulysses SP size {sp_size}")
        legacy_dense = None
        if os.getenv("VDN_G3_PAGED") == "1":
            legacy_dense = "laser" if os.getenv("VDN_G3_DENSE_LASER") == "1" else "flash_attn"
        window = window_options(spec, legacy_dense)
        if window.kv_layout == "paged" and sp_size == 1:
            raise ValueError("Paged VDN requires Ulysses sequence parallelism")
        parallel = _sdk_parallel(sp_size)
        if parallel is not None:
            parallel.update(runtime.parallel_options())
        return cls(
            config=sdk_config(config, arch),
            linear_backend=linear_backend,
            window=window,
            legacy_dense=legacy_dense,
            dynamic_video=dynamic_video,
            parallel=parallel,
            sp_size=sp_size,
            options=runtime,
        )


def _drain_frame_stats_on_error(frame_stats: Any) -> None:
    if frame_stats is not None:
        try:
            frame_stats.wait()
        except Exception:
            # Keep the original forward failure when the collective also fails.
            logger.warning("VDN frame statistics failed while unwinding attention", exc_info=True)


def _is_standard_npu_rms_norm(norm: torch.nn.Module, head_dim: int, eps: float) -> bool:
    if type(norm) is not RMSNorm:
        return False
    if norm.hidden_size != head_dim or norm.variance_epsilon != eps:
        return False
    forward = norm.forward
    dispatch = getattr(norm, "_forward_method", None)
    return (
        getattr(forward, "__self__", None) is norm
        and getattr(forward, "__func__", None) is _RMS_NORM_FORWARD
        and getattr(dispatch, "__self__", None) is norm
        and getattr(dispatch, "__func__", None) is _RMS_NORM_FORWARD_NPU
        and getattr(norm.forward_npu, "__func__", None) is _RMS_NORM_FORWARD_NPU
    )


class OmniVDNAttention(VDNAttention):
    """A DiT block's attention whose complete VDN hybrid runs in MindIE-SD.

    It replaces ``blocks.i.attn`` and keeps that layer's ``qkv_proj``, ``q_norm``, ``k_norm``,
    ``out_proj`` and ``Attention``, so parameter names and schedule guards are unchanged.
    """

    h3_attention = True
    _vsa_candidate_needs_gate = MiniMaxH3Attention._vsa_candidate_needs_gate
    to_gate_compress = None

    def __init__(self, old: MiniMaxH3Attention, runtime: MindIEVDN) -> None:
        attention = old.attention
        backend = attention.attn_backend.get_name()
        if backend != "VDNH3_ATTN":
            raise ValueError(f"VDN-H3 attention needs the VDNH3_ATTN backend, but {old._prefix} resolved {backend}")
        window = runtime.window
        window_kwargs = _sdk_window_kwargs(window, runtime.legacy_dense)
        super().__init__(
            config=runtime.config,
            window_backend=window.provider,
            linear_backend=runtime.linear_backend,
            sparsity=window.sparsity,
            **window_kwargs,
            laser_input_scale=MINIMAX_H3_LASER_INPUT_SCALE,
            dynamic_video=runtime.dynamic_video,
            parallel=runtime.parallel,
            layer_factory=_layer_factory(old._prefix, old._gate_quant_config),
            q_norm=old.q_norm,
            k_norm=old.k_norm,
            out_proj=old.out_proj,
            **runtime.options.linear_output_options(),
        )
        self.qkv_proj = old.qkv_proj
        self.attention = attention
        self._prefix = old._prefix
        self.local_heads = old.num_heads
        self.head_dim = old.head_dim
        self.window = runtime.window
        self._legacy_dense = runtime.legacy_dense
        self.sp_size = runtime.sp_size
        self.reuse_activation_quant = runtime.options.reuse_activation_quant
        if self.sp_size > 1:
            attention.skip_sequence_parallel = True
        checks = attention._schedule_candidate_checks
        checks[checks.index(old._vsa_candidate_needs_gate)] = self._vsa_candidate_needs_gate
        attention.add_schedule_candidate_check(self._check_vdn_candidate)

    def _window_rms_norms_are_standard(self) -> bool:
        """Identify the Omni Q/K norm modules that dispatch to torch_npu RMSNorm."""
        if super()._window_rms_norms_are_standard():
            return True
        return all(
            _is_standard_npu_rms_norm(norm, self.head_dim, self.options.qk_norm_eps)
            for norm in (self.q_norm, self.k_norm)
        )

    def _check_vdn_candidate(self, record: ScheduleCandidate) -> str | None:
        reason = _vdn_requires_vdnh3_candidate(record, delegated=True)
        if reason is not None:
            return reason
        candidate = window_options(record.spec, self._legacy_dense)
        if candidate != self.window:
            return (
                f"{self._prefix} delegates VDN to MindIE-SD only for its configured VDNH3_ATTN window "
                f"{self.window}, but the schedule candidate runs {candidate}"
            )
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
        if (
            backend is None
            or backend.get_name() != "VDNH3_ATTN"
            or window_options(spec, self._legacy_dense) != self.window
        ):
            raise ValueError(f"{self._prefix} delegates VDN to MindIE-SD only for its configured VDNH3_ATTN window")
        layout = dict(
            used=vdn_window.used,
            text_len=vdn_window.text_len,
            video_start=vdn_window.video_start,
            grid=(vdn_window.num_frames, vdn_window.frame_height, vdn_window.frame_width),
        )
        return self._forward_sdk(x, rope_table, layout)

    def _forward_sdk(self, x: torch.Tensor, rope_table: torch.Tensor | None, layout: dict) -> torch.Tensor:
        prepare_frame_stats = getattr(self, "prepare_frame_stats", None)
        frame_stats = prepare_frame_stats(x, layout=layout) if prepare_frame_stats is not None else None
        try:
            with reuse_dynamic_int8(x, enabled=self.reuse_activation_quant):
                qkv = self.qkv_proj(x)
                qkv = qkv[0] if isinstance(qkv, tuple) else qkv
                q, k, v = qkv.unflatten(-1, (-1, self.head_dim)).split([self.local_heads] * 3, dim=1)
                return super().forward(
                    hidden_states=x,
                    q=q,
                    k=k,
                    v=v,
                    rope=rope_table,
                    layout=layout,
                    **({"frame_stats": frame_stats} if frame_stats is not None else {}),
                )
        except BaseException:
            _drain_frame_stats_on_error(frame_stats)
            raise
