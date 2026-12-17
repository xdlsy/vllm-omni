# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""W8A8 projections backed by streamed checkpoint buffers."""

import torch
from torch import nn

from vllm_omni.quantization.activation_cache import dynamic_int8_activation

W8A8_PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_FRACTAL_NZ = 29


class AscendW8A8Projection(nn.Module):
    """Single-rank bias-free projection with per-token activation scales."""

    def __init__(self, linear: nn.Module, *, preconverted_nz: bool = False) -> None:
        super().__init__()
        if linear.bias is not None or linear.tp_size != 1 or not linear.weight.is_meta:
            raise ValueError("Streamed W8A8 requires a bias-free TP1 projection on meta")
        self.preconverted_nz = preconverted_nz
        rows, columns = linear.weight.shape
        self.register_buffer("w8_weight", torch.empty(columns, rows, dtype=torch.int8, device="meta"))
        self.register_buffer("w8_scale", torch.empty(rows, dtype=torch.float32, device="meta"))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        import torch_npu

        values, scales = dynamic_int8_activation(x, torch_npu.npu_dynamic_quant)
        weight = self.w8_weight if self.preconverted_nz else torch_npu.npu_format_cast(self.w8_weight, _FRACTAL_NZ)
        result = torch_npu.npu_quant_matmul(
            values,
            weight,
            self.w8_scale,
            pertoken_scale=scales,
            output_dtype=x.dtype,
        )
        return result.reshape(*x.shape[:-1], self.w8_weight.shape[-1]), None


def try_qbmm_swiglu(linear: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Return the eligible TP1 fc1 + SwiGLU result, or request the normal MLP path."""
    if x.device.type != "npu" or x.dtype != torch.bfloat16:
        return None

    import torch_npu
    from mindiesd.fused_ops import eagle_quant_batch_matmul_swiglu
    from mindiesd.layers.vdn_weight_layout import int8_swiglu_supported

    if isinstance(linear, AscendW8A8Projection):
        weight, scale = linear.w8_weight, linear.w8_scale
    else:
        from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

        if (
            getattr(linear, "tp_size", None) != 1
            or getattr(linear, "bias", None) is not None
            or not isinstance(getattr(linear, "quant_method", None), NPUInt8LinearMethod)
        ):
            return None
        weight, scale = linear.weight, linear.weight_scale
    nz_weight = getattr(linear, "_eagle_swiglu_weight_nz", None)
    use_nz = nz_weight is not None and int8_swiglu_supported(x, nz_weight, scale, transpose_x2=True)
    if not use_nz:
        if getattr(weight, "_vdn_pretransposed_fc1", False):
            weight = weight.contiguous()
        if not int8_swiglu_supported(x, weight, scale):
            return None
    values, scales = dynamic_int8_activation(x, torch_npu.npu_dynamic_quant)
    if use_nz:
        result = eagle_quant_batch_matmul_swiglu(
            values, nz_weight, scale, pertoken_scale=scales, output_dtype=x.dtype, transpose_weight=True
        )
    else:
        result = eagle_quant_batch_matmul_swiglu(values, weight, scale, pertoken_scale=scales, output_dtype=x.dtype)
    return result.reshape(*x.shape[:-1], weight.shape[-1] // 2)


def _resident_weight_can_use_nz(layer: nn.Module) -> bool:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.quantization.int8_config import NPUInt8LinearMethod, NPUInt8OnlineLinearMethod

    weight = layer.weight
    if weight.ndim != 2 or weight.device.type != "npu":
        return False
    method = layer.quant_method
    if isinstance(method, UnquantizedLinearMethod):
        return weight.dtype in (torch.bfloat16, torch.float16)
    if not isinstance(method, NPUInt8LinearMethod):
        return False
    if isinstance(method, NPUInt8OnlineLinearMethod) and not getattr(
        layer, "_already_called_process_weights_after_loading", False
    ):
        return False
    scale = layer.weight_scale
    return weight.dtype == torch.int8 and scale.shape == (weight.shape[1],)


def _rebind_resident_weight_nz(weight: torch.Tensor) -> None:
    from mindiesd.layers.vdn_weight_layout import allocate_nz_weight, is_nz_weight

    previous = weight.data
    replacement = allocate_nz_weight(weight.shape, weight.dtype, weight.device)
    replacement.copy_(previous)
    weight.data = replacement
    if not is_nz_weight(weight):
        weight.data = previous
        raise RuntimeError("Rebinding the MiniMax-H3 Linear weight discarded FRACTAL_NZ storage")


def convert_resident_weights_nz(model: nn.Module) -> None:
    """Preconvert eligible resident DiT linears after their weights are loaded."""
    from mindiesd.layers.vdn_weight_layout import (
        is_nz_weight,
        nz_weights_available,
        probe_nz_weights,
    )
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import LinearBase

    logger = init_logger(__name__)
    probed = set()
    unsupported = set()
    converted = 0
    fused_fc1 = {mlp.fc1 for mlp in model.modules() if getattr(mlp, "qbmm_swiglu_enabled", False)}
    for name, layer in model.named_modules():
        # Frame decay slices these weights directly. Fused FC1 needs ND [K,N].
        if ".linear_attention.alpha." in name or layer in fused_fc1:
            continue
        if not isinstance(layer, LinearBase) or not _resident_weight_can_use_nz(layer):
            continue
        weight = layer.weight
        if not nz_weights_available(weight.device):
            logger.warning_once("VDN resident NZ weights are unavailable on %s; retaining ND", weight.device)
            return
        if is_nz_weight(weight):
            continue
        key = weight.device, weight.dtype
        if key not in probed:
            probed.add(key)
            try:
                probe_nz_weights(*key)
            except (RuntimeError, TypeError) as error:
                unsupported.add(key)
                logger.warning_once("VDN resident NZ probe failed for %s; retaining ND: %s", key, error)
        if key in unsupported:
            continue
        _rebind_resident_weight_nz(weight)
        converted += 1
    logger.info("VDN_WEIGHT_NZ enabled resident_converted=%d", converted)
