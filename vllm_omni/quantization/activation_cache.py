# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scope dynamic INT8 quantization reuse to a read-only attention input."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

Quantize = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass
class _ActivationCache:
    tensor: torch.Tensor
    key: tuple[Any, ...] | None = None
    result: tuple[torch.Tensor, torch.Tensor] | None = None


_cache: ContextVar[_ActivationCache | None] = ContextVar("dynamic_int8_activation_cache", default=None)


@contextmanager
def reuse_dynamic_int8(tensor: torch.Tensor, *, enabled: bool) -> Iterator[None]:
    """Allow the same read-only input to be reused by projections in one forward."""
    token = _cache.set(_ActivationCache(tensor) if enabled else None)
    try:
        yield
    finally:
        _cache.reset(token)


def dynamic_int8_activation(tensor: torch.Tensor, quantize: Quantize) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows and reuse the result when the scope and input still match."""
    cache = _cache.get()
    if cache is None or cache.tensor is not tensor:
        return quantize(tensor.reshape(-1, tensor.shape[-1]))

    version = None if tensor.is_inference() else tensor._version
    key = (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device, version, quantize)
    if cache.key != key or cache.result is None:
        cache.result = quantize(tensor.reshape(-1, tensor.shape[-1]))
        cache.key = key
    return cache.result


def quantize_npu_int8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [out, in] weights to [in, out] INT8 and FP32 output-channel scales."""
    import torch_npu

    qweight, weight_scale = torch_npu.npu_dynamic_quant(weight)
    return qweight.t().contiguous(), weight_scale.reshape(-1).float()
