# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from collections.abc import Callable
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache
from vllm_omni.quantization.activation_cache import dynamic_int8_activation, reuse_dynamic_int8

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _fake_quantization() -> tuple[list[torch.Tensor], Callable]:
    calls: list[torch.Tensor] = []

    def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(x.clone())
        return x.to(torch.int8), x.float().abs().amax(dim=-1)

    return calls, quantize


@pytest.mark.parametrize("rows", [1, 7, 19])
def test_activation_cache_matches_uncached_with_noncontiguous_and_offset_views(rows: int) -> None:
    values = torch.arange(rows * 16).reshape(rows, 16)
    x = values[:, 1:13:2]
    same_address_different_shape = values[:, 1:9:2]
    shifted = values[:, 2:14:2]
    calls, quantize = _fake_quantization()
    expected = dynamic_int8_activation(x, quantize)
    with reuse_dynamic_int8(x, enabled=True):
        for _ in range(4):
            actual = dynamic_int8_activation(x, quantize)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        for view in (same_address_different_shape, shifted):
            q, _ = dynamic_int8_activation(view, quantize)
            assert torch.equal(q, view.to(torch.int8))
        assert len(calls) == 4
        x.add_(1)
        changed, _ = dynamic_int8_activation(x, quantize)
        assert torch.equal(changed, x.to(torch.int8))
    dynamic_int8_activation(x, quantize)
    assert len(calls) == 6


def test_activation_cache_restores_context_after_nested_failure() -> None:
    calls, quantize = _fake_quantization()
    with torch.inference_mode():
        x = torch.arange(8).reshape(2, 4)
        with reuse_dynamic_int8(x, enabled=True):
            cached = dynamic_int8_activation(x, quantize)
            with pytest.raises(RuntimeError, match="nested"):
                with reuse_dynamic_int8(x, enabled=False):
                    assert dynamic_int8_activation(x, quantize) is not cached
                    raise RuntimeError("nested")
            assert dynamic_int8_activation(x, quantize) is cached
        assert dynamic_int8_activation(x, quantize) is not cached
    assert len(calls) == 3


def test_exact_projection_cache_uses_streamed_generation_across_rebind(monkeypatch) -> None:
    import vllm.distributed as parallel

    monkeypatch.setattr(parallel, "get_tensor_model_parallel_world_size", lambda: 1)
    cache = ExactProjectionCache(max_bytes=1024)
    linear = nn.Linear(5, 3, dtype=torch.bfloat16)
    weight = linear.weight.detach().clone()
    time = torch.arange(5, dtype=torch.bfloat16).view(1, 5)
    with torch.no_grad():
        expected = linear(time)
        cache.prepare(time)
        identity = object()
        first = cache.project("layer0", linear, time, lambda: linear(time), stable_signature=(identity,))
        linear.weight = nn.Parameter(weight.clone())
        cached = cache.project("layer0", linear, time, lambda: linear(time), stable_signature=(identity,))
        assert torch.equal(expected, first) and torch.equal(expected, cached)
        assert cache.hits == 1
        linear.weight = nn.Parameter((weight + 1).clone())
        reloaded = cache.project("layer0", linear, time, lambda: linear(time), stable_signature=(object(),))
        assert torch.equal(reloaded, linear(time))
        assert not torch.equal(reloaded, cached)
        assert cache.misses == 2


def test_mlp_fused_route_consumes_fc1_once_and_keeps_fc2(monkeypatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import quantized_projection
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP

    calls: list[str] = []

    class Linear(nn.Module):
        def __init__(self, name: str, compute: Callable) -> None:
            super().__init__()
            self.name = name
            self.compute = compute

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            calls.append(self.name)
            return self.compute(x), None

    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    nn.Module.__init__(mlp)
    mlp.fc1 = Linear("fc1", lambda x: torch.cat((x, x + 1), dim=-1))
    mlp.fc2 = Linear("fc2", lambda x: x + 2)
    mlp.act_fn = lambda x: nn.functional.silu(x.chunk(2, dim=-1)[0]) * x.chunk(2, dim=-1)[1]
    monkeypatch.setattr(mlp, "_fuse_fc1_swiglu", lambda _: False)
    x = torch.arange(12, dtype=torch.bfloat16).view(2, 2, 3)
    baseline = mlp(x)
    assert calls == ["fc1", "fc2"]

    def fused(fc1: nn.Module, x: torch.Tensor) -> torch.Tensor:
        assert fc1 is mlp.fc1
        calls.append("qbmm_swiglu")
        return mlp.act_fn(fc1.compute(x))

    mlp.qbmm_swiglu_enabled = True
    calls.clear()
    monkeypatch.setattr(quantized_projection, "try_qbmm_swiglu", fused)
    torch.testing.assert_close(mlp(x), baseline, rtol=0, atol=0)
    assert calls == ["qbmm_swiglu", "fc2"]

    calls.clear()
    monkeypatch.setattr(quantized_projection, "try_qbmm_swiglu", lambda *_: None)
    torch.testing.assert_close(mlp(x), baseline, rtol=0, atol=0)
    assert calls == ["fc1", "fc2"]


@pytest.mark.parametrize("preconverted_nz", [False, True])
def test_w8a8_projections_share_activation_without_using_legacy_fc1_weight(monkeypatch, preconverted_nz) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection import AscendW8A8Projection
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP

    calls, quantize = _fake_quantization()
    format_casts = []

    def format_cast(weight, layout):
        format_casts.append(layout)
        return weight

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_dynamic_quant=quantize,
            npu_format_cast=format_cast,
            npu_quant_matmul=lambda values, weight, scale, **kw: (values.float() @ weight.float() * scale).to(
                kw["output_dtype"]
            ),
        ),
    )

    def projection() -> AscendW8A8Projection:
        source = SimpleNamespace(bias=None, tp_size=1, weight=torch.empty(4, 3, device="meta"))
        layer = AscendW8A8Projection(source, preconverted_nz=preconverted_nz)
        layer.w8_weight = torch.ones(3, 4, dtype=torch.int8)
        layer.w8_scale = torch.ones(4)
        return layer

    qkv, fc1 = projection(), projection()
    x = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    with reuse_dynamic_int8(x, enabled=True):
        q, _ = qkv(x)
        gated, _ = fc1(x)
        qkv(x.clone())
    assert torch.equal(q, gated)
    assert len(calls) == 2

    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    nn.Module.__init__(mlp)
    mlp.qbmm_swiglu_enabled = True
    mlp.fc1 = fc1
    mlp.fc2 = lambda x: (x, None)
    mlp.act_fn = lambda x: x
    torch.testing.assert_close(mlp(x), gated, rtol=0, atol=0)
    assert len(format_casts) == (0 if preconverted_nz else 4)


@pytest.fixture
def mock_nz_runtime(monkeypatch) -> SimpleNamespace:
    from vllm.model_executor.layers import linear as vllm_linear

    from vllm_omni.quantization import int8_config

    class Int8Method:
        pass

    class OnlineInt8Method(Int8Method):
        pass

    class TestLinear(nn.Module):
        def __init__(self, *, quant_method=None, dtype=torch.int8, shape=(8, 4)) -> None:
            super().__init__()
            self.quant_method = Int8Method() if quant_method is None else quant_method
            self.weight = SimpleNamespace(
                ndim=len(shape),
                shape=shape,
                dtype=dtype,
                device=SimpleNamespace(type="npu"),
                data=torch.ones(shape, dtype=dtype),
            )
            self.weight_scale = torch.ones(4)
            self.tp_size = 1
            self.bias = None

    monkeypatch.setattr(vllm_linear, "LinearBase", TestLinear, raising=False)
    monkeypatch.setattr(int8_config, "NPUInt8LinearMethod", Int8Method, raising=False)
    monkeypatch.setattr(int8_config, "NPUInt8OnlineLinearMethod", OnlineInt8Method)
    return SimpleNamespace(
        linear=TestLinear,
        online=OnlineInt8Method,
        unquantized=vllm_linear.UnquantizedLinearMethod,
    )


def test_resident_nz_admission_rejects_incomplete_or_unsupported_weights(mock_nz_runtime) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection import (
        _resident_weight_can_use_nz,
    )

    linear = mock_nz_runtime.linear(quant_method=mock_nz_runtime.online())
    assert not _resident_weight_can_use_nz(linear)
    linear._already_called_process_weights_after_loading = True
    assert _resident_weight_can_use_nz(linear)
    linear.weight_scale = torch.ones(2)
    assert not _resident_weight_can_use_nz(linear)
    linear.weight.device = torch.device("cpu")
    assert not _resident_weight_can_use_nz(linear)
    assert not _resident_weight_can_use_nz(mock_nz_runtime.linear(quant_method=object()))
    assert not _resident_weight_can_use_nz(mock_nz_runtime.linear(shape=(32,)))
    assert _resident_weight_can_use_nz(
        mock_nz_runtime.linear(quant_method=mock_nz_runtime.unquantized(), dtype=torch.bfloat16)
    )
    assert not _resident_weight_can_use_nz(
        mock_nz_runtime.linear(quant_method=mock_nz_runtime.unquantized(), dtype=torch.float32)
    )


@pytest.mark.parametrize(
    "supported,probe_ok,rebound",
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_resident_nz_capability_and_rebind_fallback(monkeypatch, mock_nz_runtime, supported, probe_ok, rebound) -> None:
    from vllm import logger as logger_module

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection import (
        convert_resident_weights_nz,
    )

    model = nn.Sequential(mock_nz_runtime.linear(), mock_nz_runtime.linear())
    first, second = model[0].weight, model[1].weight
    original = first.data
    probes = []
    allocations = []
    warnings = []
    device = torch.device("meta")
    first.device = second.device = device
    module_name = "vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection"
    projection = sys.modules[module_name]

    def allocate(shape, dtype, device):
        weight = torch.empty(shape, dtype=dtype)
        allocations.append(weight)
        return weight

    def probe(*args):
        probes.append(args)
        if not probe_ok:
            raise RuntimeError("mock format mismatch")

    layout = SimpleNamespace(
        allocate_nz_weight=allocate,
        is_nz_weight=lambda weight: rebound and any(weight.data is item for item in allocations),
        nz_weights_available=lambda _: supported,
        probe_nz_weights=probe,
    )
    monkeypatch.setattr(projection, "_resident_weight_can_use_nz", lambda _: True)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    monkeypatch.setattr(
        logger_module,
        "init_logger",
        lambda _: SimpleNamespace(warning_once=lambda *a: warnings.append(a), info=lambda *a: None),
    )

    if supported and probe_ok and not rebound:
        with pytest.raises(RuntimeError, match="discarded FRACTAL_NZ"):
            convert_resident_weights_nz(model)
        assert first.data is original
        assert len(allocations) == 1
    else:
        convert_resident_weights_nz(model)
        if supported and probe_ok:
            assert len(probes) == 1
            assert first.data is allocations[0]
            assert second.data is allocations[1]
            assert torch.equal(first.data, original)
        else:
            assert warnings and not allocations and len(probes) == int(supported)
            assert first.data is original


def test_qbmm_dispatch_rejects_ineligible_and_preserves_output_shape(monkeypatch, mock_nz_runtime) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection import try_qbmm_swiglu

    calls = []
    device = SimpleNamespace(type="npu")
    token_values = torch.zeros(2, 3, 8, dtype=torch.bfloat16)
    x = SimpleNamespace(device=device, dtype=token_values.dtype, shape=token_values.shape, reshape=token_values.reshape)
    layer = mock_nz_runtime.linear()

    def launch(values, weight, scale, **kwargs):
        calls.append((values, weight, scale, kwargs))
        return torch.arange(12, dtype=torch.bfloat16)

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=lambda _: ("converted-input", "token-scale"))
    )
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", SimpleNamespace(eagle_quant_batch_matmul_swiglu=launch))
    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setattr(layout, "int8_swiglu_supported", lambda *_: False)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    assert try_qbmm_swiglu(layer, x) is None
    layout.int8_swiglu_supported = lambda *_: True
    layer.tp_size = 2
    assert try_qbmm_swiglu(layer, x) is None
    layer.tp_size = 1
    layer.bias = object()
    assert try_qbmm_swiglu(layer, x) is None
    layer.bias = None
    layer.quant_method = object()
    assert try_qbmm_swiglu(layer, x) is None
    assert not calls

    layer = mock_nz_runtime.linear()
    output = try_qbmm_swiglu(layer, x)
    assert output.shape == (2, 3, 2)
    assert calls == [
        ("converted-input", layer.weight, layer.weight_scale, dict(pertoken_scale="token-scale", output_dtype=x.dtype))
    ]


def _load_mindiesd_validation_module(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[5] / "sd" / Path(*name.split(".")).with_suffix(".py")
    if not path.is_file():
        try:
            return import_module(name)
        except ModuleNotFoundError:
            pytest.skip("MindIE-SD is needed for the framework integration test")
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {name} from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("use_nz", [False, True])
@pytest.mark.parametrize("online", [False, True])
def test_qbmm_dispatch_preserves_scales_for_nz(
    monkeypatch: pytest.MonkeyPatch, mock_nz_runtime: SimpleNamespace, use_nz: bool, online: bool
) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import quantized_projection as projection

    raw = torch.arange(48, dtype=torch.bfloat16).reshape(2, 3, 8)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=raw.dtype, shape=raw.shape, reshape=raw.reshape)
    if online:
        layer = mock_nz_runtime.linear()
        nd_weight, weight_scale = layer.weight, layer.weight_scale
    else:
        linear = nn.Linear(8, 4, bias=False, device="meta")
        linear.tp_size = 1
        layer = projection.AscendW8A8Projection(linear)
        layer.w8_weight = nd_weight = torch.empty((8, 4), dtype=torch.int8)
        layer.w8_scale = weight_scale = torch.ones(4)
    layer._eagle_swiglu_weight_nz = torch.empty((4, 8), dtype=torch.int8)
    values = raw.reshape(6, 8).to(torch.int8)
    token_scales = torch.arange(6, dtype=torch.float32)
    expected = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)
    launches = []

    def launch(x1, x2, scale, *, pertoken_scale, output_dtype, transpose_x1, transpose_x2, offset, bias, group_size):
        assert x1 is values
        assert pertoken_scale is token_scales
        assert scale is weight_scale
        assert output_dtype is torch.bfloat16
        assert x2 is (layer._eagle_swiglu_weight_nz if transpose_x2 else nd_weight)
        assert not transpose_x1 and offset is None and bias is None and group_size == 0
        launches.append(transpose_x2)
        return expected

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=lambda _: (values, token_scales)))
    fused_ops = _load_mindiesd_validation_module("mindiesd.fused_ops")
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", fused_ops)
    monkeypatch.setitem(sys.modules, "mindiesd.layers._custom_ops", SimpleNamespace(eagle_quant_batch_matmul_swiglu=launch))
    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setattr(layout, "int8_swiglu_supported", lambda *_, transpose_x2=False: not transpose_x2 or use_nz)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)

    actual = projection.try_qbmm_swiglu(layer, x)
    assert torch.equal(actual, expected.reshape(2, 3, 2))
    assert launches == [use_nz]
    assert projection.try_qbmm_swiglu(layer, raw) is None


@torch.no_grad()
def test_projection_cache_explains_cold_warm_invalidation_and_budget(monkeypatch) -> None:
    import vllm.distributed as parallel

    monkeypatch.setattr(parallel, "get_tensor_model_parallel_world_size", lambda: 1)
    cache = ExactProjectionCache(max_bytes=8)
    layer = nn.Linear(2, 2, bias=False)
    x = torch.ones(1, 2)
    cache.prepare(x)
    for name in ("first", "second", "first"):
        cache.project(name, layer, x, lambda: layer(x))
    assert cache.hits == 1 and cache.miss_reasons == {"absent": 2}
    assert cache.store_rejections == 1
    layer.weight.add_(1)
    cache.project("first", layer, x, lambda: layer(x))
    with layer.register_forward_hook(lambda *_: None):
        cache.project("first", layer, x, lambda: layer(x))
    with torch.inference_mode():
        unversioned = nn.Linear(2, 2)
        cache.project("third", unversioned, x, lambda: unversioned(x))
    assert cache.miss_reasons == {"absent": 2, "signature_changed": 1, "hook": 1, "unversioned": 1}
    assert sum(cache.miss_reasons.values()) == cache.misses
