# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache
from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _AscendVDNWeightOffloader
from vllm_omni.diffusion.models.minimax_h3.offload_manifest import make_tensor_entry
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
        assert len(calls) == 4  # baseline, one shared quantization, and the two views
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


def test_generated_int8_weights_stage_through_two_alternating_slots(tmp_path) -> None:
    model = nn.Module()
    model.arch = SimpleNamespace()
    model.blocks = nn.ModuleList([nn.Module() for _ in range(3)])
    manifest = dict(blocks=[], model_path=tmp_path, resident_tensors=[], generated_tensors={})
    for index, block in enumerate(model.blocks):
        block.mlp = nn.Module()
        block.mlp.fc1 = nn.Module()
        weight = torch.arange(21, dtype=torch.int8).view(3, 7) + index
        template = nn.Parameter(torch.empty_like(weight, device="meta"), requires_grad=False)
        block.mlp.fc1.register_parameter("weight", template)
        name = f"blocks.{index}.mlp.fc1.weight"
        manifest["generated_tensors"][name] = weight
        entry = make_tensor_entry(name, template, [dict(shape=[3, 7], dtype="I8", bytes=21, generated_key=name)])
        entry["buffer_offset"] = 0
        manifest["blocks"].append(dict(bytes=22, parameters=[entry]))
    offload = _AscendVDNWeightOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    offload.gpu_slots = [torch.zeros(11, dtype=torch.bfloat16) for _ in range(2)]
    offload._nz_slots = [{"mlp.fc1": torch.empty(3, 7, dtype=torch.int8)} for _ in range(2)]
    for index, block in enumerate(offload.blocks):
        slot = index % 2
        storage = offload.gpu_slots[slot].view(torch.uint8)
        with memoryview(storage.numpy()) as staging:
            offload._stage_block(block, staging)
        offload._prepare_prefetched_weights(block, slot)
        entry = block["parameters"][0]
        staged = offload._prepared_block_tensor(entry, slot)
        assert torch.equal(staged, manifest["generated_tensors"][entry["runtime_name"]])
        assert staged is offload._nz_slots[slot]["mlp.fc1"]


@pytest.mark.parametrize(
    ("enabled", "generated", "nz_available", "pretransposed"),
    [(True, True, True, True), (False, True, True, False), (True, False, True, False), (True, True, False, False)],
)
def test_fc1_host_cache_pretranspose_survives_slot_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    generated: bool,
    nz_available: bool,
    pretransposed: bool,
) -> None:
    model = nn.Module()
    model.arch = SimpleNamespace()
    model.blocks = nn.ModuleList([nn.Module() for _ in range(4)])
    checkpoint = tmp_path / "weights.bin"
    payload = bytearray()
    manifest = dict(blocks=[], model_path=tmp_path, resident_tensors=[], generated_tensors={})
    weights = []
    for index, block in enumerate(model.blocks):
        block.mlp = nn.Module()
        block.mlp.fc1 = nn.Module()
        weight = torch.arange(96, dtype=torch.int8).view(3, 32) + index
        weights.append(weight)
        template = nn.Parameter(torch.empty_like(weight, device="meta"), requires_grad=False)
        block.mlp.fc1.register_parameter("weight", template)
        name = f"blocks.{index}.mlp.fc1.weight"
        source = dict(shape=[3, 32], dtype="I8", bytes=96)
        if generated:
            manifest["generated_tensors"][name] = weight
            source["generated_key"] = name
        else:
            source.update(shard=checkpoint.name, file_offset=len(payload), source_name=name)
            payload.extend(weight.numpy().tobytes())
        entry = make_tensor_entry(name, template, [source])
        entry["buffer_offset"] = 2
        manifest["blocks"].append(dict(bytes=98, parameters=[entry]))
    checkpoint.write_bytes(payload)
    monkeypatch.setenv("VDN_PREFETCH_PRETRANSPOSE_FC1", "1" if enabled else "0")
    monkeypatch.delenv("VDN_PREFETCH_CPU_SETS", raising=False)
    offload = _AscendVDNWeightOffloader(
        model, manifest, torch.device("cpu"), num_slots=3, weight_nz=True, qbmm_swiglu=True
    )
    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    legacy_copies = []
    legacy_copy = layout.copy_eagle_swiglu_nz

    def observe_legacy_copy(target: torch.Tensor, source: torch.Tensor) -> None:
        legacy_copies.append(source.shape)
        legacy_copy(target, source)

    monkeypatch.setattr(layout, "copy_eagle_swiglu_nz", observe_legacy_copy)
    original_empty = torch.empty

    def cpu_empty(*args, **kwargs) -> torch.Tensor:
        kwargs.pop("pin_memory", None)
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch, "Event", lambda **kwargs: SimpleNamespace(record=lambda stream: None))
    transfer_sources = []
    original_copy = torch.Tensor.copy_

    def observe_copy(target: torch.Tensor, source: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        if non_blocking:
            transfer_sources.append(source.data_ptr())
        return original_copy(target, source, non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", observe_copy)
    for request in range(3):
        offload.gpu_slots = [torch.empty(49, dtype=torch.bfloat16) for _ in range(3)]
        offload.copy_stream = nullcontext()
        has_nz_slot = nz_available and not (pretransposed and request == 2)
        if has_nz_slot:
            offload._nz_slots = [{"mlp.fc1": torch.empty((32, 3), dtype=torch.int8)} for _ in range(3)]
        if not request and pretransposed:
            replace = offload._replace_generated_block_storage

            def interrupt_second_block(block: dict, storage: torch.Tensor, transposed_fc1: dict | None) -> None:
                if block is offload.blocks[1]:
                    raise RuntimeError("interrupted cache build")
                replace(block, storage, transposed_fc1)

            with monkeypatch.context() as during_build:
                during_build.setattr(offload, "_replace_generated_block_storage", interrupt_second_block)
                with pytest.raises(RuntimeError, match="interrupted cache build"):
                    offload._prepare_host_cache(offload._host_cache_peak_bytes())
            assert len(offload._host_cache) == 1
            first = offload.blocks[0]["parameters"][0]
            second = offload.blocks[1]["parameters"][0]
            assert not offload._generated_tensors[first["runtime_name"]].is_contiguous()
            assert offload._generated_tensors[second["runtime_name"]].is_contiguous()
            raw = bytearray(first["bytes"])
            offload._read_into(first["sources"][0], memoryview(raw))
            assert raw == weights[0].numpy().tobytes()
        if not request or not generated:
            offload._prepare_host_cache(offload._host_cache_peak_bytes())
        host_pointers = [block.data_ptr() for block in offload._host_cache]
        for index, (block, weight) in enumerate(zip(offload.blocks, weights, strict=True)):
            slot = index % 3
            entry = block["parameters"][0]
            actual_slot, storage, _ = offload._prefetch(index, slot, None)
            assert actual_slot == slot and storage is offload.gpu_slots[slot]
            staged = offload._prepared_block_tensor(entry, slot)
            assert torch.equal(staged, weight)
            assert staged.is_contiguous() is not pretransposed
            assert staged.untyped_storage().data_ptr() == offload.gpu_slots[slot].untyped_storage().data_ptr()
            offload._bind_tensor(entry, staged)
            bound = model.blocks[index].mlp.fc1.weight
            assert getattr(bound, "_vdn_pretransposed_fc1", False) is pretransposed
            assert torch.equal(bound.contiguous(), weight)
            if has_nz_slot:
                assert torch.equal(offload._nz_slots[slot]["mlp.fc1"], weight.t())
            if generated:
                host = offload._generated_tensors[entry["runtime_name"]]
                assert host.untyped_storage().data_ptr() == host_pointers[index]
                assert torch.equal(host, weight)
        assert transfer_sources[-4:] == host_pointers
        offload.copy_stream = None
        offload.deactivate()
        assert all(block.mlp.fc1.weight.is_meta for block in model.blocks)
        assert not offload.gpu_slots and not offload._nz_slots
        assert bool(offload._host_cache) is generated
    assert len(transfer_sources) == 12
    assert len(legacy_copies) == (12 if nz_available and not pretransposed else 0)


@pytest.mark.parametrize("use_nz", [False, True])
def test_fc1_pretransposed_weight_materializes_only_for_nd(
    monkeypatch: pytest.MonkeyPatch, use_nz: bool
) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import quantized_projection as projection
    from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

    expected = torch.arange(96, dtype=torch.int8).view(3, 32)
    transposed = expected.t().contiguous()
    weight = nn.Parameter(transposed.t(), requires_grad=False)
    weight._vdn_pretransposed_fc1 = True
    scale = torch.ones(32)
    layer = SimpleNamespace(
        tp_size=1,
        bias=None,
        quant_method=NPUInt8LinearMethod.__new__(NPUInt8LinearMethod),
        weight=weight,
        weight_scale=scale,
        _eagle_swiglu_weight_nz=transposed,
    )
    hidden = torch.empty(2, 3, dtype=torch.bfloat16)
    activation = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=hidden.dtype, shape=hidden.shape, reshape=hidden.reshape
    )
    launches = []
    original_contiguous = torch.Tensor.contiguous

    def observe_contiguous(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if tensor is weight:
            launches.append("materialize_nd")
        return original_contiguous(tensor, *args, **kwargs)

    def eagle_dispatch(_values, received, received_scale, **options) -> torch.Tensor:
        assert received_scale is scale
        assert options.get("transpose_weight", False) is use_nz
        assert received.is_contiguous()
        assert torch.equal(received, transposed if use_nz else expected)
        launches.append("eagle")
        return torch.empty(2, 16, dtype=torch.bfloat16)

    def supports_swiglu(_x, received, _scale, *, transpose_x2: bool = False) -> bool:
        return use_nz if transpose_x2 else received.is_contiguous()

    monkeypatch.setattr(torch.Tensor, "contiguous", observe_contiguous)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=lambda _: (None, None)))
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", SimpleNamespace(eagle_quant_batch_matmul_swiglu=eagle_dispatch))
    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setattr(layout, "int8_swiglu_supported", supports_swiglu)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    assert projection.try_qbmm_swiglu(layer, activation).shape == (2, 16)
    assert launches == (["eagle"] if use_nz else ["materialize_nd", "eagle"])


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


def _online_test_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json

    from safetensors.torch import save_file

    from vllm_omni.quantization import int8_config

    class TestOnlineMethod:
        pass

    _, cpu_quantize = _fake_quantization()

    def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values, scales = cpu_quantize(weight)
        return values.t().contiguous(), scales

    monkeypatch.setattr(int8_config, "NPUInt8OnlineLinearMethod", TestOnlineMethod)
    monkeypatch.setattr(int8_config, "quantize_npu_int8_weight", quantize_weight)
    model = nn.Module()
    model.arch = SimpleNamespace(num_attention_heads=2, attention_head_dim=2)
    model.adaln_cache = SimpleNamespace(offload_weights=False)
    model.blocks = nn.ModuleList([nn.Module(), nn.Module(), nn.Module()])
    model.token_refiner = nn.Module()
    model.token_refiner.blocks = nn.ModuleList([nn.Module()])
    base, overlay, branch = {}, {}, {}

    def linear(name: str, out_features: int, source: dict[str, torch.Tensor], value: int, *, bias=False) -> None:
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        layer = nn.Linear(3, out_features, bias=bias, dtype=torch.bfloat16, device="meta")
        layer.quant_method = TestOnlineMethod()
        parent.add_module(parts[-1], layer)
        source[f"{name}.weight"] = torch.arange(out_features * 3).view(out_features, 3).to(torch.bfloat16) + value
        if bias:
            source[f"{name}.bias"] = torch.arange(out_features).to(torch.bfloat16)

    layers = ("blocks.0", "blocks.1", "blocks.2", "token_refiner.blocks.0")
    projections = (("attn.qkv_proj", 12), ("attn.out_proj", 4), ("mlp.fc1", 8), ("mlp.fc2", 4))
    for prefix, (path, width) in product(layers, projections):
        linear(f"{prefix}.{path}", width, base, 0)
    linear("condition_proj", 4, base, -1, bias=True)
    for i in range(3):
        prefix = f"blocks.{i}.attn.vdn"
        for path, width in (
            ("linear_attention.beta_proj", 2),
            ("linear_attention.output_gate.down", 2),
            ("linear_attention.output_gate.up", 4),
            ("softmax_gate.up", 2),
            ("to_out_linear", 4),
        ):
            linear(f"{prefix}.{path}", width, branch, i, bias=path.endswith(".up"))
    fused_name = "blocks.0.attn.qkv_proj.weight"
    overlay[fused_name] = base[fused_name] + 41
    model.vdn_parameter_names = lambda: set(branch)

    def save_indexed(name: str, data: dict[str, torch.Tensor]) -> Path:
        root = tmp_path / name
        root.mkdir()
        filename = "weights.safetensors"
        save_file(data, root / filename)
        (root / "weights.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(data, filename)}),
            encoding="utf-8",
        )
        return root

    base_path = save_indexed("base", base)
    overlay_path = save_indexed("fused", overlay)
    branch_path = tmp_path / "branch.safetensors"
    save_file(
        {
            name.replace("blocks.", "transformer_blocks.", 1).replace(".attn.vdn.", ".attn."): data
            for name, data in branch.items()
        },
        branch_path,
    )
    checkpoint = SimpleNamespace(_branch_file=branch_path, _loras={fused_name: None})

    return model, checkpoint, base_path, overlay_path, fused_name, overlay, branch


def test_online_checkpoint_builds_and_stages_unique_projection_weights(tmp_path, monkeypatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _mark_loaded_linear_methods
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.checkpoint import build_weight_manifest
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    model, checkpoint, base_path, overlay_path, fused_name, overlay, branch = _online_test_checkpoint(
        tmp_path, monkeypatch
    )
    manifest, host = build_weight_manifest(
        model,
        checkpoint,
        base_path,
        overlay_path,
        None,
        {},
        online_device=torch.device("cpu"),
    )
    assert not host
    assert len(manifest["generated_tensors"]) == 2 * (3 * 9 + 5)
    resident = {entry["runtime_name"] for entry in manifest["resident_tensors"]}
    assert "condition_proj.weight_scale" in resident and "condition_proj.bias" in resident
    grouped = _reorder_grouped_qkv_to_qkv(overlay[fused_name], num_query_groups=2, heads_per_group=1, head_dim=2)
    torch.testing.assert_close(manifest["generated_tensors"][fused_name], grouped.to(torch.int8).t(), rtol=0, atol=0)

    offload = _AscendVDNWeightOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    _mark_loaded_linear_methods(model, offload)
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            assert layer._already_called_process_weights_after_loading
    offload._validate_checkpoint()
    offload.gpu_slots = [torch.zeros(offload.max_bytes // 2, dtype=torch.bfloat16) for _ in range(2)]
    try:
        for index, block in enumerate(offload.blocks):
            slot = index % 2
            with memoryview(offload.gpu_slots[slot].view(torch.uint8).numpy()) as staging:
                offload._stage_block(block, staging)
            for entry in block["parameters"]:
                name = entry["runtime_name"]
                expected = manifest["generated_tensors"].get(name, branch.get(name))
                assert torch.equal(offload._block_tensor(entry, slot), expected)
        peak = offload._host_cache_peak_bytes()
        original_empty = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: original_empty(*a, **kw))
        offload._prepare_host_cache(peak)
        first = offload._host_block(0, 0)
        pointer = first.view(torch.uint8).data_ptr()
        position = manifest["blocks"][0]["parameters"][0]["buffer_offset"]
        assert manifest["generated_tensors"][fused_name].data_ptr() == pointer + position
        offload.park_device()
        assert offload._host_block(0, 1) is first
    finally:
        offload.deactivate()


def test_online_checkpoint_activates_resident_int8_and_bf16(tmp_path, monkeypatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.checkpoint import build_weight_manifest

    model, checkpoint, base, overlay, *_ = _online_test_checkpoint(tmp_path, monkeypatch)
    device = torch.device("cpu")
    manifest, _ = build_weight_manifest(model, checkpoint, base, overlay, None, {}, online_device=device)
    weight_name = "token_refiner.blocks.0.attn.qkv_proj.weight"
    weight = model.get_parameter(weight_name)
    bias = model.get_parameter("condition_proj.bias")
    weight.weight_loader = object()
    expected = manifest["generated_tensors"][weight_name]
    assert weight.is_meta and weight.dtype == torch.int8 and not weight.requires_grad
    assert bias.is_meta and bias.dtype == torch.bfloat16 and bias.requires_grad

    # CPU torch has no accelerator device selection or pinned host allocator.
    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: original_empty(*a, **kw))
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _: None)
    monkeypatch.setenv("VDN_PREFETCH_HOST_BUDGET", "0")
    offload = _AscendVDNWeightOffloader(model, manifest, device, num_slots=2)
    for _ in range(2):
        try:
            offload.activate()
            loaded = model.get_parameter(weight_name)
            assert not loaded.is_meta and not loaded.requires_grad
            assert loaded.weight_loader is weight.weight_loader
            torch.testing.assert_close(loaded, expected, rtol=0, atol=0)
            loaded_bias = model.get_parameter("condition_proj.bias")
            assert loaded_bias.requires_grad
            torch.testing.assert_close(loaded_bias, torch.arange(4, dtype=torch.bfloat16), rtol=0, atol=0)
        finally:
            offload.deactivate()
        assert model.get_parameter(weight_name) is weight
        assert model.get_parameter("condition_proj.bias") is bias


def test_streamed_adaln_projection_hits_across_two_rounds(monkeypatch) -> None:
    import vllm.distributed as parallel

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _bind_host_adaln
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj

    class Projection(nn.Linear):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return super().forward(x), None

    monkeypatch.setattr(parallel, "get_tensor_model_parallel_world_size", lambda: 1)
    cache = ExactProjectionCache(max_bytes=1024)
    cache.offload_weights = False
    proj = MiniMaxH3AdalnProj.__new__(MiniMaxH3AdalnProj)
    nn.Module.__init__(proj)
    proj._adaln_cache = cache
    proj._offload_weights = False
    proj._weight_stager = None
    proj._cache_name = "blocks.0.adaln_proj.linear"
    proj.modality_num = 1
    proj.expand_ratio = 2
    proj.hidden_size = 3
    proj.linear = Projection(5, 6, bias=False, dtype=torch.bfloat16)
    model = SimpleNamespace(
        adaln_cache=cache,
        blocks=[SimpleNamespace(adaln_proj=proj)],
        final_layer=SimpleNamespace(adaln_proj=nn.Identity()),
    )
    weights = proj.linear.weight.detach().clone()
    embedding = torch.arange(5, dtype=torch.float32).view(1, 5)
    with torch.no_grad():
        _bind_host_adaln(model, {})
        cache.prepare(embedding)
        expected = proj(embedding)
        for _ in range(2):
            proj.linear.weight = nn.Parameter(weights.clone())
            cache.prepare(embedding)
            for actual, reference in zip(proj(embedding), expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert cache.hits == 2
        proj.linear.weight.add_(2)
        _bind_host_adaln(model, {})
        cache.prepare(embedding)
        assert not torch.equal(proj(embedding)[0], expected[0])


class _CpuAdalnLinear(nn.Linear):
    def __init__(self, in_features, out_features, *, bias, params_dtype, **kwargs):
        super().__init__(in_features, out_features, bias=bias, dtype=params_dtype)

    def forward(self, x):
        return super().forward(x), None


def _adaln_slot_model(monkeypatch, budget):
    import vllm.distributed as parallel

    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

    monkeypatch.setattr(parallel, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(blocks, "ColumnParallelLinear", _CpuAdalnLinear)
    model = nn.Module()
    model.arch = SimpleNamespace(hidden_size=3, time_embed_dim=5)
    model.adaln_cache = ExactProjectionCache(max_bytes=budget)
    model.adaln_cache.offload_weights = False
    model.blocks = nn.ModuleList([nn.Module() for _ in range(3)])
    model.final_layer = nn.Module()
    prefixes = ("blocks.0", "blocks.1", "blocks.2", "final_layer")
    for prefix in prefixes:
        holder = model.get_submodule(prefix)
        holder.adaln_proj = blocks.MiniMaxH3AdalnProj(
            model.arch, 6, None, expand_ratio=2, modality_num=1,
            prefix=f"{prefix}.adaln_proj", adaln_cache=model.adaln_cache,
        )
    return model


def _adaln_slot_manifest(model, path, *, changed=False):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.checkpoint import _partition_weights
    from vllm_omni.diffusion.models.minimax_h3.offload_manifest import read_weight_shard

    params = dict(model.named_parameters())
    values = {name: torch.full(value.shape, i + 1, dtype=value.dtype) for i, (name, value) in enumerate(params.items())}
    if changed:
        values["blocks.0.adaln_proj.linear.weight"].add_(4)
    save_file(values, path)
    sources, shard = read_weight_shard(path.resolve())
    blocks, resident, _, _ = _partition_weights(len(model.blocks), params, {}, sources, offload_adaln=False)
    return dict(model_path=path.parent, blocks=blocks, resident_tensors=resident, shards=[shard]), values


def _run_adaln_slots(model, offloader, embedding, values):
    pointers = []
    with offloader.run():
        model.adaln_cache.prepare(embedding)
        for i in range(len(model.blocks)):
            with offloader.layer(i) as block:
                pointers.append(block.adaln_proj.linear.weight.data_ptr())
                _check_adaln_projection(block, f"blocks.{i}", embedding, values)
        _check_adaln_projection(model.final_layer, "final_layer", embedding, values)
    assert pointers[0] == pointers[2] != pointers[1]
    offloader.park_device()
    assert all(parameter.is_meta for parameter in model.parameters())


def _check_adaln_projection(block, prefix, embedding, values):
    name = f"{prefix}.adaln_proj.linear"
    reference = nn.functional.linear(
        nn.functional.silu(embedding).to(torch.bfloat16), values[f"{name}.weight"], values[f"{name}.bias"]
    )
    assert torch.equal(torch.cat(block.adaln_proj(embedding), dim=-1), reference)


@pytest.mark.parametrize("budget,warm_hits", [(0, 0), (12, 1), (128, 4)])
def test_streamed_adaln_real_slots_and_generation_change(tmp_path, monkeypatch, budget, warm_hits) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _bind_host_adaln

    class CpuStream:
        def __init__(self, device):
            assert torch.device(device).type == "cpu"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def record(self, stream):
            pass

        def synchronize(self):
            pass

        def wait_event(self, _event):
            pass

    with torch.device("meta"):
        model = _adaln_slot_model(monkeypatch, budget)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))
    monkeypatch.setattr(torch, "Stream", CpuStream)
    monkeypatch.setattr(torch, "Event", CpuStream)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.accelerator, "current_stream", CpuStream)
    monkeypatch.setenv("VDN_PREFETCH_HOST_BUDGET", "0")
    cache = model.adaln_cache
    embedding = torch.arange(5, dtype=torch.float32).reshape(1, 5)
    manifest, values = _adaln_slot_manifest(model, tmp_path / "base.safetensors")
    offloader = _AscendVDNWeightOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    _bind_host_adaln(model, {})
    try:
        _run_adaln_slots(model, offloader, embedding, values)
        assert cache.hits == 0
        assert cache.misses == (4 if budget else 0)
        assert cache._bytes == 12 * warm_hits
        _run_adaln_slots(model, offloader, embedding.clone(), values)
        assert cache.hits == warm_hits
        _run_adaln_slots(model, offloader, embedding + 1, values)
        assert cache.hits == warm_hits
    finally:
        offloader.deactivate()

    manifest, values = _adaln_slot_manifest(model, tmp_path / "updated.safetensors", changed=True)
    updated = _AscendVDNWeightOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    _bind_host_adaln(model, {})
    assert cache._bytes == 0
    try:
        _run_adaln_slots(model, updated, embedding, values)
        assert cache.hits == warm_hits
    finally:
        updated.deactivate()


def test_resident_adaln_weight_mutation_invalidates_cached_projection(monkeypatch) -> None:
    model = _adaln_slot_model(monkeypatch, 128)
    cache = model.adaln_cache
    projection = model.blocks[0].adaln_proj
    embedding = torch.arange(5, dtype=torch.float32).reshape(1, 5)
    with torch.no_grad():
        cache.prepare(embedding)
        first = torch.cat(projection(embedding), dim=-1)
        assert torch.equal(torch.cat(projection(embedding), dim=-1), first)
        projection.linear.weight.add_(1)
        expected = projection.linear(nn.functional.silu(embedding).to(torch.bfloat16))[0]
        assert not torch.equal(first, expected)
        assert torch.equal(torch.cat(projection(embedding), dim=-1), expected)
    assert (cache.hits, cache.misses) == (1, 2)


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


def test_legacy_offline_streaming_resolves_without_sdk(tmp_path) -> None:
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import resolve_vdn_mindiesd

    key = "minimax_h3_ascend_vdn_offload"
    offload = dict(fused_weights_dir=tmp_path / "fused", w8a8_weights_dir=tmp_path / "int8")
    config = SimpleNamespace(additional_config={key: offload})
    assert resolve_vdn_mindiesd(config, None, lambda: None, dynamic_video=False) is None

    config.additional_config["minimax_h3_vdn_runtime"] = {"weight_nz": True}
    with pytest.raises(ValueError, match="minimax_h3_vdn_runtime options require"):
        resolve_vdn_mindiesd(config, None, lambda: None, dynamic_video=False)

    config.additional_config = {
        key: dict(fused_weights_dir=offload["fused_weights_dir"], quantization="online_int8"),
    }
    with pytest.raises(ValueError, match="online INT8 weight streaming requires"):
        resolve_vdn_mindiesd(config, None, lambda: None, dynamic_video=False)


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


@pytest.mark.parametrize("suffix", ["weight", "w8_weight"])
def test_streamed_eagle_nz_prepares_transposed_slots_and_keeps_nd(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader

    offload = _AscendVDNWeightOffloader.__new__(_AscendVDNWeightOffloader)
    offload.device = SimpleNamespace(type="npu")
    offload.copy_stream = nullcontext()
    offload._nz_probe_passed = True
    offload._qbmm_swiglu = offload._eagle_swiglu_nz = True
    offload._pretransposed_fc1 = set()
    offload._eagle_swiglu_nz_blocks = set()
    offload.num_slots = 2
    offload.blocks = [
        dict(parameters=[dict(runtime_name=f"blocks.{index}.mlp.fc1.{suffix}", dtype="I8", shape=(3, width))])
        for index, width in enumerate((32, 30, 32))
    ]
    projections = [nn.Module() for _ in offload.blocks]
    source = torch.arange(96, dtype=torch.int8).reshape(3, 32)

    @contextmanager
    def layer(self, index):
        yield SimpleNamespace(mlp=SimpleNamespace(fc1=projections[index]))

    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setattr(layout, "allocate_nz_weight", lambda shape, dtype, device: torch.empty(shape, dtype=dtype))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda _: "Ascend910B4"))
    )
    monkeypatch.setattr(torch.ops.mindiesd, "eagle_quant_batch_matmul_swiglu", object(), raising=False)
    monkeypatch.setattr(FileBackedBlockOffloader, "layer", layer)
    monkeypatch.setattr(offload, "_block_tensor", lambda *_: source)
    offload._allocate_nz_slots()

    assert offload._eagle_swiglu_nz_blocks == {0, 2}
    assert len(offload._nz_slots) == 2
    assert offload._nz_slots[0]["mlp.fc1"] is not offload._nz_slots[1]["mlp.fc1"]
    for index in (0, 2):
        block = offload.blocks[index]
        offload._prepare_prefetched_weights(block, 0)
        weight = offload._nz_slots[0]["mlp.fc1"]
        assert weight.shape == (32, 3)
        assert torch.equal(weight, source.T)
        assert offload._prepared_block_tensor(block["parameters"][0], 0) is source
        with pytest.raises(RuntimeError, match="forward failed"), offload.layer(index):
            assert projections[index]._eagle_swiglu_weight_nz is weight
            raise RuntimeError("forward failed")
        assert not hasattr(projections[index], "_eagle_swiglu_weight_nz")
        source.add_(1)
    with offload.layer(1):
        assert not hasattr(projections[1], "_eagle_swiglu_weight_nz")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("suffix", ["weight", "w8_weight"])
def test_streamed_nz_reserves_only_fused_fc1_for_nd(fused, suffix) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _streamed_projection_overlays

    offload = _AscendVDNWeightOffloader.__new__(_AscendVDNWeightOffloader)
    offload._qbmm_swiglu = fused
    linear = nn.Linear(16, 32, bias=False, device="meta")
    linear.tp_size = 1
    block = SimpleNamespace(get_submodule=lambda _: linear)
    overlays = _streamed_projection_overlays(
        SimpleNamespace(blocks=[block]), offline=True, weight_nz=True, qbmm_swiglu=fused
    )
    for path in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
        entry = dict(runtime_name=f"blocks.0.{path}.{suffix}", dtype="I8", shape=(16, 32))
        nz = not (fused and path == "mlp.fc1")
        assert offload._nz_projection(entry) == ((path, (16, 32)) if nz else None)
        assert overlays[f"blocks.0.{path}"].preconverted_nz is nz


def test_disabled_eagle_prefetch_needs_no_new_sd_api(monkeypatch: pytest.MonkeyPatch) -> None:
    offload = _AscendVDNWeightOffloader.__new__(_AscendVDNWeightOffloader)
    offload.device = torch.device("cpu")
    offload.copy_stream = nullcontext()
    offload._nz_probe_passed = True
    offload._qbmm_swiglu = True
    offload._eagle_swiglu_nz = False
    offload._eagle_swiglu_nz_blocks = set()
    offload._nz_slots = []
    offload.num_slots = 1
    source = torch.arange(32, dtype=torch.int8).reshape(2, 16)
    fc1 = {"runtime_name": "blocks.0.mlp.fc1.weight", "dtype": "I8", "shape": source.shape}
    fc2 = {**fc1, "runtime_name": "blocks.0.mlp.fc2.weight"}
    offload.blocks = [{"parameters": [fc1, fc2]}]
    monkeypatch.setattr(offload, "_block_tensor", lambda *_: source)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", None)
    offload._prepare_prefetched_weights(offload.blocks[0], 0)
    assert offload._nz_projection(fc1) is None

    old_layout = SimpleNamespace(
        allocate_nz_weight=lambda shape, dtype, device: torch.empty(shape, dtype=dtype),
        nz_weight_bytes=lambda shape, dtype: shape[0] * shape[1] * dtype.itemsize,
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", old_layout)
    monkeypatch.setattr(offload, "_probe_weight_nz", lambda: False)
    offload._nz_probe_passed = None
    offload._allocate_nz_slots()
    assert not offload._nz_slots
    offload._nz_probe_passed = True
    offload._allocate_nz_slots()
    offload._prepare_prefetched_weights(offload.blocks[0], 0)
    assert set(offload._nz_slots[0]) == {"mlp.fc2"}
    assert torch.equal(offload._nz_slots[0]["mlp.fc2"], source)
    assert offload._prepared_block_tensor(fc2, 0) is offload._nz_slots[0]["mlp.fc2"]


@pytest.mark.parametrize("available", [False, True])
def test_eagle_keeps_nd_when_operator_or_reusable_slot_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    offload = _AscendVDNWeightOffloader.__new__(_AscendVDNWeightOffloader)
    offload.device = SimpleNamespace(type="npu")
    offload.copy_stream = nullcontext()
    offload._nz_probe_passed = True
    offload._qbmm_swiglu = offload._eagle_swiglu_nz = True
    offload._eagle_swiglu_nz_blocks = set()
    offload.num_slots = 1
    offload.blocks = [
        {"parameters": [{"runtime_name": f"blocks.{i}.mlp.fc1.weight", "dtype": "I8", "shape": (8, n)}]}
        for i, n in enumerate((32, 64))
    ]
    layout = _load_mindiesd_validation_module("mindiesd.layers.vdn_weight_layout")
    monkeypatch.setattr(layout, "eagle_swiglu_available", lambda _: available)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    monkeypatch.setattr("logging.Logger.warning_once", lambda *_: None, raising=False)
    offload._allocate_nz_slots()
    assert offload._eagle_swiglu_nz is available
    assert offload._nz_slots == [{}]


def test_resident_fused_fc1_stays_nd(monkeypatch, mock_nz_runtime) -> None:
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import quantized_projection as projection

    model = nn.Module()
    model.mlp = nn.Module()
    model.mlp.qbmm_swiglu_enabled = True
    model.mlp.fc1 = mock_nz_runtime.linear()
    model.mlp.fc2 = mock_nz_runtime.linear()
    converted = []
    layout = SimpleNamespace(
        is_nz_weight=lambda _: False,
        nz_weights_available=lambda _: True,
        probe_nz_weights=lambda *_: None,
    )
    model.mlp.fc1.weight.device = model.mlp.fc2.weight.device = torch.device("meta")
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    monkeypatch.setattr(projection, "_resident_weight_can_use_nz", lambda _: True)
    monkeypatch.setattr(projection, "_rebind_resident_weight_nz", converted.append)
    projection.convert_resident_weights_nz(model)
    assert len(converted) == 1 and converted[0] is model.mlp.fc2.weight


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


def test_streamed_nz_uses_nd_for_incompatible_slot_shapes(monkeypatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3 import ascend_vdn_offload as module

    offload = _AscendVDNWeightOffloader.__new__(_AscendVDNWeightOffloader)
    offload.device = torch.device("meta")
    offload.copy_stream = nullcontext()
    offload._nz_slots = []
    offload._nz_probe_passed = None
    offload.num_slots = 2
    warnings = []
    probes = []

    def entry(index, projection, shape):
        return dict(runtime_name=f"blocks.{index}.{projection}.w8_weight", dtype="I8", shape=shape)

    offload.blocks = [
        dict(parameters=[entry(0, "attn.out_proj", (4, 4)), entry(0, "mlp.fc1", (3, 8))]),
        dict(parameters=[entry(1, "attn.out_proj", (4, 4)), entry(1, "mlp.fc1", (3, 10))]),
    ]
    layout = SimpleNamespace(
        allocate_nz_weight=lambda shape, dtype, device: torch.empty(shape, dtype=dtype),
        nz_weight_bytes=lambda shape, _: shape[0] * shape[1],
        nz_weights_available=lambda _: False,
        probe_nz_weights=lambda *args: probes.append(args),
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.vdn_weight_layout", layout)
    monkeypatch.setattr(module.logger, "warning_once", lambda *args: warnings.append(args), raising=False)
    offload._allocate_nz_slots()
    assert not offload._nz_slots and not probes

    layout.nz_weights_available = lambda _: True
    offload._nz_probe_passed = None
    offload._allocate_nz_slots()
    offload._allocate_nz_slots()  # Device slots can be rebuilt on a later request.
    assert len(probes) == 1 and len(warnings) == 3
    assert [list(slot) for slot in offload._nz_slots] == [["attn.out_proj"], ["attn.out_proj"]]
    assert offload._nz_slots[0]["attn.out_proj"] is not offload._nz_slots[1]["attn.out_proj"]

    fallback = torch.ones(3, 8, dtype=torch.int8)
    monkeypatch.setattr(offload, "_block_tensor", lambda *_: fallback)
    assert offload._prepared_block_tensor(offload.blocks[0]["parameters"][1], 0) is fallback
