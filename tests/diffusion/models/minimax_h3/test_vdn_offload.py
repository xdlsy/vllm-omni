# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader
from vllm_omni.diffusion.models.minimax_h3.offload_manifest import (
    make_tensor_entry,
    read_weight_shard,
    read_weight_sources,
)
from vllm_omni.diffusion.models.minimax_h3.vdnh3 import AscendVDNOffloadConfig
from vllm_omni.quantization.activation_cache import dynamic_int8_activation, reuse_dynamic_int8

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("projection", ["qkv", "fc1"])
def test_staged_projection_preserves_output_channels(projection, monkeypatch):
    import sys

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    raw = torch.arange(18, dtype=torch.int8).view(6, 3)
    prepared = raw
    order = list(range(6))
    if projection == "qkv":
        prepared = _reorder_grouped_qkv_to_qkv(raw, num_query_groups=2, heads_per_group=1, head_dim=1)
        order = [0, 3, 1, 4, 2, 5]
    scales = torch.arange(1, 7, dtype=torch.float32)
    layer = AscendW8A8Projection(SimpleNamespace(weight=raw.to("meta"), tp_size=1, bias=None))
    slot = torch.zeros(48, dtype=torch.uint8)
    entries = []
    for name, value, offset, dtype in (
        ("w8_weight", prepared.T.contiguous(), 0, "I8"),
        ("w8_scale", scales[order], 24, "F32"),
    ):
        data = value.view(torch.uint8).flatten()
        slot[offset : offset + data.numel()] = data
        source = dict(shape=list(value.shape), dtype=dtype, bytes=data.numel())
        entry = make_tensor_entry(name, getattr(layer, name), [source], buffer=True)
        entries.append(dict(entry, buffer_offset=offset))
    manifest = dict(blocks=[dict(bytes=48, parameters=entries)], model_path=".", resident_tensors=[])
    loader = FileBackedBlockOffloader(layer, [layer], manifest, torch.device("cpu"))
    for entry in entries:
        loader._bind_tensor(entry, loader._block_tensor(entry, slot))

    def matmul(x, weight, scale, *, pertoken_scale, output_dtype):
        return ((x.float() @ weight.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

    ops = SimpleNamespace(
        npu_dynamic_quant=lambda x: (x.to(torch.int8), torch.ones(len(x))),
        npu_format_cast=lambda w, fmt: w,
        npu_quant_matmul=matmul,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    x = torch.tensor([[1.0, 2.0, -1.0], [2.0, 0.0, 1.0]])
    torch.testing.assert_close(layer(x)[0], (x @ raw.float().T * scales)[:, order])


def test_file_backed_hooks_unwind_on_failed_block():
    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_offload import attach_offload

    class Block(nn.Module):
        def forward(self, value, *, fail):
            assert active == ["run", 0]
            if fail:
                raise RuntimeError("block failed")
            return value + 1

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block()])

        def forward(self, value, *, fail=False):
            return self.blocks[0](value, fail=fail)

    @contextmanager
    def scope(name="run"):
        active.append(name)
        try:
            yield
        finally:
            assert active.pop() == name

    active = []
    model = Model()
    attach_offload(model, SimpleNamespace(run=scope, layer=scope))

    with pytest.raises(RuntimeError, match="block failed"):
        model(1, fail=True)
    assert not active

    assert model(1) == 2
    assert not active


@pytest.mark.parametrize("positional", [True, False])
def test_ascend_checkpoint_reads(tmp_path, monkeypatch, positional):
    import os
    from threading import get_ident

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_offload import VDNBlockOffloader

    original = getattr(os, "preadv", None)
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    block = model.blocks[0]
    block.adaln_proj = nn.Module()
    block.adaln_proj.linear = nn.Linear(3, 2, bias=False, device="meta", dtype=torch.bfloat16)
    block.register_buffer("scale", torch.empty(4, dtype=torch.int8, device="meta"))
    shard = "test.safetensors"
    (tmp_path / shard).write_bytes(b"abcdefghijkl----WXYZ")
    entries = [
        make_tensor_entry(
            "blocks.0.adaln_proj.linear.weight",
            block.adaln_proj.linear.weight,
            [dict(shape=[2, 3], dtype="BF16", bytes=12, shard=shard, file_offset=0, source_name="weight")],
        ),
        make_tensor_entry(
            "blocks.0.scale",
            block.scale,
            [dict(shape=[4], dtype="I8", bytes=4, shard=shard, file_offset=16, source_name="scale")],
            buffer=True,
        ),
    ]
    entries[0]["buffer_offset"] = 0
    entries[1]["buffer_offset"] = 12
    layer = dict(bytes=16, parameters=entries)
    manifest = dict(blocks=[layer], model_path=tmp_path, resident_tensors=[])
    offloader = VDNBlockOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    reader_threads = set()

    def read_two_bytes(fd, buffers, offset):
        reader_threads.add(get_ident())
        with buffers[0][:2] as view:
            if original is not None:
                return original(fd, [view], offset)
            with (tmp_path / shard).open("rb") as stream:
                stream.seek(offset)
                return stream.readinto(view)

    if positional:
        monkeypatch.setattr(os, "preadv", read_two_bytes, raising=False)
    else:
        monkeypatch.delattr(os, "preadv", raising=False)
    output = bytearray(16)
    try:
        with memoryview(output) as staging:
            offloader._stage_block(layer, staging)
        assert output == b"abcdefghijklWXYZ"
        assert offloader.stats["bytes_read"] == len(output)
        assert len(reader_threads) == (2 if positional else 0)
        with pytest.raises(ValueError, match="needs 16 bytes"):
            offloader._prepare_host_cache(15)
        empty = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *args, **kw: empty(*args, **{**kw, "pin_memory": False}))
        offloader._prepare_host_cache(16)
        cached = offloader._host_block(0, 0)
        assert cached.view(torch.uint8).numpy().tobytes() == output
        offloader.park_device()
        assert offloader._host_block(0, 1) is cached
        assert offloader.stats["bytes_read"] == 32
    finally:
        offloader.deactivate()
    assert not offloader._host_cache


@pytest.mark.parametrize("slots", [True, 1, 4, "2"])
def test_invalid_slots(tmp_path, slots):
    with pytest.raises(ValueError, match="num_slots"):
        AscendVDNOffloadConfig(fused_weights_dir=tmp_path, w8a8_weights_dir=tmp_path, num_slots=slots)


def test_unknown_option():
    with pytest.raises(ValueError, match="extra_forbidden"):
        AscendVDNOffloadConfig(unknown=False)


def test_overlay_source_options(tmp_path):
    assert AscendVDNOffloadConfig().cache_dir is None
    with pytest.raises(ValueError, match="both"):
        AscendVDNOffloadConfig(fused_weights_dir=tmp_path)
    with pytest.raises(ValueError, match="cache_dir"):
        AscendVDNOffloadConfig(fused_weights_dir=tmp_path, w8a8_weights_dir=tmp_path, cache_dir=tmp_path)


def test_cached_overlay(tmp_path, monkeypatch):
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from safetensors.torch import load_file, save_file

    from vllm_omni.diffusion.models.minimax_h3 import vdnh3
    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import _cached_overlay
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint

    monkeypatch.setattr(vdnh3.current_omni_platform, "get_torch_device", lambda: torch.device("cpu"))
    qkv = "blocks.0.attn.qkv_proj"
    other = "blocks.0.extra.weight"
    raw = torch.arange(18, dtype=torch.bfloat16).view(6, 3)
    weights = {f"{qkv}.weight": raw, other: raw.clone()}
    save_file(weights, tmp_path / "base.safetensors")
    base, _ = read_weight_shard(tmp_path / "base.safetensors")
    checkpoint = VDNCheckpoint.__new__(VDNCheckpoint)
    checkpoint.root = tmp_path
    checkpoint._branch_file = tmp_path / "branch.safetensors"
    checkpoint._head_dim = 1
    checkpoint._fused = set()
    checkpoint._loras = {k: [("full", torch.ones(1, 3), torch.ones(6, 1), 1.0)] for k in weights}
    arch = SimpleNamespace(num_attention_heads=2, attention_head_dim=1)
    cache = tmp_path / "cache"
    calls = []

    def quantize(x):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return x.to(torch.int8), x[:, 0].float()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=quantize))

    def prepare():
        return _cached_overlay(cache, base, checkpoint, arch, {qkv}, torch.device("cpu"))[0]

    with pytest.raises(RuntimeError, match="interrupted"):
        prepare()
    assert not list(cache.glob("*/model.safetensors.index.json"))
    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(lambda _: prepare(), range(2)))
    assert first == second == prepare() and len(calls) == 2
    saved = load_file(first[other]["shard"])
    expected = (raw + 1)[[0, 3, 1, 4, 2, 5]]
    assert torch.equal(saved[other], raw + 1)
    assert torch.equal(saved[f"{qkv}.w8_weight"], expected.T.to(torch.int8))
    assert torch.equal(saved[f"{qkv}.w8_scale"], expected[:, 0].float())
    assert f"{qkv}.weight" not in saved
    gate = "blocks.0.attn.vdn.linear_attention.beta_proj"
    save_file({"branch.beta": raw.clone()}, checkpoint._branch_file)
    sources, _ = read_weight_shard(checkpoint._branch_file)
    extended, _ = _cached_overlay(
        cache, base | {f"{gate}.weight": sources["branch.beta"]}, checkpoint, arch, {gate}, torch.device("cpu")
    )
    extra = load_file(extended[f"{gate}.w8_weight"]["shard"])
    assert torch.equal(extra[f"{gate}.w8_weight"], raw.T.to(torch.int8))
    assert len(calls) == 3
    save_file({k: v + 2 for k, v in weights.items()}, tmp_path / "new.safetensors")
    (tmp_path / "new.safetensors").replace(tmp_path / "base.safetensors")
    assert prepare() != first and len(calls) == 4
    adapter = tmp_path / "adapters" / "test"
    adapter.mkdir(parents=True)
    (adapter / "adapter_spec.json").write_text("{}", encoding="utf-8")
    prepare()
    assert len(calls) == 5


def test_weight_sources_validate_offsets_and_filter_unindexed_tensors(tmp_path):
    path = tmp_path / "block.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": path.name}}), encoding="utf-8")
    entry = {"data_offsets": [0, 2], "dtype": "BF16", "shape": [1]}
    header = json.dumps({"weight": entry, "other": dict(entry, data_offsets=[2, 4])}).encode()
    prefix = len(header).to_bytes(8, "little") + header
    path.write_bytes(prefix + b"abcd")
    sources, shards = read_weight_sources(tmp_path)
    assert list(sources) == ["weight"]
    assert sources["weight"]["shard"] == path.name
    absolute, files = read_weight_sources(tmp_path, absolute=True)
    assert absolute["weight"]["shard"] == files[0]["shard"] == str(path.resolve())
    assert sources["weight"]["file_offset"] == len(prefix)
    assert shards[0]["file_bytes"] == len(prefix) + 4
    path.write_bytes(prefix + b"a")
    with pytest.raises(ValueError, match="byte range"):
        read_weight_sources(tmp_path)
    path.write_bytes(prefix[:-1])
    with pytest.raises(ValueError, match="header size"):
        read_weight_sources(tmp_path)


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


def test_mlp_fused_route_consumes_fc1_once_and_keeps_fc2(monkeypatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3.npu import vdn_quantization as quantized_projection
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

def test_resident_layout_converts_only_when_supported(monkeypatch):
    import sys

    from vllm_omni.diffusion.models.minimax_h3.npu import vdn_quantization as quant

    weight = torch.arange(32, dtype=torch.int8).view(4, 8)
    converted = weight.clone()
    layout = SimpleNamespace(nz_weights_available=lambda _: False, ensure_nz_weight=lambda _: converted)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.weight_layout", layout)
    assert quant.prepare_resident_weight(weight) is weight
    layout.nz_weights_available = lambda _: True
    assert quant.prepare_resident_weight(weight) is converted


def test_extended_weights_keep_bias_and_share_input(monkeypatch):
    import sys

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection, projection_names

    block = SimpleNamespace(attn=SimpleNamespace(vdn=SimpleNamespace(softmax_gate=None)))
    assert len(list(projection_names(block, False))) == 4
    assert len(list(projection_names(block, True))) == 8
    block.attn.vdn.softmax_gate = object()
    assert "attn.vdn.softmax_gate.up" in projection_names(block, True)
    calls, quantize = _fake_quantization()
    npu = SimpleNamespace(
        npu_dynamic_quant=quantize,
        npu_format_cast=lambda w, fmt: w,
        npu_quant_matmul=lambda x, w, *args, **kwargs: x.float() @ w.float(),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    x = torch.arange(12).view(2, 2, 3).float()
    with reuse_dynamic_int8(x, enabled=True):
        for outputs in (2, 4):
            layer = AscendW8A8Projection(nn.Linear(3, outputs, device="meta"))
            layer.w8_weight = torch.ones(3, outputs, dtype=torch.int8)
            layer.w8_scale = torch.ones(outputs)
            layer.bias = nn.Parameter(torch.arange(outputs).float())
            torch.testing.assert_close(layer(x)[0], x.sum(-1, keepdim=True) + layer.bias)
    assert len(calls) == 1



@pytest.mark.parametrize("mode", ["standard", "transpose", "pinned", "unsupported"])
def test_vdn_rotating_weight_slots(monkeypatch, mode):
    import sys
    from contextlib import nullcontext

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_offload import VDNBlockOffloader

    def probe(*args):
        if mode == "unsupported":
            raise RuntimeError("ND only")

    layout = SimpleNamespace(
        allocate_nz_weight=lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
        probe_nz_weights=probe,
    )
    eagle = SimpleNamespace(
        eagle_swiglu_available=lambda device: True,
        eagle_swiglu_nz_shape=lambda shape: shape[::-1],
        copy_eagle_swiglu_nz=lambda target, source: target.copy_(source.t()),
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.weight_layout", layout)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.eagle_ffn_linear", eagle)
    loader = object.__new__(VDNBlockOffloader)
    loader._runtime = SimpleNamespace(weight_nz=True, qbmm_swiglu=mode in ("transpose", "pinned"))
    loader._transposed = set()
    loader._nz_keys = {}
    loader._nz_slots = []
    loader.device = torch.device("cpu")
    loader.copy_stream = nullcontext()
    loader.num_slots = 2
    loader.blocks = []
    for i in range(3):
        entry = dict(runtime_name=f"blocks.{i}.mlp.fc1.w8_weight", shape=[4, 32], dtype="I8", buffer_offset=0, bytes=128)
        loader.blocks.append({"parameters": [entry]})
    loader._allocate_nz_slots()
    pointers = []
    for i, block in enumerate(loader.blocks):
        expected = torch.arange(128, dtype=torch.int8).view(4, 32) + i
        host = expected.flatten().clone()
        if mode == "pinned":
            loader._transpose_host_fc1(block, host)
        slot = i % 2
        weights = host.clone()
        loader._prepare_block(block, weights, slot)
        result = loader._prepared_tensor(block["parameters"][0], weights, slot)
        assert torch.equal(result, expected)
        if mode == "unsupported":
            assert result._vdn_keep_nd
            continue
        if mode == "standard":
            assert result._vdn_prepared_nz
        else:
            assert result._vdn_keep_nd
            result = result._eagle_swiglu_weight_nz
            assert torch.equal(result, expected.t())
        pointers.append(result.data_ptr())
    if pointers:
        assert pointers[0] == pointers[2] != pointers[1]


def test_exact_projection_cache_uses_streamed_generation_across_rebind(monkeypatch) -> None:
    import vllm.distributed as parallel
    from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache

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


def test_resident_int8_is_opt_in_and_requires_automatic_overlay(tmp_path):
    assert not AscendVDNOffloadConfig().resident_int8
    assert AscendVDNOffloadConfig(cache_dir=tmp_path, resident_int8=True).resident_int8
    with pytest.raises(ValueError, match="resident_int8"):
        AscendVDNOffloadConfig(fused_weights_dir=tmp_path, w8a8_weights_dir=tmp_path, resident_int8=True)
