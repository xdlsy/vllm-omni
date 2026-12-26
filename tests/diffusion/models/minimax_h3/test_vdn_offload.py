# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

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

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv
    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection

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
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP
    from vllm_omni.diffusion.models.minimax_h3.npu import vdn_quantization as quantized_projection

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
    loader._qkv_nz = {}
    loader._extra_nz = {}
    loader._resident_adaln = {}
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


@pytest.fixture
def qkv_loader(monkeypatch):
    import sys

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_offload import VDNBlockOffloader

    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kw: empty(*args, **kw))
    for obj, names in (
        (torch, ("Stream", "Event")),
        (torch.accelerator, ("synchronize", "set_device_index", "current_stream")),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, MagicMock())
    layout = SimpleNamespace(
        allocate_nz_weight=lambda shape, dtype, device: empty(shape, dtype=dtype, device=device),
        probe_nz_weights=lambda *args: None,
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.weight_layout", layout)
    eagle = SimpleNamespace(eagle_swiglu_available=None, eagle_swiglu_nz_shape=None)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.eagle_ffn_linear", eagle)
    monkeypatch.delenv("VDN_PREFETCH_CPU_SETS", raising=False)
    monkeypatch.setenv("VDN_PREFETCH_HOST_BUDGET", "36")
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "18")
    monkeypatch.delenv("VDN_PREFETCH_QKV_PIPELINE", raising=False)
    monkeypatch.delenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", raising=False)
    monkeypatch.delenv("VDN_PREFETCH_ADALN_BUDGET", raising=False)
    model = nn.Module()
    model.blocks = nn.ModuleList()
    blocks = []
    for i, offset in enumerate((4, 0, 6)):
        layer = nn.Module()
        layer.attn = nn.Module()
        layer.attn.vdn_runtime = SimpleNamespace(weight_nz=True, qbmm_swiglu=False)
        entries = []
        for key, cols, start in (("qkv_proj", 3, offset), ("out_proj", 2, 8 if offset == 0 else 0)):
            proj = nn.Module()
            proj.register_buffer("w8_weight", torch.empty(2, cols, dtype=torch.int8, device="meta"))
            setattr(layer.attn, key, proj)
            name = f"blocks.{i}.attn.{key}.w8_weight"
            entries.append(
                dict(runtime_name=name, shape=[2, cols], buffer_offset=start, bytes=2 * cols, dtype="I8", buffer=True)
            )
        model.blocks.append(layer)
        blocks.append(dict(parameters=entries, bytes=12))
    manifest = dict(model_path=".", blocks=blocks, resident_tensors=[], shards=[])
    loader = VDNBlockOffloader(model, manifest, torch.device("cpu"), num_slots=2)
    monkeypatch.setattr(loader, "_read_block", lambda i, buf: buf.view(torch.int8).copy_(torch.arange(12) + 12 * i))
    try:
        yield loader
    finally:
        loader.deactivate()


@pytest.mark.parametrize("mode", ["unset", "zero", "no_host", "no_nz", "mixed_shapes"])
def test_qkv_nz_requires_opt_in_and_both_caches(qkv_loader, monkeypatch, mode):
    loader = qkv_loader
    if mode == "unset":
        monkeypatch.delenv("VDN_PREFETCH_QKV_NZ_BUDGET")
    elif mode == "zero":
        monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "0")
    elif mode == "no_host":
        monkeypatch.delenv("VDN_PREFETCH_HOST_BUDGET")
    elif mode == "no_nz":
        loader._runtime.weight_nz = False
    else:
        loader.blocks[1]["parameters"][0]["shape"] = [3, 2]
    loader.activate()
    assert loader.stats["h2d_bytes"] == 0
    for _ in range(2):
        _, weights, _ = loader._prefetch(0, 0, None)
        assert torch.equal(weights.view(torch.int8), torch.arange(12))
    assert loader.stats["h2d_bytes"] == 24


def test_qkv_nz_rejects_insufficient_budget_before_upload(qkv_loader, monkeypatch):
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "17")
    with pytest.raises(ValueError, match="needs 18 bytes"):
        qkv_loader.activate()
    assert qkv_loader.executor is None and not qkv_loader.gpu_slots
    assert qkv_loader.stats["h2d_bytes"] == 0


def test_qkv_nz_charges_physical_storage(qkv_loader, monkeypatch):
    import sys

    def padded_weight(shape, dtype, device):
        return torch.empty((2, 4), dtype=dtype, device=device)[:, : shape[1]]

    layout = sys.modules["mindiesd.layers.weight_layout"]
    monkeypatch.setattr(layout, "allocate_nz_weight", padded_weight)
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "23")
    with pytest.raises(ValueError, match="needs 24 bytes"):
        qkv_loader.activate()
    assert qkv_loader.stats["h2d_bytes"] == 0
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "24")
    qkv_loader.activate()
    assert sum(t.untyped_storage().nbytes() for t in qkv_loader._qkv_nz.values()) == 24
    assert qkv_loader.stats["h2d_bytes"] == 18


@pytest.mark.parametrize("offset", [-1, 7])
def test_qkv_nz_rejects_out_of_bounds_span(qkv_loader, offset):
    qkv_loader.blocks[0]["parameters"][0]["buffer_offset"] = offset
    with pytest.raises(ValueError, match="QKV byte range"):
        qkv_loader.activate()
    assert not qkv_loader._qkv_nz and not qkv_loader.gpu_slots


@pytest.mark.parametrize("pipeline", [False, True])
def test_qkv_nz_failed_activation_releases_partial_cache(qkv_loader, monkeypatch, sp_votes, pipeline):
    import sys

    if pipeline:
        _enable_qkv_pipeline(qkv_loader, monkeypatch)
    layout = sys.modules["mindiesd.layers.weight_layout"]
    allocate = layout.allocate_nz_weight
    refs = []

    def fail_third(shape, dtype, device):
        if shape == (2, 3) and len(refs) == 2:
            raise torch.OutOfMemoryError("QKV allocation failed")
        tensor = allocate(shape, dtype, device)
        if shape == (2, 3):
            refs.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(layout, "allocate_nz_weight", fail_third)
    with pytest.raises(torch.OutOfMemoryError) as error:
        qkv_loader.activate()
    assert sp_votes == [[0, 0]]
    assert error.value.__traceback__ is not None
    assert len(refs) == 2 and all(ref() is None for ref in refs)
    assert not qkv_loader._qkv_spans and not qkv_loader._host_cache


def test_qkv_nz_preserves_full_block_cache(qkv_loader):
    from vllm_omni.diffusion.offloader.block_cache import BlockCache

    loader = qkv_loader
    loader.activate()
    cache = loader.cache = BlockCache([12] * 3, loader.device)
    cache.gpu[0] = torch.empty_like(loader.gpu_slots[0])
    loader._prefetch(0, 0, None)
    assert torch.equal(cache.gpu[0].view(torch.int8), torch.arange(12))
    assert loader.stats["h2d_bytes"] == 30
    cache.ready.add(0)
    with loader.layer(0) as layer:
        weight = layer.attn.qkv_proj.w8_weight
        assert weight._vdn_prepared_nz and torch.equal(weight, torch.arange(4, 10).view(2, 3))


def test_qkv_nz_skips_only_weight_and_releases_on_park(qkv_loader):
    loader = qkv_loader
    loader.activate()
    host = loader._host_cache[0]
    assert loader.stats["h2d_bytes"] == 18
    refs = []
    for step in range(2):
        expected = [torch.full((12,), -1, dtype=torch.int8) for _ in loader.gpu_slots]
        for slot in loader.gpu_slots:
            slot.view(torch.int8).fill_(-1)
        with loader.run():
            for i, offset in enumerate((4, 0, 6)):
                raw = torch.arange(12, dtype=torch.int8) + 12 * i
                with loader.layer(i) as layer:
                    qkv = layer.attn.qkv_proj.w8_weight
                    assert qkv._vdn_prepared_nz and torch.equal(qkv, raw[offset : offset + 6].view(2, 3))
                    if step:
                        assert qkv is refs[i]()
                    else:
                        refs.append(weakref.ref(qkv))
                    del qkv
                    out = layer.attn.out_proj.w8_weight
                    assert out._vdn_prepared_nz and torch.equal(out, (raw[-4:] if i == 1 else raw[:4]).view(2, 2))
                    slot = expected[i % 2]
                    slot[:offset] = raw[:offset]
                    slot[offset + 6 :] = raw[offset + 6 :]
                    assert torch.equal(loader.gpu_slots[i % 2].view(torch.int8), slot)
        assert loader.stats["h2d_bytes"] == 18 + (step + 1) * 18
    loader.park_device()
    assert all(ref() is None for ref in refs)
    assert loader._host_cache[0] is host
    loader.activate()
    assert loader.stats["h2d_bytes"] == 72
    with loader.run(), loader.layer(0) as layer:
        assert torch.equal(layer.attn.qkv_proj.w8_weight, torch.arange(4, 10).view(2, 3))
    loader.deactivate()
    assert not loader._host_cache and not loader._qkv_nz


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


@pytest.mark.parametrize("qkv", [True, False])
def test_extra_nz_reuses_output_and_preserves_uncached_bytes(qkv_loader, monkeypatch, qkv):
    loader = qkv_loader
    monkeypatch.setenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", "12")
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "18" if qkv else "0")
    loader.activate()
    prime = 12 + 18 * qkv
    assert loader.stats["h2d_bytes"] == prime
    assert len(loader._extra_nz) == 3
    assert all("attn.out_proj" not in slot for slot in loader._nz_slots)
    for step in range(2):
        with loader.run():
            for i, offset in enumerate((4, 0, 6)):
                raw = torch.arange(12, dtype=torch.int8) + 12 * i
                with loader.layer(i) as layer:
                    out = layer.attn.out_proj.w8_weight
                    assert out is loader._extra_nz[f"blocks.{i}.attn.out_proj.w8_weight"]
                    assert out._vdn_prepared_nz and torch.equal(out.flatten(), raw[-4:] if i == 1 else raw[:4])
                    assert torch.equal(layer.attn.qkv_proj.w8_weight.flatten(), raw[offset : offset + 6])
                    slot = loader.gpu_slots[i % 2].view(torch.int8)
                    gap = (10, 6, 4)[i]
                    assert torch.equal(slot[gap : gap + 2], raw[gap : gap + 2])
        assert loader.stats["h2d_bytes"] == prime + (step + 1) * (36 - prime)
    loader.park_device()
    assert not loader._extra_nz and not loader._skip_spans
    loader.activate()
    assert len(loader._extra_nz) == 3
    assert all("attn.out_proj" not in slot for slot in loader._nz_slots)


@pytest.mark.parametrize("mode", ["small", "overlap", "no_host", "no_nz"])
def test_extra_nz_preconditions(qkv_loader, monkeypatch, mode):
    loader = qkv_loader
    monkeypatch.setenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", "11" if mode == "small" else "12")
    if mode == "no_host":
        monkeypatch.setenv("VDN_PREFETCH_HOST_BUDGET", "0")
    elif mode == "no_nz":
        loader._runtime.weight_nz = False
    elif mode == "overlap":
        loader.blocks[0]["parameters"][1]["buffer_offset"] = 2
    if mode in ("small", "overlap"):
        with pytest.raises(ValueError, match="needs 12 bytes|Overlapping"):
            loader.activate()
        assert not loader._host_cache
    else:
        loader.activate()
    assert not loader._extra_nz and not loader._skip_spans


@pytest.mark.parametrize("pinned", [True, False])
def test_extra_nz_fused_fc1_keeps_nd_fallback(qkv_loader, monkeypatch, pinned):
    import sys

    loader = qkv_loader
    eagle = sys.modules["mindiesd.layers.eagle_ffn_linear"]
    eagle.eagle_swiglu_available = lambda device: True
    eagle.eagle_swiglu_nz_shape = lambda shape: shape[::-1]
    eagle.copy_eagle_swiglu_nz = lambda target, source: target.copy_(source.t())
    monkeypatch.setenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", "12")
    monkeypatch.setenv("VDN_PREFETCH_PRETRANSPOSE_FC1", str(int(pinned)))
    loader._runtime.qbmm_swiglu = True
    for i, block in enumerate(loader.blocks):
        layer = loader.layers[i]
        layer.mlp = nn.Module()
        layer.mlp.fc1 = layer.attn.out_proj
        old = block["parameters"][1]["runtime_name"]
        new = f"blocks.{i}.mlp.fc1.w8_weight"
        block["parameters"][1]["runtime_name"] = new
        loader.targets[new] = loader.targets.pop(old)
        loader._offloaded_tensors[new] = loader._offloaded_tensors.pop(old)
    loader.activate()
    with loader.run():
        for i in range(3):
            raw = torch.arange(12, dtype=torch.int8) + 12 * i
            expected = (raw[-4:] if i == 1 else raw[:4]).view(2, 2)
            with loader.layer(i) as layer:
                fc1 = layer.mlp.fc1.w8_weight
                assert fc1._vdn_keep_nd and torch.equal(fc1, expected)
                assert torch.equal(fc1._eagle_swiglu_weight_nz, expected.t())
    assert loader.stats["h2d_bytes"] == 18 + 12 + 18


@pytest.mark.parametrize("mode", ["disabled", "small", "no_host", "no_qkv", "both"])
def test_resident_adaln_is_independent_of_qkv_and_reloads(qkv_loader, monkeypatch, mode):
    model = nn.Module()
    model.blocks = qkv_loader.layers
    blocks = []
    for i, layer in enumerate(model.blocks):
        layer.adaln_proj = nn.Module()
        layer.adaln_proj.linear = nn.Linear(2, 2, device="meta", dtype=torch.bfloat16)
        prefix = f"blocks.{i}.adaln_proj.linear"
        entries = [
            dict(qkv_loader.blocks[i]["parameters"][0], buffer_offset=0),
            dict(runtime_name=f"{prefix}.weight", dtype="BF16", shape=[2, 2], buffer_offset=6, bytes=8),
            dict(runtime_name=f"{prefix}.bias", dtype="BF16", shape=[2], buffer_offset=14, bytes=4),
        ]
        blocks.append(dict(parameters=entries, bytes=20))
    manifest = dict(qkv_loader.manifest, blocks=blocks)
    loader = type(qkv_loader)(model, manifest, torch.device("cpu"), num_slots=2)
    monkeypatch.setattr(loader, "_read_block", lambda i, buf: buf.copy_(torch.arange(10) + i))
    monkeypatch.setenv("VDN_PREFETCH_HOST_BUDGET", "0" if mode == "no_host" else "60")
    if mode != "disabled":
        monkeypatch.setenv("VDN_PREFETCH_ADALN_BUDGET", "35" if mode == "small" else "36")
    if mode == "no_qkv":
        monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "0")
    try:
        if mode == "small":
            with pytest.raises(ValueError, match="AdaLN cache needs 36 bytes"):
                loader.activate()
            assert not loader._resident_adaln and not loader._host_cache
            return
        loader.activate()
        if mode in ("no_host", "disabled"):
            assert not loader._resident_adaln
            return
        prime = 36 + 18 * (mode == "both")
        assert loader.stats["h2d_bytes"] == prime
        for step in range(2):
            x = torch.tensor([[step + 1, 3]], dtype=torch.bfloat16)
            with loader.run():
                for i in range(3):
                    with loader.layer(i) as layer:
                        proj = layer.adaln_proj.linear
                        for name in ("weight", "bias"):
                            cached = loader._resident_adaln[f"blocks.{i}.adaln_proj.linear.{name}"]
                            assert getattr(proj, name).data_ptr() == cached.data_ptr()
                        raw = torch.arange(10, dtype=torch.bfloat16) + i
                        expected = x @ raw[3:7].view(2, 2).t() + raw[7:9]
                        assert torch.equal(proj(x), expected)
                    assert layer.adaln_proj.linear.weight.is_meta
            assert loader.stats["h2d_bytes"] == prime + (step + 1) * (60 - prime)
        loader.park_device()
        assert not loader._resident_adaln and not loader._skip_spans
        loader.activate()
        assert len(loader._resident_adaln) == 6
    finally:
        loader.deactivate()


def _enable_qkv_pipeline(loader, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection

    monkeypatch.setenv("VDN_PREFETCH_QKV_PIPELINE", "1")
    monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "36")
    for i, block in enumerate(loader.layers):
        attn = block.attn
        attn.sp_size, attn.local_heads, attn.head_dim = 8, 1, 1
        attn.split_qkv_aux = True
        attn.forward_qkv_pipeline = MagicMock()
        attn.qkv_proj = AscendW8A8Projection(nn.Linear(2, 3, bias=False, device="meta"))
        loader.targets[f"blocks.{i}.attn.qkv_proj.w8_weight"] = (attn.qkv_proj, "w8_weight")


@pytest.fixture
def sp_votes(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state

    sp = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: sp)
    votes = []

    def reduce(ready, *, op, group):
        assert ready.device.type == "cpu" and group is sp.cpu_group
        assert op == torch.distributed.ReduceOp.MIN
        votes.append(ready.tolist())

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    return votes


@pytest.mark.parametrize("case", ["checkpoint", "probe", "missing_parts", "late"])
def test_qkv_pipeline_votes_failure_before_raising(qkv_loader, monkeypatch, sp_votes, case):
    import sys

    loader = qkv_loader
    _enable_qkv_pipeline(loader, monkeypatch)
    if case == "checkpoint":
        monkeypatch.setattr(loader, "_validate_checkpoint", MagicMock(side_effect=ValueError("invalid checkpoint")))
    elif case == "probe":
        layout = sys.modules["mindiesd.layers.weight_layout"]
        monkeypatch.setattr(layout, "probe_nz_weights", MagicMock(side_effect=RuntimeError("NZ probe failed")))
    elif case == "missing_parts":
        prepare = loader._prepare_qkv_nz

        def incomplete_cache(budget, *, pipeline):
            prepare(budget, pipeline=pipeline)
            del loader._qkv_nz["blocks.0.attn.qkv_proj.w8_weight"]._vdn_qkv_parts

        monkeypatch.setattr(loader, "_prepare_qkv_nz", incomplete_cache)
    else:
        monkeypatch.setenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", "1")

    with pytest.raises(ValueError, match="invalid checkpoint|VDN QKV|VDN extra"):
        loader.activate()
    assert sp_votes == [[0, 0]]
    assert loader.executor is None and not loader.gpu_slots and not loader._host_cache
    assert not loader._qkv_nz and not loader._nz_slots and not loader._skip_spans


@pytest.mark.parametrize("pipeline", [False, True])
def test_qkv_activation_rejects_peer_failure_or_mode_mismatch(qkv_loader, monkeypatch, sp_votes, pipeline):
    loader = qkv_loader
    if pipeline:
        _enable_qkv_pipeline(loader, monkeypatch)
    reduce = torch.distributed.all_reduce
    refs = []

    def peer_failure(ready, **kwargs):
        reduce(ready, **kwargs)
        for weight in loader._qkv_nz.values():
            refs.append(weakref.ref(weight))
            refs.extend(weakref.ref(piece) for piece in getattr(weight, "_vdn_qkv_parts", ()))
        ready.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", peer_failure)
    with pytest.raises(RuntimeError, match="VDN QKV") as error:
        loader.activate()
    assert error.value.__traceback__ is not None
    expected = [0, 1] if pipeline else [1, 0]
    assert sp_votes == [expected]
    assert len(refs) == (12 if pipeline else 3) and all(ref() is None for ref in refs)
    assert loader.executor is None and not loader.gpu_slots and not loader._host_cache
    assert not loader._qkv_nz and not loader._nz_slots and not loader._skip_spans

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    loader.activate()
    with loader.run():
        for index in range(len(loader.layers)):
            with loader.layer(index) as block:
                assert hasattr(block.attn.qkv_proj.w8_weight, "_vdn_qkv_parts") is pipeline
    assert sp_votes == [expected, expected]


def test_qkv_activation_does_not_retry_a_failed_collective(qkv_loader, monkeypatch, sp_votes):
    _enable_qkv_pipeline(qkv_loader, monkeypatch)
    reduction = MagicMock(side_effect=RuntimeError("group failure"))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduction)
    with pytest.raises(RuntimeError, match="group failure"):
        qkv_loader.activate()
    reduction.assert_called_once()
    assert qkv_loader.executor is None and not qkv_loader._host_cache and not qkv_loader._qkv_nz


@pytest.mark.parametrize("case", ["budget", "no_host", "api", "size", "combined", "bias", "width", "scale"])
def test_qkv_pipeline_rejects_incomplete_setup_before_step(qkv_loader, monkeypatch, sp_votes, case):
    loader = qkv_loader
    _enable_qkv_pipeline(loader, monkeypatch)
    attn = loader.layers[-1].attn
    if case == "budget":
        monkeypatch.setenv("VDN_PREFETCH_QKV_NZ_BUDGET", "35")
    elif case == "no_host":
        monkeypatch.delenv("VDN_PREFETCH_HOST_BUDGET")
    elif case == "api":
        del attn.forward_qkv_pipeline
    elif case == "size":
        attn.sp_size = 1
    elif case == "combined":
        attn.split_qkv_aux = False
    elif case == "bias":
        attn.qkv_proj.bias = torch.zeros(3)
    elif case == "width":
        attn.head_dim = 2
    else:
        attn.qkv_proj.w8_scale = torch.ones(2)
    with pytest.raises(ValueError, match="VDN QKV"):
        loader.activate()
    assert sp_votes == [[0, 0]]
    assert not loader._qkv_nz and not loader.gpu_slots


def test_qkv_pipeline_loads_once_and_releases_parts(qkv_loader, monkeypatch):
    loader = qkv_loader
    _enable_qkv_pipeline(loader, monkeypatch)
    loader.activate()
    assert loader.stats["h2d_bytes"] == 18
    refs = []
    with loader.run():
        for i in range(3):
            with loader.layer(i) as layer:
                weight = layer.attn.qkv_proj.w8_weight
                assert torch.equal(torch.cat(weight._vdn_qkv_parts, dim=1), weight)
                refs.extend(weakref.ref(piece) for piece in weight._vdn_qkv_parts)
                del weight
    assert loader.stats["h2d_bytes"] == 36
    assert len(refs) == 9 and all(ref() is not None for ref in refs)
    loader.park_device()
    assert all(ref() is None for ref in refs)


def test_qkv_pipeline_quantizes_once_and_matches_full_projection(monkeypatch):
    import sys

    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection

    projection = AscendW8A8Projection(nn.Linear(4, 12, bias=False, device="meta"))
    projection.w8_weight = torch.arange(48, dtype=torch.int8).reshape(4, 12)
    projection.w8_weight._vdn_prepared_nz = True
    projection.w8_weight._vdn_qkv_parts = tuple(y.contiguous() for y in projection.w8_weight.chunk(3, dim=1))
    projection.w8_scale = torch.arange(1, 13, dtype=torch.float32)
    x = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    quant = MagicMock(return_value=(x.to(torch.int8), torch.tensor([1.0, 2.0])))

    def multiply(a, b, scale, *, pertoken_scale, output_dtype):
        return (a.float().mm(b.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=quant, npu_quant_matmul=multiply))
    reference = projection(x)[0]
    quant.reset_mock()
    project = projection.project_qkv_parts(x, 2, 2)
    parts = [project(i) for i in range(3)]
    assert all(part.shape == (2, 2, 2) for part in parts)
    assert torch.equal(torch.stack(parts, 1).flatten(1), reference)
    quant.assert_called_once()
    assert torch.equal(quant.call_args.args[0], x)
