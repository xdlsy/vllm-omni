# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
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
    save_file({k: v + 2 for k, v in weights.items()}, tmp_path / "new.safetensors")
    (tmp_path / "new.safetensors").replace(tmp_path / "base.safetensors")
    assert prepare() != first and len(calls) == 3
    adapter = tmp_path / "adapters" / "test"
    adapter.mkdir(parents=True)
    (adapter / "adapter_spec.json").write_text("{}", encoding="utf-8")
    prepare()
    assert len(calls) == 4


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
