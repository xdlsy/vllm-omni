# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from contextlib import contextmanager

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_config import AscendVDNOffloadConfig
from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader
from vllm_omni.diffusion.models.minimax_h3.offload_manifest import make_tensor_entry, read_weight_sources

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("projection", ["qkv", "fc1"])
def test_staged_projection_preserves_output_channels(projection, monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.quantized_projection import AscendW8A8Projection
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
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.offloader import attach_offload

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

    class Offloader:
        @contextmanager
        def run(self):
            active.append("run")
            try:
                yield
            finally:
                assert active.pop() == "run"

        @contextmanager
        def layer(self, index):
            active.append(index)
            try:
                yield
            finally:
                assert active.pop() == index

    active: list[str | int] = []
    model = Model()
    attach_offload(model, Offloader())

    with pytest.raises(RuntimeError, match="block failed"):
        model(1, fail=True)
    assert not active

    assert model(1) == 2
    assert not active


@pytest.mark.parametrize("positional", [True, False])
def test_ascend_checkpoint_reads(tmp_path, monkeypatch, positional):
    import os
    from threading import get_ident

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload.offloader import _AscendVDNWeightOffloader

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
    offloader = _AscendVDNWeightOffloader(model, manifest, torch.device("cpu"), num_slots=2)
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
    finally:
        offloader.deactivate()


@pytest.mark.parametrize("slots", [True, 1, 4, "2"])
def test_weight_streaming_config_rejects_unsupported_slot_counts(tmp_path, slots):
    with pytest.raises(ValueError, match="num_slots"):
        AscendVDNOffloadConfig.model_validate(
            {
                "fused_weights_dir": str(tmp_path / "fused"),
                "w8a8_weights_dir": str(tmp_path / "int8"),
                "num_slots": slots,
            }
        )


def test_weight_streaming_config_rejects_unrecognized_options(tmp_path):
    with pytest.raises(ValueError, match="extra_forbidden"):
        AscendVDNOffloadConfig.model_validate(
            {"fused_weights_dir": str(tmp_path / "fused"), "w8a8_weights_dir": str(tmp_path / "int8"), "unknown": False}
        )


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
    assert sources["weight"]["file_offset"] == len(prefix)
    assert shards[0]["file_bytes"] == len(prefix) + 4
    path.write_bytes(prefix + b"a")
    with pytest.raises(ValueError, match="byte range"):
        read_weight_sources(tmp_path)
    path.write_bytes(prefix[:-1])
    with pytest.raises(ValueError, match="header size"):
        read_weight_sources(tmp_path)
