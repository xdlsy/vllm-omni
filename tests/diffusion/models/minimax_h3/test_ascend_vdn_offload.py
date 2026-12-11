# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import contextmanager

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader
from vllm_omni.diffusion.models.minimax_h3.offload_manifest import make_tensor_entry

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_file_backed_block_preserves_weight_and_scale_storage():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    block = model.blocks[0]
    block.register_buffer("weight", torch.empty((3, 2), dtype=torch.int8, device="meta"))
    block.register_buffer("scale", torch.empty((2,), dtype=torch.float32, device="meta"))
    weight = make_tensor_entry("blocks.0.weight", block.weight, [dict(shape=[3, 2], dtype="I8", bytes=6)], buffer=True)
    scale = make_tensor_entry("blocks.0.scale", block.scale, [dict(shape=[2], dtype="F32", bytes=8)], buffer=True)
    weight["buffer_offset"] = 0
    scale["buffer_offset"] = 8
    offloader = FileBackedBlockOffloader(
        model,
        model.blocks,
        dict(blocks=[dict(bytes=16, parameters=[weight, scale])], model_path=".", resident_tensors=[]),
        torch.device("cpu"),
    )
    staged_weight = torch.tensor([[1, -2], [3, -4], [5, -6]], dtype=torch.int8)
    staged_scale = torch.tensor([0.25, 0.75], dtype=torch.float32)
    storage = torch.zeros(8, dtype=torch.bfloat16).view(torch.uint8)
    storage[:6] = staged_weight.view(torch.uint8).flatten()
    storage[8:] = staged_scale.view(torch.uint8)
    offloader.gpu_slots = [storage.view(torch.bfloat16)]

    torch.testing.assert_close(offloader._block_tensor(weight, 0), staged_weight, rtol=0, atol=0)
    torch.testing.assert_close(offloader._block_tensor(scale, 0), staged_scale, rtol=0, atol=0)


def test_file_backed_hooks_unwind_on_failed_block():
    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import attach_offload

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


def test_ascend_parallel_checkpoint_reads_handle_short_reads(tmp_path, monkeypatch):
    import os
    from threading import get_ident
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_offload import _AscendVDNWeightOffloader

    original = getattr(os, "preadv", None)
    if original is None:
        pytest.skip("Positional reads require os.preadv")
        return
    model = nn.Module()
    model.arch = SimpleNamespace()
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
            return original(fd, [view], offset)

    monkeypatch.setattr(os, "preadv", read_two_bytes)
    output = bytearray(16)
    try:
        with memoryview(output) as staging:
            offloader._stage_block(layer, staging)
        assert output == b"abcdefghijklWXYZ"
        assert offloader.stats["bytes_read"] == len(output)
        assert len(reader_threads) == 2
    finally:
        offloader.deactivate()
