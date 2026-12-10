# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bounded BF16 VDN layer offload over the native and staged adapter checkpoints."""

import hashlib
import json
import math
from pathlib import Path

import torch

from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv
from vllm_omni.diffusion.models.minimax_h3.offload_manifest import make_tensor_entry, read_weight_sources
from vllm_omni.diffusion.models.minimax_h3.vdnh3 import _BRANCH_KEY


def indexed_sources(root):
    sources, shards = read_weight_sources(root)
    for info in (*sources.values(), *shards):
        info["shard"] = str(root / info["shard"])
    return sources, shards


def branch_sources(path):
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        metadata = stream.read(size)
    entries = json.loads(metadata)
    header_size = size + 8
    file_bytes = path.stat().st_size
    sources = {}
    for name, info in entries.items():
        if name == "__metadata__":
            continue
        match = _BRANCH_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected VDN branch weight {name}")
        start, end = info["data_offsets"]
        if not 0 <= start <= end <= file_bytes - header_size:
            raise ValueError(f"Invalid checkpoint tensor byte range: {name}")
        key = f"blocks.{match.group(1)}.attn.vdn.{match.group(2)}"
        sources[key] = {
            "source_name": name,
            "shard": str(path),
            "file_offset": header_size + start,
            "bytes": end - start,
            "shape": info["shape"],
            "dtype": info["dtype"],
        }
    shards = [
        {
            "shard": str(path),
            "file_bytes": file_bytes,
            "header_bytes": header_size,
            "header_sha256": hashlib.sha256(metadata).hexdigest(),
        }
    ]
    return sources, shards


class VDNLayerOffloader(FileBackedBlockOffloader):
    def __init__(self, model, native: Path, fused: Path, branch: Path, device, *, num_slots=2, w8a8=None):
        base_sources, base_shards = indexed_sources(native)
        fused_sources, fused_shards = indexed_sources(fused)
        branch_map, branch_shards = branch_sources(branch)
        quant_sources, quant_shards = indexed_sources(w8a8) if w8a8 is not None else ({}, [])
        sources = base_sources | fused_sources | branch_map | quant_sources
        blocks = [dict(parameters=[], bytes=0) for _ in model.blocks]
        resident = []
        buffers = dict(model.named_buffers())
        for name, tensor in (*model.named_parameters(), *buffers.items()):
            source = sources[name]
            if tensor.dtype == torch.int8:
                if name not in quant_sources or source["dtype"] != "I8" or source["shape"] != list(tensor.shape):
                    raise ValueError(f"Invalid INT8 checkpoint tensor: {name}")
                if not tensor.is_meta or source["bytes"] != math.prod(tensor.shape):
                    raise ValueError(f"Invalid INT8 slot tensor: {name}")
                entry = {
                    "runtime_name": name,
                    "shape": list(tensor.shape),
                    "dtype": "I8",
                    "bytes": source["bytes"],
                    "sources": [dict(source, concat_offset=0)],
                    "buffer": True,
                }
            else:
                entry = make_tensor_entry(name, tensor, [source], buffer=name in buffers)
            if name.startswith("blocks."):
                if tensor.dtype != torch.bfloat16 and name not in quant_sources:
                    raise ValueError(f"VDN slot cannot represent {name}: {tensor.dtype}")
                block = blocks[int(name.split(".")[1])]
                # Device kernels require aligned operands even for views into a shared slot.
                entry["buffer_offset"] = ((block["bytes"] + 511) // 512) * 512
                block["parameters"].append(entry)
                block["bytes"] = entry["buffer_offset"] + entry["bytes"]
            elif name in buffers:
                parent, _, key = name.rpartition(".")
                source = sources[name]
                with Path(source["shard"]).open("rb") as handle:
                    handle.seek(source["file_offset"])
                    data = bytearray(handle.read(source["bytes"]))
                model.get_submodule(parent)._buffers[key] = torch.frombuffer(data, dtype=tensor.dtype).view(
                    tensor.shape
                )
            else:
                resident.append(entry)
        manifest = {
            "model_path": "/",
            "blocks": blocks,
            "resident_tensors": resident,
            "shards": base_shards + fused_shards + branch_shards + quant_shards,
        }
        super().__init__(model, model.blocks, manifest, device, num_slots=num_slots)
        self.arch = model.arch

    def _block_tensor(self, entry, slot):
        if entry["dtype"] == "BF16":
            return super()._block_tensor(entry, slot)
        dtype = {"I8": torch.int8, "F32": torch.float32}[entry["dtype"]]
        start = entry["buffer_offset"]
        raw = self.gpu_slots[slot].view(torch.int8)[start : start + entry["bytes"]]
        return raw.view(dtype).view(entry["shape"])

    def _convert_weight_layout(self, entry, storage):
        if entry["runtime_name"].endswith(".attn.qkv_proj.weight"):
            storage.copy_(
                _reorder_grouped_qkv_to_qkv(
                    storage,
                    num_query_groups=self.arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=self.arch.attention_head_dim,
                )
            )
