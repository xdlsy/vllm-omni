# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Map native, fused, VDN-branch, and W8A8 weights into aligned staging slots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ..offload_manifest import make_tensor_entry, read_weight_shard, read_weight_sources
from .quantized_projection import AscendW8A8Projection

if TYPE_CHECKING:
    from ..minimax_h3_transformer import MiniMaxH3DiTModel
    from ..vdnh3 import VDNCheckpoint

_DEVICE_SLOT_ALIGNMENT = 512


def _indexed_sources(root: Path) -> tuple[dict[str, dict], list[dict]]:
    root = root.resolve()
    sources, shards = read_weight_sources(root)
    for entry in (*sources.values(), *shards):
        entry["shard"] = str(root / entry["shard"])
    return sources, shards


def _branch_sources(path: Path) -> tuple[dict[str, dict], dict]:
    from ..vdnh3 import _BRANCH_KEY

    entries, shard = read_weight_shard(path.resolve())
    sources = {}
    for name, info in entries.items():
        match = _BRANCH_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected VDN branch weight: {name}")
        sources[f"blocks.{match.group(1)}.attn.vdn.{match.group(2)}"] = info
    return sources, shard


def _read_host_buffer(tensor: torch.Tensor, source: dict) -> torch.Tensor:
    with Path(source["shard"]).open("rb") as handle:
        handle.seek(source["file_offset"])
        data = bytearray(handle.read(source["bytes"]))
    if len(data) != source["bytes"]:
        raise EOFError(f"Checkpoint ended while reading {source['source_name']}")
    return torch.frombuffer(data, dtype=tensor.dtype).view(tensor.shape)


def build_weight_manifest(
    model: MiniMaxH3DiTModel,
    checkpoint: VDNCheckpoint,
    base_transformer: Path,
    fused_weights_dir: Path,
    w8a8_weights_dir: Path,
    projections: dict[str, AscendW8A8Projection],
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Validate checkpoint coverage before replacing any DiT weights."""
    base, base_shards = _indexed_sources(base_transformer)
    fused, fused_shards = _indexed_sources(fused_weights_dir)
    branch_file, targets = checkpoint.overlay_sources
    branch, branch_shard = _branch_sources(branch_file)
    quantized, quantized_shards = _indexed_sources(w8a8_weights_dir)

    if targets != fused.keys():
        missing = sorted(targets - fused.keys())
        unexpected = sorted(fused.keys() - targets)
        raise ValueError(f"Fused VDN overlay does not match adapter targets: {missing[:5]=}, {unexpected[:5]=}")
    if branch.keys() != model.vdn_parameter_names():
        raise ValueError("VDN linear-branch weights do not match the DiT")

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    quantized_buffers = {}
    for name, projection in projections.items():
        del parameters[f"{name}.weight"]
        quantized_buffers.update({f"{name}.{key}": value for key, value in projection.named_buffers()})
    if quantized.keys() != quantized_buffers.keys():
        missing = sorted(quantized_buffers.keys() - quantized.keys())
        unexpected = sorted(quantized.keys() - quantized_buffers.keys())
        raise ValueError(f"W8A8 overlay does not match DiT projections: {missing[:5]=}, {unexpected[:5]=}")
    buffers.update(quantized_buffers)

    sources = base | fused | branch | quantized
    blocks = [dict(parameters=[], bytes=0) for _ in model.blocks]
    resident = []
    host_buffers = {}
    for name, tensor in (*parameters.items(), *buffers.items()):
        source = sources.get(name)
        if source is None:
            raise ValueError(f"VDN checkpoints do not cover tensor: {name}")
        entry = make_tensor_entry(name, tensor, [source], buffer=name in buffers)
        if name.startswith("blocks."):
            block = blocks[int(name.split(".", 2)[1])]
            offset = ((block["bytes"] + _DEVICE_SLOT_ALIGNMENT - 1) // _DEVICE_SLOT_ALIGNMENT) * _DEVICE_SLOT_ALIGNMENT
            entry["buffer_offset"] = offset
            block["parameters"].append(entry)
            block["bytes"] = offset + entry["bytes"]
        elif entry["buffer"]:
            host_buffers[name] = _read_host_buffer(tensor, source)
        else:
            resident.append(entry)

    for block in blocks:
        block["bytes"] += block["bytes"] % 2

    return {
        "model_path": str(base_transformer),
        "blocks": blocks,
        "resident_tensors": resident,
        "shards": [*base_shards, *fused_shards, branch_shard, *quantized_shards],
    }, host_buffers
