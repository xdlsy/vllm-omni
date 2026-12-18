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


def _find_online_layers(model: MiniMaxH3DiTModel) -> dict[str, torch.nn.Module]:
    from vllm_omni.quantization.int8_config import NPUInt8OnlineLinearMethod

    from .quantized_projection import W8A8_PROJECTIONS

    expected = {"condition_proj"}
    for index, block in enumerate(model.blocks):
        branch = block.attn.vdn
        paths = (
            *W8A8_PROJECTIONS,
            "attn.vdn.linear_attention.beta_proj",
            "attn.vdn.linear_attention.output_gate.down",
            "attn.vdn.linear_attention.output_gate.up",
            "attn.vdn.to_out_linear",
        )
        expected.update(f"blocks.{index}.{path}" for path in paths)
        if branch.softmax_gate is not None:
            expected.add(f"blocks.{index}.attn.vdn.softmax_gate.up")
    expected.update(
        f"token_refiner.blocks.{index}.{path}"
        for index in range(len(model.token_refiner.blocks))
        for path in W8A8_PROJECTIONS
    )
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(getattr(layer, "quant_method", None), NPUInt8OnlineLinearMethod)
    }
    if expected != layers.keys():
        raise ValueError(
            f"VDN online INT8 coverage mismatch: missing={sorted(expected - layers.keys())}, "
            f"unexpected={sorted(layers.keys() - expected)}"
        )
    return layers


def _online_sources(
    model: MiniMaxH3DiTModel,
    sources: dict[str, dict],
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, torch.Tensor]]:
    from vllm_omni.quantization.int8_config import quantize_npu_int8_weight

    from ..minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    generated_sources = {}
    generated_tensors = {}
    for name, layer in _find_online_layers(model).items():
        weight_name = f"{name}.weight"
        source = sources[weight_name]
        make_tensor_entry(weight_name, layer.weight, [source])
        weight = _read_host_buffer(layer.weight, source)
        if name.endswith(".attn.qkv_proj"):
            weight = _reorder_grouped_qkv_to_qkv(
                weight,
                num_query_groups=model.arch.num_attention_heads,
                heads_per_group=1,
                head_dim=model.arch.attention_head_dim,
            )
        values, scales = quantize_npu_int8_weight(weight.to(device))
        for local_name, data, dtype in (("weight", values, "I8"), ("weight_scale", scales, "F32")):
            runtime_name = f"{name}.{local_name}"
            generated_tensors[runtime_name] = data.cpu()
            generated_sources[runtime_name] = dict(
                generated_key=runtime_name,
                shape=list(data.shape),
                dtype=dtype,
                bytes=data.numel() * data.element_size(),
            )
            layer.register_parameter(local_name, torch.nn.Parameter(torch.empty_like(data, device="meta"), False))
        layer._already_called_process_weights_after_loading = True
    return generated_sources, generated_tensors


def build_weight_manifest(
    model: MiniMaxH3DiTModel,
    checkpoint: VDNCheckpoint,
    base_transformer: Path,
    fused_weights_dir: Path,
    w8a8_weights_dir: Path | None,
    projections: dict[str, AscendW8A8Projection],
    *,
    online_device: torch.device | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Validate checkpoint coverage before replacing any DiT weights."""
    base, base_shards = _indexed_sources(base_transformer)
    fused, fused_shards = _indexed_sources(fused_weights_dir)
    branch, branch_shard = _branch_sources(checkpoint._branch_file)
    quantized, quantized_shards = _indexed_sources(w8a8_weights_dir) if w8a8_weights_dir else ({}, [])

    targets = set(checkpoint._loras)
    if targets != fused.keys():
        missing = sorted(targets - fused.keys())
        unexpected = sorted(fused.keys() - targets)
        raise ValueError(f"Fused VDN overlay does not match adapter targets: {missing[:5]=}, {unexpected[:5]=}")
    if branch.keys() != model.vdn_parameter_names():
        raise ValueError("VDN linear-branch weights do not match the DiT")

    sources = base | fused | branch | quantized
    generated_tensors: dict[str, torch.Tensor] = {}
    if online_device is not None:
        generated_sources, generated_tensors = _online_sources(model, sources, online_device)
        sources.update(generated_sources)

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

    blocks, resident, host_buffers, host_parameters = _partition_weights(
        len(model.blocks),
        parameters,
        buffers,
        sources,
        offload_adaln=model.adaln_cache.offload_weights,
    )
    return {
        "model_path": str(base_transformer),
        "blocks": blocks,
        "resident_tensors": resident,
        "generated_tensors": generated_tensors,
        "host_parameters": host_parameters,
        "shards": [*base_shards, *fused_shards, branch_shard, *quantized_shards],
    }, host_buffers


def _partition_weights(
    num_blocks: int,
    parameters: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    sources: dict[str, dict],
    *,
    offload_adaln: bool,
) -> tuple[list[dict], list[dict], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    blocks = [dict(parameters=[], bytes=0) for _ in range(num_blocks)]
    resident = []
    host_buffers = {}
    host_parameters = {}
    for name, tensor in (*parameters.items(), *buffers.items()):
        source = sources.get(name)
        if source is None:
            raise ValueError(f"VDN checkpoints do not cover tensor: {name}")
        if offload_adaln and ".adaln_proj.linear." in name:
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"VDN AdaLN CPU offload requires BF16: {name}")
            make_tensor_entry(name, torch.empty_like(tensor, device="meta"), [source])
            host_parameters[name] = _read_host_buffer(tensor, source)
            continue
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

    return blocks, resident, host_buffers, host_parameters
