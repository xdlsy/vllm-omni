# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN checkpoint overlays and layerwise DiT weight streaming."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from .file_backed_offload import FileBackedBlockOffloader
from .offload_manifest import make_tensor_entry, read_weight_shard, read_weight_sources

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from .minimax_h3_transformer import MiniMaxH3DiTModel
    from .npu.vdn_quantization import AscendW8A8Projection
    from .vdnh3 import VDNCheckpoint

logger = init_logger(__name__)
_OFFLOAD_HOOK = "minimax_h3_vdn_offload"
VDN_OFFLOAD = "minimax_h3_ascend_vdn_offload"


class AscendVDNOffloadConfig(BaseModel):
    """Cache overlays under VLLM_CACHE_ROOT by default, or supply both prepared directories."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fused_weights_dir: Path | None = None
    w8a8_weights_dir: Path | None = None
    cache_dir: Path | None = None
    num_slots: Annotated[int, Field(strict=True, ge=2, le=3)] = 3

    @field_validator("fused_weights_dir", "w8a8_weights_dir", "cache_dir")
    @classmethod
    def validate_absolute_path(cls, path: Path | None) -> Path | None:
        if path is not None and not path.is_absolute():
            raise ValueError("Weight directories must be absolute paths")
        return path

    @model_validator(mode="after")
    def check_sources(self):
        if (self.fused_weights_dir is None) != (self.w8a8_weights_dir is None):
            raise ValueError("Supply both fused_weights_dir and w8a8_weights_dir or omit both")
        if self.cache_dir is not None and self.fused_weights_dir is not None:
            raise ValueError("cache_dir is only used for automatic VDN weight preparation")
        return self

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "AscendVDNOffloadConfig | None":
        return cls.model_validate(config[VDN_OFFLOAD]) if config and VDN_OFFLOAD in config else None

    def check_execution(self, config: OmniDiffusionConfig, *, native_ref2va: bool, dit_offloaded: bool) -> None:
        parallel = config.parallel_config
        degrees = (parallel.ulysses_degree, parallel.ring_degree, parallel.allgather_degree)
        if not native_ref2va or parallel.tensor_parallel_size != 1 or degrees != (8, 1, 1):
            raise ValueError("Ascend VDN weight streaming requires native Ref2VA with SP8 and DiT TP1")
        if (
            parallel.ulysses_mode != "strict"
            or parallel.ulysses_a2a_backend == "copy_engine"
            or parallel.ulysses_overlap_chunks
        ):
            raise ValueError("Ascend VDN weight streaming requires strict Ulysses with unchunked HCCL all-to-all")
        if not config.enforce_eager or config.step_execution or config.streaming_output:
            raise ValueError("Ascend VDN weight streaming requires eager, non-streaming full-request execution")
        if (
            dit_offloaded
            or config.additional_config.get("minimax_h3_file_backed_offload")
            or parallel.use_hsdp
            or config.host_weight_runtime_mode != "disabled"
            or config.weight_transfer_config is not None
            or config.weight_sharing is not None
        ):
            raise ValueError("Ascend VDN weight streaming cannot be combined with another DiT weight owner")


_DEVICE_SLOT_ALIGNMENT = 512


def _read_host_buffer(tensor: torch.Tensor, source: dict) -> torch.Tensor:
    with Path(source["shard"]).open("rb") as handle:
        handle.seek(source["file_offset"])
        data = bytearray(handle.read(source["bytes"]))
    if len(data) != source["bytes"]:
        raise EOFError(f"Checkpoint ended while reading {source['source_name']}")
    return torch.frombuffer(data, dtype=tensor.dtype).view(tensor.shape)


def _check_keys(label, sources, expected):
    if sources.keys() != expected:
        missing = sorted(expected - sources.keys())[:5]
        extra = sorted(sources.keys() - expected)[:5]
        raise ValueError(f"{label} overlay mismatch: {missing=}, {extra=}")


def _write_overlay(destination, base, checkpoint, arch, projections, device, names):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .npu.vdn_quantization import quantize_projection

    groups = defaultdict(list)
    for name in names:
        block = int(name.split(".")[1]) if name.startswith("blocks.") else -1
        groups[block].append(name)

    index = {}
    for block, names in groups.items():
        tensors = {}
        for name in names:
            with safe_open(base[name]["shard"], framework="pt", device="cpu") as source:
                weight = checkpoint._fuse(name, source.get_tensor(name).to(device))
            key = name.removesuffix(".weight")
            if key in projections:
                values, scales = quantize_projection(key, weight, arch)
                tensors[f"{key}.w8_weight"] = values
                tensors[f"{key}.w8_scale"] = scales
            else:
                tensors[name] = weight.cpu().contiguous()
            del weight
        filename = f"block-{block}.safetensors"
        save_file(tensors, destination / filename)
        index.update(dict.fromkeys(tensors, filename))
    (destination / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")


def _cached_overlay(root, base, checkpoint, arch, projections, device):
    """One writer per source revision, shared across SP ranks on the same filesystem."""
    from filelock import FileLock

    if root is None:
        from vllm import envs

        root = Path(envs.VLLM_CACHE_ROOT) / "minimax_h3_vdn"
    root.mkdir(parents=True, exist_ok=True)
    _, targets = checkpoint.overlay_sources
    names = sorted(targets | {f"{key}.weight" for key in projections})
    paths = {Path(base[name]["shard"]) for name in names}
    paths.update(p for p in (checkpoint.root / "adapters").glob("*/*") if p.is_file())
    revisions = []
    for path in sorted(paths):
        stat = path.stat()
        revisions.append((str(path.absolute()), str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    # Bump when the fusion, quantization or serialized layout changes.
    identity = [
        1,
        arch.num_attention_heads,
        arch.attention_head_dim,
        sorted(projections),
        revisions,
        [base[name] for name in names],
    ]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination = root / key
    with FileLock(str(root / f"{key}.lock")):
        if not destination.exists():
            logger.info("Preparing MiniMax-H3 VDN fused and W8A8 weights in %s", destination)
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "overlay"
                stage.mkdir()
                _write_overlay(stage, base, checkpoint, arch, projections, device, names)
                stage.rename(destination)
        else:
            logger.info("Reusing MiniMax-H3 VDN weights from %s", destination)
    return read_weight_sources(destination, absolute=True)


def build_weight_manifest(
    model: MiniMaxH3DiTModel,
    checkpoint: VDNCheckpoint,
    base_transformer: Path,
    config: AscendVDNOffloadConfig,
    projections: dict[str, AscendW8A8Projection],
    device: torch.device,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Validate checkpoint coverage before replacing any DiT weights."""
    base, base_shards = read_weight_sources(base_transformer, absolute=True)
    branch_file, targets = checkpoint.overlay_sources
    entries, branch_shard = read_weight_shard(branch_file.resolve())
    branch = {checkpoint.branch_name(name): entry for name, entry in entries.items()}
    _check_keys("VDN branch", branch, model.vdn_parameter_names())

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    quantized_buffers = {}
    for name, projection in projections.items():
        del parameters[f"{name}.weight"]
        quantized_buffers.update({f"{name}.{key}": value for key, value in projection.named_buffers()})
    if config.fused_weights_dir is None:
        overlay, shards = _cached_overlay(config.cache_dir, base, checkpoint, model.arch, projections, device)
        # Quantized projections consume the fused values directly, without a second BF16 copy.
        remaining = targets - {f"{name}.weight" for name in projections}
        _check_keys("Cached VDN", overlay, remaining | quantized_buffers.keys())
    else:
        fused, shards = read_weight_sources(config.fused_weights_dir, absolute=True)
        quantized, quantized_shards = read_weight_sources(config.w8a8_weights_dir, absolute=True)
        _check_keys("Fused VDN", fused, targets)
        _check_keys("W8A8", quantized, quantized_buffers.keys())
        overlay = fused | quantized
        shards.extend(quantized_shards)
    buffers.update(quantized_buffers)

    sources = base | overlay | branch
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
        "shards": [*base_shards, *shards, branch_shard],
    }, host_buffers


class _OffloadScopeHook(ModelHook):
    def __init__(self, scope):
        self._scope = scope

    def new_forward(self, module, *args, **kwargs):
        with self._scope():
            return self.fn_ref.original_forward(*args, **kwargs)


def attach_offload(model: nn.Module, offload: FileBackedBlockOffloader) -> None:
    """Tie staged weight lifetimes to DiT and block forwards, including exceptions."""
    scopes = [(model, offload.run)]
    scopes.extend((block, partial(offload.layer, index)) for index, block in enumerate(model.blocks))
    with ExitStack() as rollback:
        for module, scope in scopes:
            registry = HookRegistry.get_or_create(module)
            if registry.get_hook(_OFFLOAD_HOOK) is not None:
                raise RuntimeError("MiniMax-H3 VDN weight streaming is already installed")
            rollback.callback(registry.remove_hook, _OFFLOAD_HOOK)
            registry.register_hook(_OFFLOAD_HOOK, _OffloadScopeHook(scope))
        rollback.pop_all()


class VDNBlockOffloader(FileBackedBlockOffloader):
    def __init__(self, model: MiniMaxH3DiTModel, manifest: dict, device: torch.device, *, num_slots: int) -> None:
        super().__init__(model, model.blocks, manifest, device, num_slots=num_slots)
        self._read_executor: ThreadPoolExecutor | None = None

    @staticmethod
    def _pread_spans(spans: list[tuple[int, dict, int]], staging: memoryview) -> int:
        total = 0
        for fd, source, start in spans:
            length = source["bytes"]
            read = 0
            while read < length:
                with staging[start + read : start + length] as target:
                    count = os.preadv(fd, [target], source["file_offset"] + read)
                if not count:
                    raise EOFError(f"Checkpoint ended while reading {source['source_name']}")
                read += count
            total += read
        return total

    def begin_step(self, step: int, remaining: int, *, workspace: int | None = None) -> None:
        """Streaming rotates staging slots without allocating a second device cache."""
        return None

    def _stage_block(self, block: dict, staging: memoryview) -> None:
        if not hasattr(os, "preadv"):
            super()._stage_block(block, staging)
            return

        adaln_spans, other_spans = [], []
        for name, source, start in self._spans(block):
            spans = adaln_spans if name.endswith(".adaln_proj.linear.weight") else other_spans
            spans.append((self._handle(source["shard"]).fileno(), source, start))

        if not adaln_spans or not other_spans:
            super()._stage_block(block, staging)
            return

        if self._read_executor is None:
            self._read_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adaln-read")

        started = time.perf_counter()
        adaln = self._read_executor.submit(self._pread_spans, adaln_spans, staging)
        try:
            other_bytes = self._pread_spans(other_spans, staging)
        finally:
            adaln_bytes = adaln.result()
        self.stats["bytes_read"] += other_bytes + adaln_bytes
        self.stats["read_seconds"] += time.perf_counter() - started

    def deactivate(self) -> None:
        try:
            super().deactivate()
        finally:
            if self._read_executor is not None:
                self._read_executor.shutdown(wait=True, cancel_futures=True)
                self._read_executor = None

    def activate(self) -> None:
        if self.executor is not None:
            return
        super().activate()
        try:
            assert self.executor is not None
            self.executor.submit(torch.accelerator.set_device_index, self.device).result()
        except BaseException:
            self.deactivate()
            raise


def _mark_loaded_linear_methods(model: nn.Module, offload: FileBackedBlockOffloader) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    for module_name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(method, QuantizeMethodBase):
            continue
        meta_names = {
            f"{module_name}.{name}" if module_name else name
            for name, tensor in (*module.named_parameters(), *module.named_buffers())
            if tensor.is_meta
        }
        if not meta_names:
            continue
        if type(method) is not UnquantizedLinearMethod or not meta_names <= offload.targets.keys():
            raise ValueError(f"Unsupported MiniMax-H3 VDN file-backed layer: {module_name}")
        module._already_called_process_weights_after_loading = True


def install_ascend_vdn_offload(
    model: MiniMaxH3DiTModel,
    checkpoint: VDNCheckpoint,
    device: torch.device,
    base_transformer: Path,
    config: AscendVDNOffloadConfig,
) -> tuple[set[str], FileBackedBlockOffloader]:
    """Prepare and validate weight sources before enabling DiT streaming."""
    if device.type != "npu":
        raise ValueError("MiniMax-H3 VDN W8A8 streaming requires an Ascend device")

    from .npu.vdn_quantization import W8A8_PROJECTIONS, AscendW8A8Projection

    projections = {
        f"blocks.{index}.{path}": AscendW8A8Projection(block.get_submodule(path))
        for index, block in enumerate(model.blocks)
        for path in W8A8_PROJECTIONS
    }

    manifest, host_buffers = build_weight_manifest(model, checkpoint, base_transformer, config, projections, device)
    for name, projection in projections.items():
        model.set_submodule(name, projection)
    for name, value in host_buffers.items():
        parent, _, local_name = name.rpartition(".")
        setattr(model.get_submodule(parent), local_name, value)
    offload = VDNBlockOffloader(model, manifest, device, num_slots=config.num_slots)
    _mark_loaded_linear_methods(model, offload)
    model.post_load_weights()
    attach_offload(model, offload)
    checkpoint.release_loras()
    return {name for name, _ in (*model.named_parameters(), *model.named_buffers())}, offload
