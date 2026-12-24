# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN checkpoint overlays and layerwise DiT weight streaming."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from ..file_backed_offload import FileBackedBlockOffloader
from ..offload_manifest import make_tensor_entry, read_weight_shard, read_weight_sources

if TYPE_CHECKING:
    from ..minimax_h3_transformer import MiniMaxH3DiTModel
    from ..vdnh3 import AscendVDNOffloadConfig, VDNCheckpoint
    from .vdn_quantization import AscendW8A8Projection

_OFFLOAD_HOOK = "minimax_h3_vdn_offload"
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
        from .vdn_quantization import _cached_overlay

        overlay, shards = _cached_overlay(config.cache_dir, base | branch, checkpoint, model.arch, projections, device)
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
        self._host_cache: list[torch.Tensor] = []

    def _prepare_host_cache(self, budget: int) -> None:
        required = sum(block["bytes"] for block in self.blocks)
        if required > budget:
            raise ValueError(f"VDN host cache needs {required} bytes per worker, budget is {budget}")

        original_affinity = None
        cpu_sets = os.getenv("VDN_PREFETCH_CPU_SETS")
        if cpu_sets:
            try:
                lo, hi = map(int, cpu_sets.split(",")[self.device.index].split("-"))
            except (IndexError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid VDN_PREFETCH_CPU_SETS entry for {self.device}") from error
            original_affinity = os.sched_getaffinity(0)
            local_cpus = original_affinity.intersection(range(lo, hi + 1))
            if not local_cpus:
                raise ValueError(f"No configured NUMA-local CPUs available for {self.device}")
            os.sched_setaffinity(0, local_cpus)

        pinned = []
        try:
            for index, block in enumerate(self.blocks):
                storage = torch.empty(block["bytes"] // 2, dtype=torch.bfloat16, device="cpu", pin_memory=True)
                self._read_block(index, storage)
                pinned.append(storage)
        finally:
            if original_affinity is not None:
                os.sched_setaffinity(0, original_affinity)
        self._host_cache = pinned

    def _host_block(self, index: int, slot: int) -> torch.Tensor:
        if self._host_cache:
            return self._host_cache[index]
        return super()._host_block(index, slot)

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
            self.park_device()
        finally:
            self._host_cache.clear()

    def park_device(self) -> None:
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
            budget = int(os.getenv("VDN_PREFETCH_HOST_BUDGET", "0"))
            if budget and not self._host_cache:
                self._prepare_host_cache(budget)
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

    from .vdn_quantization import AscendW8A8Projection, projection_names

    projections = {
        f"blocks.{index}.{path}": AscendW8A8Projection(block.get_submodule(path))
        for index, block in enumerate(model.blocks)
        for path in projection_names(block, config.extended_int8)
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
