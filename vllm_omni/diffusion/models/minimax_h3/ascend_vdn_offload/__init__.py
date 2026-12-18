# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN checkpoint overlays and layerwise DiT weight streaming."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from io import FileIO
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from ..file_backed_offload import FileBackedBlockOffloader
from ..offload_manifest import CHECKPOINT_DTYPES
from .checkpoint import build_weight_manifest
from .quantized_projection import W8A8_PROJECTIONS, AscendW8A8Projection

if TYPE_CHECKING:
    from ..minimax_h3_transformer import MiniMaxH3DiTModel
    from ..vdnh3 import VDNCheckpoint

_OFFLOAD_HOOK = "minimax_h3_vdn_offload"
logger = init_logger(__name__)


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


class _AscendVDNWeightOffloader(FileBackedBlockOffloader):
    def __init__(self, model: MiniMaxH3DiTModel, manifest: dict, device: torch.device, *, num_slots: int) -> None:
        super().__init__(model, model.blocks, manifest, device, num_slots=num_slots)
        self.arch = model.arch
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

        started = time.perf_counter()
        pinned = []
        try:
            # First-touch the immutable payloads on this thread while it is NUMA-local.
            for block in self.blocks:
                storage = torch.empty(block["bytes"] // 2, dtype=torch.bfloat16, device="cpu", pin_memory=True)
                with memoryview(storage.view(torch.uint8).numpy()) as target:
                    super()._stage_block(block, target)
                pinned.append(storage)
        finally:
            if original_affinity is not None:
                os.sched_setaffinity(0, original_affinity)
        self._host_cache = pinned
        logger.info(
            "VDN_HOST_CACHE device=%s blocks=%d bytes=%d seconds=%.3f",
            self.device,
            len(pinned),
            required,
            time.perf_counter() - started,
        )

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
        """VDN owns its host cache and binds NZ weights to rotating slots."""
        return None

    def _stage_block(self, block: dict, staging: memoryview) -> None:
        if not hasattr(os, "preadv"):
            super()._stage_block(block, staging)
            return

        adaln_spans, other_spans = [], []
        for entry in block["parameters"]:
            spans = adaln_spans if entry["runtime_name"].endswith(".adaln_proj.linear.weight") else other_spans
            row_bytes = math.prod(entry["shape"][1:]) * CHECKPOINT_DTYPES[entry["dtype"]].itemsize
            for source in entry["sources"]:
                shard = source["shard"]
                if shard not in self.handles:
                    self.handles[shard] = FileIO(self.root / shard, "rb")
                start = entry["buffer_offset"] + source["concat_offset"] * row_bytes
                spans.append((self.handles[shard].fileno(), source, start))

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

    def park_device(self) -> None:
        """Release request-scoped device slots while retaining the immutable host cache."""
        try:
            super().deactivate()
        finally:
            if self._read_executor is not None:
                self._read_executor.shutdown(wait=True, cancel_futures=True)
                self._read_executor = None

    def deactivate(self) -> None:
        try:
            self.park_device()
        finally:
            if self._host_cache:
                self._host_cache.clear()
                empty_host_cache = getattr(torch._C, "_host_emptyCache", None)
                if callable(empty_host_cache):
                    empty_host_cache()

    def _convert_weight_layout(self, entry: dict, storage: torch.Tensor) -> None:
        if entry["runtime_name"].endswith(".attn.qkv_proj.weight"):
            from ..minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

            storage.copy_(
                _reorder_grouped_qkv_to_qkv(
                    storage,
                    num_query_groups=self.arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=self.arch.attention_head_dim,
                )
            )

    def activate(self) -> None:
        if self.executor is not None:
            return
        super().activate()
        try:
            assert self.executor is not None
            self.executor.submit(torch.accelerator.set_device_index, self.device).result()
            budget = int(os.getenv("VDN_PREFETCH_HOST_BUDGET", "0"))
            if budget and not self._host_cache:
                self._prepare_host_cache(budget)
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
    *,
    fused_weights_dir: Path,
    w8a8_weights_dir: Path,
    num_slots: int,
) -> tuple[set[str], FileBackedBlockOffloader]:
    """Validate the three checkpoints before making the DiT responsible for streaming."""
    if type(num_slots) is not int or num_slots not in (2, 3):
        raise ValueError("MiniMax-H3 VDN weight streaming requires two or three staging slots")
    if device.type != "npu":
        raise ValueError("MiniMax-H3 VDN W8A8 streaming requires an Ascend device")

    projections = {}
    for index, block in enumerate(model.blocks):
        for path in W8A8_PROJECTIONS:
            name = f"blocks.{index}.{path}"
            projections[name] = AscendW8A8Projection(block.get_submodule(path))

    manifest, host_buffers = build_weight_manifest(
        model, checkpoint, base_transformer, fused_weights_dir, w8a8_weights_dir, projections
    )
    for name, projection in projections.items():
        model.set_submodule(name, projection)
    for name, value in host_buffers.items():
        parent, _, local_name = name.rpartition(".")
        setattr(model.get_submodule(parent), local_name, value)
    offload = _AscendVDNWeightOffloader(model, manifest, device, num_slots=num_slots)
    _mark_loaded_linear_methods(model, offload)
    model.post_load_weights()
    attach_offload(model, offload)
    checkpoint._loras.clear()
    return {name for name, _ in (*model.named_parameters(), *model.named_buffers())}, offload
