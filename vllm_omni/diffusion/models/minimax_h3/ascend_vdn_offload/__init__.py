# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN checkpoint overlays and layerwise DiT weight streaming."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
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
_SHORTCONV_FILTERS = {
    "k_sp": (7168, 1, 5, 5),
    "k_tm": (7168, 1, 5),
    "v_sp": (7168, 1, 5, 5),
    "v_tm": (7168, 1, 5),
}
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


def _short_conv_cache(attn: nn.Module, *, frozen: bool = False) -> nn.Module | None:
    """Use the SDK cache lifecycle API, with a fallback for older layers."""
    lookup = getattr(attn, "short_conv_cache", None)
    if callable(lookup):
        return lookup(frozen=frozen)
    options = getattr(attn, "options", None)
    if frozen and (getattr(attn, "sp_size", None) != 8 or getattr(options, "linear_backend", None) != "fla_npu"):
        return None
    branch = getattr(getattr(attn, "vdn", None), "linear_attention", None)
    return getattr(branch, "short_conv", None)


class _AscendVDNWeightOffloader(FileBackedBlockOffloader):
    _qbmm_swiglu: bool = False
    _eagle_swiglu_nz: bool = False

    def __init__(
        self,
        model: MiniMaxH3DiTModel,
        manifest: dict,
        device: torch.device,
        *,
        num_slots: int,
        weight_nz: bool = False,
        qbmm_swiglu: bool = False,
    ) -> None:
        super().__init__(model, model.blocks, manifest, device, num_slots=num_slots)
        self.arch = model.arch
        self._generated_tensors: dict[str, torch.Tensor] = manifest.get("generated_tensors", {})
        self._weight_nz = weight_nz
        self._qbmm_swiglu = qbmm_swiglu
        self._eagle_swiglu_nz = weight_nz and qbmm_swiglu
        self._eagle_swiglu_nz_blocks: set[int] = set()
        self._nz_probe_passed: bool | None = None
        self._pretranspose_host_fc1 = os.getenv("VDN_PREFETCH_PRETRANSPOSE_FC1") == "1"
        self._pretransposed_fc1: set[str] = set()
        self._nz_slots: list[dict[str, torch.Tensor]] = []
        self._read_executor: ThreadPoolExecutor | None = None
        self._host_cache: list[torch.Tensor] = []
        self._frozen_shortconvs: dict[int, nn.Module] = {}
        self._shortconv_source = object()

    def _find_frozen_shortconvs(self) -> dict[int, nn.Module]:
        """Select the SP8 FLA filters supplied by the immutable pinned checkpoint."""
        if self.device.type != "npu" or len(self._host_cache) != len(self.blocks):
            return {}
        selected = {}
        for index, (layer, block) in enumerate(zip(self.layers, self.blocks, strict=True)):
            attn = getattr(layer, "attn", None)
            short_conv = _short_conv_cache(attn, frozen=True)
            if not all(
                callable(getattr(short_conv, method, None))
                for method in (
                    "frozen_frontend_scope", "frozen_frontend_counts", "clear_slot_frontend_cache",
                    "clear_frontend_cache",
                )
            ):
                continue
            if self._has_frozen_filters(index, block):
                selected[index] = short_conv
        return selected

    @staticmethod
    def _has_frozen_filters(index: int, block: dict) -> bool:
        prefix = f"blocks.{index}.attn.vdn.linear_attention.short_conv."
        filters = {
            entry["runtime_name"][len(prefix):]: entry
            for entry in block["parameters"]
            if entry["runtime_name"].startswith(prefix)
        }
        if filters.keys() != {f"{name}.weight" for name in _SHORTCONV_FILTERS}:
            return False
        for name, shape in _SHORTCONV_FILTERS.items():
            entry = filters[f"{name}.weight"]
            sources = entry["sources"]
            if (
                entry["dtype"] != "BF16" or tuple(entry["shape"]) != shape or entry["buffer"]
                or len(sources) != 1 or "generated_key" in sources[0]
            ):
                return False
        return True

    def _nz_projection(self, entry: dict) -> tuple[str, tuple[int, ...]] | None:
        _, _, path = entry["runtime_name"].split(".", 2)
        projection = path.rsplit(".", 1)[0]
        if not path.endswith((".weight", ".w8_weight")) or projection not in W8A8_PROJECTIONS or entry["dtype"] != "I8":
            return None
        shape = tuple(entry["shape"])
        if self._qbmm_swiglu and projection == "mlp.fc1":
            if not self._eagle_swiglu_nz:
                return None
            from mindiesd.layers.vdn_weight_layout import eagle_swiglu_nz_shape

            eagle_shape = eagle_swiglu_nz_shape(shape)
            return (projection, eagle_shape) if eagle_shape is not None else None
        return projection, shape

    def _probe_weight_nz(self) -> bool:
        from mindiesd.layers.vdn_weight_layout import nz_weights_available, probe_nz_weights

        if not nz_weights_available(self.device):
            logger.warning_once("VDN weight NZ is unavailable on %s; retaining ND", self.device)
            return False
        try:
            probe_nz_weights(self.device, torch.int8)
        except (RuntimeError, TypeError) as error:
            logger.warning_once("VDN weight NZ probe failed on %s; retaining ND: %s", self.device, error)
            return False
        return True

    def _plan_nz_slots(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        incompatible: set[str] = set()
        for index, block in enumerate(self.blocks):
            for entry in block["parameters"]:
                projection = self._nz_projection(entry)
                if projection is None:
                    continue
                key, shape = projection
                if self._eagle_swiglu_nz and key == "mlp.fc1":
                    self._eagle_swiglu_nz_blocks.add(index)
                if shapes.setdefault(key, shape) != shape:
                    incompatible.add(key)
        for key in incompatible:
            shapes.pop(key)
            logger.warning_once("VDN retains ND for streamed projection %s with varying weight shapes", key)
        return shapes

    def _allocate_nz_slots(self) -> None:
        from mindiesd.layers.vdn_weight_layout import allocate_nz_weight, nz_weight_bytes

        if self._nz_probe_passed is None:
            self._nz_probe_passed = self._probe_weight_nz()
        if not self._nz_probe_passed:
            return
        if self._eagle_swiglu_nz:
            from mindiesd.layers.vdn_weight_layout import eagle_swiglu_available

            if not eagle_swiglu_available(self.device):
                self._eagle_swiglu_nz = False
                logger.warning_once("VDN Eagle SwiGLU NZ is unavailable on %s; retaining ND", self.device)
        shapes = self._plan_nz_slots()
        with self.copy_stream:
            self._nz_slots = [
                {key: allocate_nz_weight(shape, torch.int8, self.device) for key, shape in shapes.items()}
                for _ in range(self.num_slots)
            ]
        nz_bytes = self.num_slots * sum(nz_weight_bytes(shape, torch.int8) for shape in shapes.values())
        logger.info("VDN_WEIGHT_NZ enabled device=%s slots=%d padded_bytes=%d", self.device, self.num_slots, nz_bytes)
        if self._eagle_swiglu_nz and "mlp.fc1" in shapes:
            logger.info(
                "VDN_EAGLE_SWIGLU_WEIGHT_NZ device=%s slots=%d weight_shape=%s",
                self.device,
                self.num_slots,
                shapes["mlp.fc1"],
            )

    def _restore_offloaded_tensors(self, entries: list[dict]) -> None:
        indices = {
            int(entry["runtime_name"].split(".", 2)[1]) for entry in entries if ".short_conv." in entry["runtime_name"]
        }
        for index in indices:
            short_conv = _short_conv_cache(self.layers[index].attn)
            clear = getattr(short_conv, "clear_slot_frontend_cache", None)
            if not callable(clear):
                clear = getattr(short_conv, "clear_frontend_cache", None)
            if callable(clear):
                clear()
        super()._restore_offloaded_tensors(entries)

    def _prepare_prefetched_weights(self, block: dict, slot: int) -> None:
        super()._prepare_prefetched_weights(block, slot)
        if not self._nz_slots:
            return
        for entry in block["parameters"]:
            projection = self._nz_projection(entry)
            if projection is None:
                continue
            key, _ = projection
            storage = self._nz_slots[slot].get(key)
            if storage is None:
                continue
            source = self._block_tensor(entry, slot)
            if self._eagle_swiglu_nz and key == "mlp.fc1":
                if entry["runtime_name"] in self._pretransposed_fc1:
                    storage.copy_(source.t())
                else:
                    from mindiesd.layers.vdn_weight_layout import copy_eagle_swiglu_nz

                    copy_eagle_swiglu_nz(storage, source)
            else:
                storage.copy_(source)


    @staticmethod
    def _transposed_fc1_view(block_storage: torch.Tensor, entry: dict) -> torch.Tensor:
        start = entry["buffer_offset"]
        raw = block_storage.view(torch.uint8)[start : start + entry["bytes"]]
        rows, columns = entry["shape"]
        return raw.view(torch.int8).view(columns, rows)

    def _block_tensor(self, entry: dict, slot: int | torch.Tensor) -> torch.Tensor:
        if isinstance(slot, torch.Tensor):
            return super()._block_tensor(entry, slot)
        if entry["runtime_name"] in self._pretransposed_fc1:
            return self._transposed_fc1_view(self.gpu_slots[slot], entry).t()
        return super()._block_tensor(entry, slot)

    def _bind_tensor(self, entry: dict, storage: torch.Tensor) -> None:
        super()._bind_tensor(entry, storage)
        if entry["runtime_name"] in self._pretransposed_fc1 and not storage.is_meta:
            module, name = self.targets[entry["runtime_name"]]
            module.get_parameter(name)._vdn_pretransposed_fc1 = True

    def _prepared_block_tensor(self, entry: dict, slot: int) -> torch.Tensor:
        if self._nz_slots and (projection := self._nz_projection(entry)) is not None:
            key, _ = projection
            # The ND [K,N] parameter remains the unfused and ND Eagle fallback.
            if not (self._eagle_swiglu_nz and key == "mlp.fc1"):
                if (storage := self._nz_slots[slot].get(key)) is not None:
                    return storage
        return super()._prepared_block_tensor(entry, slot)

    @contextmanager
    def layer(self, index: int) -> Generator[nn.Module, None, None]:
        short_conv = self._frozen_shortconvs.get(index)
        with super().layer(index) as block, ExitStack() as scoped:
            if short_conv is not None:
                scoped.enter_context(short_conv.frozen_frontend_scope(self._shortconv_source))
            storage = None
            if index in self._eagle_swiglu_nz_blocks and self._nz_slots:
                storage = self._nz_slots[index % self.num_slots].get("mlp.fc1")
            if storage is None:
                yield block
                return
            projection = block.mlp.fc1
            projection._eagle_swiglu_weight_nz = storage
            try:
                yield block
            finally:
                del projection._eagle_swiglu_weight_nz

    @contextmanager
    def run(self) -> Generator[None, None, None]:
        try:
            with super().run():
                before = self._frozen_frontend_counts()
                yield
        except BaseException:
            self._clear_frozen_frontends()
            raise
        if self._frozen_shortconvs:
            fills, hits = self._frozen_frontend_counts()
            logger.info(
                "VDN_SHORTCONV_CACHE device=%s fills=%d hits=%d", self.device, fills - before[0], hits - before[1]
            )

    def _frozen_frontend_counts(self) -> tuple[int, int]:
        fills = hits = 0
        for short_conv in self._frozen_shortconvs.values():
            block_fills, block_hits = short_conv.frozen_frontend_counts()
            fills += block_fills
            hits += block_hits
        return fills, hits

    def _prepare_host_cache(self, budget: int) -> None:
        required = self._host_cache_peak_bytes()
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
        try:
            # First-touch the immutable payloads on this thread while it is NUMA-local.
            for block in self.blocks[len(self._host_cache) :]:
                storage = torch.empty(block["bytes"] // 2, dtype=torch.bfloat16, device="cpu", pin_memory=True)
                self._stage_host_cache_block(block, storage)
                self._host_cache.append(storage)
        finally:
            if original_affinity is not None:
                os.sched_setaffinity(0, original_affinity)
        logger.info(
            "VDN_HOST_CACHE device=%s blocks=%d bytes=%d seconds=%.3f",
            self.device,
            len(self._host_cache),
            sum(block["bytes"] for block in self.blocks),
            time.perf_counter() - started,
        )

    def _host_cache_peak_bytes(self) -> int:
        active = sum(data.numel() * data.element_size() for data in self._generated_tensors.values())

        def generated_bytes(block: dict) -> int:
            return sum(entry["bytes"] for entry in block["parameters"] if "generated_key" in entry["sources"][0])

        cached_count = len(self._host_cache)
        active += sum(block["bytes"] - generated_bytes(block) for block in self.blocks[:cached_count])
        peak = active
        for block in self.blocks[cached_count:]:
            active += block["bytes"]
            peak = max(peak, active)
            active -= generated_bytes(block)
        return peak

    def _host_cache_fc1(self, block: dict) -> dict | None:
        if not self._pretranspose_host_fc1 or not self._eagle_swiglu_nz or not self._nz_slots:
            return None
        storage = self._nz_slots[0].get("mlp.fc1")
        if storage is None:
            return None
        for entry in block["parameters"]:
            if entry["runtime_name"].endswith(".mlp.fc1.weight") and "generated_key" in entry["sources"][0]:
                if self._nz_projection(entry) == ("mlp.fc1", storage.shape):
                    return entry
        return None

    def _stage_host_cache_block(self, block: dict, storage: torch.Tensor) -> None:
        fc1 = self._host_cache_fc1(block)
        staged = block
        if fc1 is not None:
            key = fc1["sources"][0]["generated_key"]
            self._transposed_fc1_view(storage, fc1).copy_(self._generated_tensors[key].t())
            staged = {**block, "parameters": [entry for entry in block["parameters"] if entry is not fc1]}
        with memoryview(storage.view(torch.uint8).numpy()) as target:
            super()._stage_block(staged, target)
        self._replace_generated_block_storage(block, storage, fc1)
        if fc1 is not None:
            self._pretransposed_fc1.add(fc1["runtime_name"])

    def _replace_generated_block_storage(
        self, block: dict, storage: torch.Tensor, transposed_fc1: dict | None = None
    ) -> None:
        raw = storage.view(torch.uint8)
        for entry in block["parameters"]:
            if (key := entry["sources"][0].get("generated_key")) is not None:
                if entry is transposed_fc1:
                    self._generated_tensors[key] = self._transposed_fc1_view(storage, entry).t()
                    continue
                start = entry["buffer_offset"]
                self._generated_tensors[key] = (
                    raw[start : start + entry["bytes"]].view(CHECKPOINT_DTYPES[entry["dtype"]]).view(entry["shape"])
                )

    def _host_block(self, index: int, slot: int) -> torch.Tensor:
        if index < len(self._host_cache):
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

    def _read_into(self, source: dict, target: memoryview, offset: int = 0) -> None:
        key = source.get("generated_key")
        if key is None:
            super()._read_into(source, target, offset)
            return
        data = self._generated_tensors[key]
        with target, memoryview(data.contiguous().view(torch.uint8).reshape(-1).numpy()) as raw:
            target[:] = raw[offset : offset + len(target)]

    def begin_step(self, step: int, remaining: int, *, workspace: int | None = None) -> None:
        """VDN owns its host cache and binds NZ weights to rotating slots."""
        return None

    def _stage_block(self, block: dict, staging: memoryview) -> None:
        if self._generated_tensors or not hasattr(os, "preadv"):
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
        """Release request-scoped slots while retaining the immutable model caches."""
        try:
            super().deactivate()
        except BaseException:
            self._clear_frozen_frontends()
            raise
        finally:
            self._nz_slots.clear()
            self._eagle_swiglu_nz_blocks.clear()
            if self._read_executor is not None:
                self._read_executor.shutdown(wait=True, cancel_futures=True)
                self._read_executor = None

    def deactivate(self) -> None:
        try:
            self.park_device()
        finally:
            self._clear_frozen_frontends()
            if self._host_cache and not self._generated_tensors:
                self._host_cache.clear()
                self._pretransposed_fc1.clear()
                empty_host_cache = getattr(torch._C, "_host_emptyCache", None)
                if callable(empty_host_cache):
                    empty_host_cache()

    def _clear_frozen_frontends(self) -> None:
        for short_conv in self._frozen_shortconvs.values():
            short_conv.clear_frontend_cache()
        self._frozen_shortconvs.clear()
        self._shortconv_source = object()

    def _convert_weight_layout(self, entry: dict, storage: torch.Tensor) -> None:
        if storage.dtype != torch.int8 and entry["runtime_name"].endswith(".attn.qkv_proj.weight"):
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
            if self._weight_nz:
                self._allocate_nz_slots()
            assert self.executor is not None
            self.executor.submit(torch.accelerator.set_device_index, self.device).result()
            budget = int(os.getenv("VDN_PREFETCH_HOST_BUDGET", "0"))
            if budget and len(self._host_cache) < len(self.blocks):
                self._clear_frozen_frontends()
                self._prepare_host_cache(budget)
            self._frozen_shortconvs = self._find_frozen_shortconvs()
        except BaseException:
            self.deactivate()
            raise


def _mark_loaded_linear_methods(model: nn.Module, offload: FileBackedBlockOffloader) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    for module_name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(method, QuantizeMethodBase) or getattr(
            module, "_already_called_process_weights_after_loading", False
        ):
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


def _bind_host_adaln(model: MiniMaxH3DiTModel, host_parameters: dict[str, torch.Tensor]) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from ..file_backed_offload import bind_parameter

    for name, value in host_parameters.items():
        parent, _, local_name = name.rpartition(".")
        linear = model.get_submodule(parent)
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            raise ValueError(f"Host AdaLN requires an unquantized linear: {parent}")
        bind_parameter(linear, local_name, value)
        linear._already_called_process_weights_after_loading = True
    if model.adaln_cache.max_bytes and not model.adaln_cache.offload_weights:
        # Slot contents are immutable checkpoint inputs, even as the slots rotate.
        # A new installation gets a new identity and drops every previous projection.
        model.adaln_cache.clear()
        identity = object()
        for block in model.blocks:
            block.adaln_proj.streamed_weight_identity = identity
        model.final_layer.adaln_proj.streamed_weight_identity = identity


def _streamed_projection_overlays(
    model: MiniMaxH3DiTModel, *, offline: bool, weight_nz: bool, qbmm_swiglu: bool = False
) -> dict[str, AscendW8A8Projection]:
    if not offline:
        return {}
    return {
        f"blocks.{index}.{path}": AscendW8A8Projection(
            block.get_submodule(path), preconverted_nz=weight_nz and not (qbmm_swiglu and path == "mlp.fc1")
        )
        for index, block in enumerate(model.blocks)
        for path in W8A8_PROJECTIONS
    }


def _bind_checkpoint_overlays(
    model: MiniMaxH3DiTModel,
    projections: dict[str, AscendW8A8Projection],
    host_buffers: dict[str, torch.Tensor],
    host_parameters: dict[str, torch.Tensor],
) -> None:
    for name, projection in projections.items():
        model.set_submodule(name, projection)
    for name, value in host_buffers.items():
        parent, _, local_name = name.rpartition(".")
        setattr(model.get_submodule(parent), local_name, value)
    _bind_host_adaln(model, host_parameters)


def install_ascend_vdn_offload(
    model: MiniMaxH3DiTModel,
    checkpoint: VDNCheckpoint,
    device: torch.device,
    base_transformer: Path,
    *,
    fused_weights_dir: Path,
    w8a8_weights_dir: Path | None,
    num_slots: int,
    weight_nz: bool = False,
    qbmm_swiglu: bool = False,
) -> tuple[set[str], FileBackedBlockOffloader]:
    """Validate the three checkpoints before making the DiT responsible for streaming."""
    if type(num_slots) is not int or num_slots not in (2, 3):
        raise ValueError("MiniMax-H3 VDN weight streaming requires two or three staging slots")
    if device.type != "npu":
        raise ValueError("MiniMax-H3 VDN W8A8 streaming requires an Ascend device")

    projections = _streamed_projection_overlays(
        model, offline=w8a8_weights_dir is not None, weight_nz=weight_nz, qbmm_swiglu=qbmm_swiglu
    )
    manifest, host_buffers = build_weight_manifest(
        model,
        checkpoint,
        base_transformer,
        fused_weights_dir,
        w8a8_weights_dir,
        projections,
        online_device=device if w8a8_weights_dir is None else None,
    )
    _bind_checkpoint_overlays(model, projections, host_buffers, manifest.pop("host_parameters", {}))
    offload = _AscendVDNWeightOffloader(
        model, manifest, device, num_slots=num_slots, weight_nz=weight_nz, qbmm_swiglu=qbmm_swiglu
    )
    _mark_loaded_linear_methods(model, offload)
    if w8a8_weights_dir is None:
        logger.info("VDN online INT8 loaded %d unique projections", len(manifest["generated_tensors"]) // 2)
    for block in model.blocks:
        block.mlp.qbmm_swiglu_enabled = qbmm_swiglu
    model.post_load_weights()
    attach_offload(model, offload)
    checkpoint._loras.clear()
    return {name for name, _ in (*model.named_parameters(), *model.named_buffers())}, offload
