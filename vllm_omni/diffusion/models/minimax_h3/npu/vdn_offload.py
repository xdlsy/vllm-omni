# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN checkpoint overlays and layerwise DiT weight streaming."""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from traceback import clear_frames
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from ..file_backed_offload import FileBackedBlockOffloader
from ..offload_manifest import make_tensor_entry, read_weight_shard, read_weight_sources

if TYPE_CHECKING:
    from ..minimax_h3_transformer import MiniMaxH3DiTModel
    from ..vdnh3 import AscendVDNOffloadConfig, VDNCheckpoint
    from .vdn_quantization import AscendW8A8Projection

logger = init_logger(__name__)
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
        elif entry["buffer"] and name not in quantized_buffers:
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
        self._runtime = getattr(getattr(model.blocks[0], "attn", None), "vdn_runtime", None)
        self._nz_slots: list[dict[str, torch.Tensor]] = []
        self._nz_keys: dict[str, str] = {}
        self._qkv_nz: dict[str, torch.Tensor] = {}
        self._qkv_spans: dict[int, tuple[int, int]] = {}
        self._extra_nz: dict[str, torch.Tensor] = {}
        self._resident_adaln: dict[str, torch.Tensor] = {}
        self._skip_spans: dict[int, list[tuple[int, int]]] = {}
        self._transposed: set[str] = set()
        self._source = object()
        self._short_convs: dict[int, nn.Module] = {}
        self._adaln_cache = getattr(model, "adaln_cache", None)

    def _allocate_nz_slots(self) -> None:
        """Allocate one reusable NZ matrix per projection and rotating device slot."""
        if self._runtime is None or not self._runtime.weight_nz:
            return
        from mindiesd.layers.eagle_ffn_linear import eagle_swiglu_available, eagle_swiglu_nz_shape
        from mindiesd.layers.weight_layout import allocate_nz_weight, probe_nz_weights

        try:
            probe_nz_weights(self.device, torch.int8)
        except (RuntimeError, TypeError) as error:
            logger.warning("VDN NZ probe failed on %s, keeping ND weights: %s", self.device, error)
            return

        eagle = self._runtime.qbmm_swiglu and eagle_swiglu_available(self.device)
        shapes = {}
        keys = {}
        for block in self.blocks:
            for entry in block["parameters"]:
                name = entry["runtime_name"]
                if not name.endswith(".w8_weight"):
                    continue
                key = name.split(".", 2)[2].removesuffix(".w8_weight")
                shape = tuple(entry["shape"])
                if key == "mlp.fc1" and self._runtime.qbmm_swiglu:
                    shape = eagle_swiglu_nz_shape(shape) if eagle else None
                if shapes.setdefault(key, shape) != shape:
                    shapes[key] = None
                keys[name] = key
        eligible = {key: shape for key, shape in shapes.items() if shape is not None}
        self._nz_keys = {name: key for name, key in keys.items() if key in eligible}
        with self.copy_stream:
            self._nz_slots = [
                {key: allocate_nz_weight(shape, torch.int8, self.device) for key, shape in eligible.items()}
                for _ in range(self.num_slots)
            ]

    def _check_qkv_pipeline(self, outputs: int) -> None:
        from .vdn_quantization import AscendW8A8Projection

        for layer in self.layers:
            attn = layer.attn
            if (
                not callable(getattr(attn, "forward_qkv_pipeline", None))
                or attn.sp_size != 8
                or not attn.split_qkv_aux
                or not isinstance(attn.qkv_proj, AscendW8A8Projection)
                or attn.qkv_proj.bias is not None
            ):
                raise ValueError("VDN QKV pipeline needs MindIE-SD support, SP8, split_qkv_aux and bias-free W8A8")
            if outputs != 3 * attn.local_heads * attn.head_dim or attn.qkv_proj.w8_scale.shape != (outputs,):
                raise ValueError("VDN QKV pipeline requires three equal head projections with per-channel scales")

    def _prepare_qkv_nz(self, budget: int, *, pipeline: bool) -> None:
        """Keep one immutable INT8 NZ projection per block until park_device()."""
        key = "attn.qkv_proj"
        if budget <= 0 or len(self._host_cache) != len(self.blocks) or not self._nz_slots:
            return
        if key not in self._nz_slots[0]:
            return
        entries = {
            i: entry
            for i, block in enumerate(self.blocks)
            for entry in block["parameters"]
            if self._nz_keys.get(entry["runtime_name"]) == key and entry["dtype"] == "I8"
        }
        if len(entries) != len(self.blocks):
            return
        from mindiesd.layers.weight_layout import allocate_nz_weight

        full = self._nz_slots[0][key]
        required = len(entries) * full.untyped_storage().nbytes()
        if pipeline:
            width, outputs = full.shape
            self._check_qkv_pipeline(outputs)
            shape = (width, outputs // 3)
            with self.copy_stream:
                probe = allocate_nz_weight(shape, torch.int8, self.device)
            required += 3 * len(entries) * probe.untyped_storage().nbytes()
        if required > budget:
            raise ValueError(f"VDN QKV NZ cache needs {required} bytes per worker, budget is {budget}")

        assert self.copy_stream is not None
        with self.copy_stream:
            for i, entry in entries.items():
                start = entry["buffer_offset"]
                end = start + entry["bytes"]
                if start < 0 or end > self.blocks[i]["bytes"]:
                    raise ValueError(f"Invalid QKV byte range for VDN block {i}")
                if i < self.num_slots:
                    nz = self._nz_slots[i].pop(key)
                else:
                    nz = allocate_nz_weight(tuple(entry["shape"]), torch.int8, self.device)
                scratch = self._block_tensor(entry, self.gpu_slots[0])
                scratch.copy_(self._block_tensor(entry, self._host_cache[i]), non_blocking=True)
                self.stats["h2d_bytes"] += entry["bytes"]
                nz.copy_(scratch)
                nz._vdn_prepared_nz = True
                if pipeline:
                    pieces = []
                    for source in scratch.chunk(3, dim=1):
                        piece = probe if probe is not None else allocate_nz_weight(shape, torch.int8, self.device)
                        probe = None
                        piece.copy_(source.contiguous())
                        pieces.append(piece)
                    nz._vdn_qkv_parts = tuple(pieces)
                self._qkv_nz[entry["runtime_name"]] = nz
                self._qkv_spans[i] = (start, end)
        self.copy_stream.synchronize()

    def _skip_weight(self, index: int, entry: dict) -> None:
        start = entry["buffer_offset"]
        end = start + entry["bytes"]
        if start < 0 or end <= start or end > self.blocks[index]["bytes"]:
            raise ValueError(f"Invalid weight range for VDN block {index}")
        for other in self.blocks[index]["parameters"]:
            pos = other["buffer_offset"]
            if other is not entry and pos < end and pos + other["bytes"] > start:
                raise ValueError(f"Overlapping weight range for VDN block {index}")
        self._skip_spans.setdefault(index, []).append((start, end))

    def _prepare_extra_nz(self, budget: int) -> None:
        """Keep output and MLP projections in NZ. Fused FC1 also needs its ND fallback."""
        if budget <= 0 or len(self._host_cache) != len(self.blocks) or not self._nz_slots:
            return
        entries = []
        required = 0
        for i, block in enumerate(self.blocks):
            for entry in block["parameters"]:
                key = self._nz_keys.get(entry["runtime_name"])
                if key not in ("attn.out_proj", "mlp.fc1", "mlp.fc2") or entry["dtype"] != "I8":
                    continue
                template = self._nz_slots[0][key]
                required += template.untyped_storage().nbytes()
                entries.append((i, entry, key, tuple(template.shape)))
                if key != "mlp.fc1" or not self._runtime.qbmm_swiglu:
                    self._skip_weight(i, entry)
        if required > budget:
            raise ValueError(f"VDN extra NZ cache needs {required} bytes per worker, budget is {budget}")
        if not entries:
            return
        from mindiesd.layers.weight_layout import allocate_nz_weight

        assert self.copy_stream is not None
        with self.copy_stream:
            for i, entry, key, shape in entries:
                source = self._block_tensor(entry, self.gpu_slots[0])
                source.copy_(self._block_tensor(entry, self._host_cache[i]), non_blocking=True)
                self.stats["h2d_bytes"] += entry["bytes"]
                if i < self.num_slots:
                    nz = self._nz_slots[i].pop(key)
                else:
                    nz = allocate_nz_weight(shape, torch.int8, self.device)
                self._copy_nz(entry["runtime_name"], key, source, nz)
                self._extra_nz[entry["runtime_name"]] = nz
        self.copy_stream.synchronize()

    def _prepare_adaln(self, budget: int) -> None:
        """Cache the original projection tensors, independent of the timestep cache."""
        if budget <= 0 or len(self._host_cache) != len(self.blocks):
            return
        entries = [
            (i, entry)
            for i, block in enumerate(self.blocks)
            for entry in block["parameters"]
            if entry["runtime_name"].endswith((".adaln_proj.linear.weight", ".adaln_proj.linear.bias"))
        ]
        if not entries:
            return
        required = sum(entry["bytes"] for _, entry in entries)
        if required > budget:
            raise ValueError(f"VDN AdaLN cache needs {required} bytes per worker, budget is {budget}")
        for i, entry in entries:
            self._skip_weight(i, entry)
        assert self.copy_stream is not None
        with self.copy_stream:
            for i, entry in entries:
                source = self._block_tensor(entry, self._host_cache[i])
                self._resident_adaln[entry["runtime_name"]] = source.to(self.device, non_blocking=True, copy=True)
                self.stats["h2d_bytes"] += entry["bytes"]
        self.copy_stream.synchronize()

    def _copy_block(self, index: int, staging: torch.Tensor, weights: torch.Tensor) -> int:
        spans = self._skip_spans.get(index)
        if not spans or self.cache is not None:
            return super()._copy_block(index, staging, weights)
        src, dst = staging.view(torch.uint8), weights.view(torch.uint8)
        pos = skipped = 0
        for start, end in spans:
            if pos < start:
                dst[pos:start].copy_(src[pos:start], non_blocking=True)
            skipped += end - start
            pos = end
        if pos < src.numel():
            dst[pos : src.numel()].copy_(src[pos:], non_blocking=True)
        return src.numel() - skipped

    def _transpose_host_fc1(self, block: dict, storage: torch.Tensor) -> None:
        for entry in block["parameters"]:
            name = entry["runtime_name"]
            if self._nz_keys.get(name) == "mlp.fc1" and self._runtime.qbmm_swiglu:
                source = self._block_tensor(entry, storage)
                # Source and destination share the pinned block. Snapshot the transpose once.
                source.view(*source.shape[::-1]).copy_(source.t().clone(memory_format=torch.contiguous_format))
                self._transposed.add(name)

    def _prepare_block(self, block: dict, weights: torch.Tensor, slot: int) -> None:
        super()._prepare_block(block, weights, slot)
        for entry in block["parameters"]:
            name = entry["runtime_name"]
            key = self._nz_keys.get(name)
            if key is None or name in self._qkv_nz or name in self._extra_nz:
                continue
            target = self._nz_slots[slot][key]
            source = self._block_tensor(entry, weights)
            self._copy_nz(name, key, source, target)

    def _copy_nz(self, name: str, key: str, source: torch.Tensor, target: torch.Tensor) -> None:
        if name in self._transposed:
            target.copy_(source.view_as(target))
        elif key == "mlp.fc1" and self._runtime.qbmm_swiglu:
            from mindiesd.layers.eagle_ffn_linear import copy_eagle_swiglu_nz

            copy_eagle_swiglu_nz(target, source)
        else:
            target.copy_(source)

    def _prepared_tensor(self, entry: dict, weights: torch.Tensor, slot: int | None) -> torch.Tensor:
        name = entry["runtime_name"]
        if name in self._resident_adaln:
            return self._resident_adaln[name]
        if name in self._qkv_nz:
            return self._qkv_nz[name]
        key = self._nz_keys.get(name)
        if key is not None and slot is not None:
            nz = self._extra_nz.get(name)
            if nz is None:
                nz = self._nz_slots[slot][key]
            if key != "mlp.fc1" or not self._runtime.qbmm_swiglu:
                nz._vdn_prepared_nz = True
                return nz
        value = self._block_tensor(entry, weights)
        if name in self._transposed:
            value = value.view(*value.shape[::-1]).t()
            value._vdn_pretransposed_fc1 = True
        if name.endswith(".w8_weight") and self._runtime is not None and self._runtime.weight_nz:
            value._vdn_keep_nd = True
        if key == "mlp.fc1" and slot is not None:
            # Keep a logical [K,N] fallback for a rejected fused launch.
            value._eagle_swiglu_weight_nz = nz
        return value

    @contextmanager
    def layer(self, index: int) -> Generator[nn.Module, None, None]:
        with super().layer(index) as block, ExitStack() as scope:
            if self._host_cache:
                conv = self._short_convs.get(index)
                if conv is not None:
                    scope.enter_context(conv.frozen_frontend_scope(self._source))
                if self._adaln_cache is not None:
                    block.adaln_proj.streamed_weight_identity = self._source
                    scope.callback(setattr, block.adaln_proj, "streamed_weight_identity", None)
            yield block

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
                if os.getenv("VDN_PREFETCH_PRETRANSPOSE_FC1") == "1":
                    self._transpose_host_fc1(block, storage)
                pinned.append(storage)
        finally:
            if original_affinity is not None:
                os.sched_setaffinity(0, original_affinity)
        self._host_cache = pinned
        for index, block in enumerate(self.layers):
            lookup = getattr(getattr(block, "attn", None), "short_conv_cache", None)
            if lookup is not None and (conv := lookup(frozen=True)) is not None:
                self._short_convs[index] = conv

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
            self._transposed.clear()
            self._source = object()
            for conv in self._short_convs.values():
                conv.clear_frontend_cache()
            self._short_convs.clear()
            if self._adaln_cache is not None:
                self._adaln_cache.clear()

    def park_device(self) -> None:
        try:
            super().deactivate()
        finally:
            self._qkv_nz.clear()
            self._qkv_spans.clear()
            self._extra_nz.clear()
            self._resident_adaln.clear()
            self._skip_spans.clear()
            self._nz_slots.clear()
            self._nz_keys.clear()
            if self._read_executor is not None:
                self._read_executor.shutdown(wait=True, cancel_futures=True)
                self._read_executor = None

    def _activate_local(self, pipeline: bool) -> None:
        super().activate()
        self._allocate_nz_slots()
        budget = int(os.getenv("VDN_PREFETCH_HOST_BUDGET", "0"))
        if budget and not self._host_cache:
            self._prepare_host_cache(budget)
        self._prepare_qkv_nz(int(os.getenv("VDN_PREFETCH_QKV_NZ_BUDGET", "0")), pipeline=pipeline)
        if pipeline and (
            len(self._qkv_nz) != len(self.blocks)
            or any(len(getattr(weight, "_vdn_qkv_parts", ())) != 3 for weight in self._qkv_nz.values())
        ):
            raise ValueError("VDN QKV pipeline requires full host and resident QKV NZ caches on every rank")
        self._skip_spans.update({i: [span] for i, span in self._qkv_spans.items()})
        self._prepare_extra_nz(int(os.getenv("VDN_PREFETCH_EXTRA_NZ_BUDGET", "0")))
        self._prepare_adaln(int(os.getenv("VDN_PREFETCH_ADALN_BUDGET", "0")))
        for spans in self._skip_spans.values():
            spans.sort()
        assert self.executor is not None
        self.executor.submit(torch.accelerator.set_device_index, self.device).result()

    def activate(self) -> None:
        if self.executor is not None:
            return
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, model_parallel_is_initialized

        pipeline = os.getenv("VDN_PREFETCH_QKV_PIPELINE") == "1"
        try:
            if not model_parallel_is_initialized() or (sp := get_sp_group()).world_size == 1:
                self._activate_local(pipeline)
                return

            # Pure Ulysses shares the SP CPU group. Vote even on failure or a mismatched flag,
            # without allocating on a device that may have just run out of memory.
            ready = torch.zeros(2, dtype=torch.int32, device="cpu")  # packed, pipelined
            try:
                self._activate_local(pipeline)
                ready[int(pipeline)] = 1
            finally:
                torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=sp.cpu_group)
            if not ready[int(pipeline)].item():
                raise RuntimeError("VDN QKV activation failed on a peer or ranks disagree on VDN_PREFETCH_QKV_PIPELINE")
        except BaseException as error:
            clear_frames(error.__traceback__)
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

    if config.resident_int8:
        paths = ["condition_proj"]
        for index, block in enumerate(model.token_refiner.blocks):
            paths.extend(f"token_refiner.blocks.{index}.{path}" for path in projection_names(block, False))
        for path in paths:
            projections[path] = AscendW8A8Projection(model.get_submodule(path))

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
