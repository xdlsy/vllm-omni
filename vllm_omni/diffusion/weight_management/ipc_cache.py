# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental, trusted, single-device diffusion weight import."""

from __future__ import annotations

import gc
import hashlib
import os
import weakref
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection
from pathlib import Path

import msgspec
import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import offload_enabled
from vllm_omni.distributed.weight_sharing import ImportedWeights, TorchIpcBackend, TorchNpuIpcCodec
from vllm_omni.distributed.weight_sharing.contracts import Identity, SessionContext, TensorSpec, WeightSpec
from vllm_omni.distributed.weight_sharing.torch_npu_ipc_codec import _device_uuid

from .errors import ConstructionError
from .loader.context import StructureContext, swap_meta_parameter, swap_parameter_storage
from .startup import is_unified

MAX_MESSAGE = 64 * 1024 * 1024


def require_supported(config: OmniDiffusionConfig, load_format: str, device: torch.device) -> None:
    if (
        device.type != "npu"
        or config.num_gpus != 1
        or config.parallel_config.use_hsdp
        or not config.enforce_eager
        or config.enable_sleep_mode
        or config.lora_path
        or config.quantization_config is not None
        or getattr(config, "weight_sharing", None) is not None
        or load_format != "default"
        or is_unified(config)
        or offload_enabled(config)
        or not Path(config.model).is_dir()
    ):
        raise ValueError(
            "Weight IPC requires a local default pipeline, one eager NPU, legacy startup, "
            "no offload, HSDP, sleep, LoRA, quantization or other sharing group"
        )


def private_socket(path: str) -> str:
    parent = Path(path).parent.resolve(strict=True)
    info = parent.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Use a private socket directory owned by this user (mode 0700)")
    return str(parent / Path(path).name)


def checkpoint_id(config: OmniDiffusionConfig) -> str:
    """Fingerprint immutable local checkpoint metadata, without reading payloads."""
    root = Path(config.model).resolve()
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".json", ".safetensors", ".bin", ".pt", ".pth"}:
            continue
        st = path.stat()
        record = (str(path.relative_to(root)), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        digest.update(msgspec.json.encode(record))
    return digest.hexdigest()


def describe(
    model: nn.Module, config: OmniDiffusionConfig, revision: str
) -> tuple[WeightSpec, dict[str, torch.Tensor]]:
    # Include duplicate paths to check tied parameters. Mutable buffers get
    # process-local copies on import. The kind prefix prevents role changes.
    tensors = {"p:" + k: v for k, v in model.named_parameters(remove_duplicate=False)}
    tensors.update({"b:" + k: v for k, v in model.named_buffers(remove_duplicate=False)})
    aliases: dict[int, str] = {}
    entries = []
    for key, tensor in sorted(tensors.items()):
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError(f"Unsupported IPC tensor layout: {key}")
        alias = aliases.get(id(tensor))
        aliases.setdefault(id(tensor), key)
        entries.append(
            TensorSpec(key, str(tensor.dtype).removeprefix("torch."), tuple(tensor.shape), tuple(tensor.stride()), alias)
        )
    layout = f"ipc-v1/{config.model_class_name}/{config.dtype}/single"
    return WeightSpec(str(Path(config.model).resolve()), revision, layout, tuple(entries)), tensors


def context(session_id: str) -> SessionContext:
    import torch_npu

    index = torch_npu.npu.current_device()
    identity = Identity("diffusion", 1, session_id, "owner", "candidate", 0, 1, _device_uuid(index))
    return SessionContext(identity, index)


def expect(conn: Connection, expected: bytes) -> None:
    if not conn.poll(120) or conn.recv_bytes(256) != expected:
        raise RuntimeError(f"Weight owner did not acknowledge {expected!r}")


@dataclass
class ImportSession:
    connection: Connection
    backend: TorchIpcBackend
    imported: ImportedWeights
    modules: tuple[weakref.ReferenceType[nn.Module], ...]

    def close(self) -> None:
        gc.collect()
        result = self.backend.close_import(self.imported)
        if result.status == "HELD":
            # Inline serving can retain the pipeline beyond worker shutdown.
            # close_import already synchronized the device. Detach registered
            # parameters, then let the backend check for any external views.
            for ref in self.modules:
                if (module := ref()) is not None:
                    for parameter in module.parameters(recurse=False):
                        swap_meta_parameter(parameter)
            gc.collect()
            result = self.backend.close_import(self.imported)
        if result.status != "CLOSED" or result.receipt is None:
            raise RuntimeError(f"Cannot release imported weights: {result.status}")
        with self.connection:
            self.connection.send_bytes(result.receipt)
            expect(self.connection, b"released")


def _bind(model: nn.Module, tensors: dict[str, torch.Tensor], spec: WeightSpec, imported: ImportedWeights) -> None:
    local_buffers: dict[str, torch.Tensor] = {}
    for entry in spec.tensors:
        name = entry.name
        source = imported[name]
        if not isinstance(source, torch.Tensor):
            raise TypeError(name)
        if name.startswith("p:"):
            if entry.alias_of is None:
                target = tensors[name]
                if not isinstance(target, nn.Parameter) or not target.is_meta:
                    raise ValueError(f"Expected a meta parameter: {name}")
                swap_parameter_storage(target, source)
                target.requires_grad_(False)
            continue
        path, _, attr = name[2:].rpartition(".")
        module = model.get_submodule(path)
        value = source.clone() if entry.alias_of is None else local_buffers[entry.alias_of]
        local_buffers[name] = value
        setattr(module, attr, value)
    model.eval()


def attach_pipeline(config: OmniDiffusionConfig, path: str) -> tuple[nn.Module, ImportSession]:
    address = private_socket(path)
    revision = checkpoint_id(config)
    try:
        return _attach_pipeline(config, address, revision)
    except (ConstructionError, TypeError, ValueError, NotImplementedError) as exc:
        # The supervisor retries only after this process exits, in a new
        # interpreter without the IPC socket. Never retry an inference.
        refusal = os.getenv("VLLM_OMNI_IPC_REFUSAL_FILE")
        if refusal:
            Path(refusal).write_text(type(exc).__name__, encoding="ascii")
        raise


def _attach_pipeline(config: OmniDiffusionConfig, address: str, revision: str) -> tuple[nn.Module, ImportSession]:
    from vllm_omni.diffusion.registry import initialize_model

    with StructureContext() as structure, set_default_torch_dtype(config.dtype):
        model = initialize_model(config, model_init_kwargs={"ipc_structure_only": True})
        structure.check_violations()
    spec, tensors = describe(model, config, revision)
    if any(not p.is_meta for p in model.parameters()):
        raise ValueError("Pipeline allocated real parameters during IPC construction")
    backend = TorchIpcBackend(codec=TorchNpuIpcCodec())
    conn = Client(address, family="AF_UNIX")
    try:
        conn.send_bytes(msgspec.msgpack.encode(spec))
        if not conn.poll(120):
            raise TimeoutError("No response from weight owner")
        session_id = conn.recv_bytes(128)
        if session_id == b"incompatible":
            raise ValueError("Owner checkpoint, layout, aliases or tensor metadata differ")
        ctx = context(session_id.decode("ascii"))
        conn.send_bytes(ctx.identity.device_uuid.encode("ascii"))
        if not conn.poll(300):
            raise TimeoutError("IPC export timed out")
        payload = conn.recv_bytes(MAX_MESSAGE)
        if payload == b"incompatible":
            raise ValueError("Owner and candidate are on different physical NPUs")
        imported = backend.open_import(payload, spec, ctx)
        conn.send_bytes(imported.receipt)
        expect(conn, b"attached")
        _bind(model, tensors, spec, imported)
        modules = tuple(weakref.ref(m) for m in model.modules() if m._parameters)
        return model, ImportSession(conn, backend, imported, modules)
    except BaseException:
        conn.close()
        raise
