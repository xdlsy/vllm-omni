# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dedicated foreground NPU weight owner for sequential, trusted candidates."""

from __future__ import annotations

import argparse
import inspect
import os
from multiprocessing.connection import Connection, Listener
from pathlib import Path
from uuid import uuid4

import msgspec
import torch

from vllm.logger import init_logger

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.distributed.weight_sharing import TorchIpcBackend, TorchNpuIpcCodec
from vllm_omni.distributed.weight_sharing.contracts import SessionContext, WeightSpec, validate_spec

from .ipc_cache import MAX_MESSAGE, checkpoint_id, context, describe, private_socket, require_supported

logger = init_logger(__name__)


def _receive(conn: Connection, limit: int) -> bytes:
    if not conn.poll(120):
        raise TimeoutError("Candidate handshake timed out")
    return conn.recv_bytes(limit)


@torch.no_grad()
def _export_bindings(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack dense 3D convolution weights into codec-compatible ND storage once per owner."""
    import torch_npu

    bindings: dict[str, torch.Tensor] = {}
    packed: dict[int, torch.Tensor] = {}
    storage_uses: dict[int, set[int]] = {}
    for tensor in tensors.values():
        storage_uses.setdefault(tensor.untyped_storage()._cdata, set()).add(id(tensor))
    for key, tensor in tensors.items():
        if tensor.device.type != "npu":
            raise ValueError(f"Expected device-resident weights and buffers, got {tensor.device} for {key}")
        value = tensor.detach()
        if str(torch_npu.get_npu_format(value)) == "NCDHW":
            # Repacking distinct views independently would break their storage alias.
            if not value.is_contiguous() or value.storage_offset() or len(storage_uses[value.untyped_storage()._cdata]) > 1:
                raise ValueError(f"Cannot repack a strided or shared NCDHW view: {key}")
            if id(tensor) not in packed:
                base = torch.empty(value.numel(), dtype=value.dtype, device=value.device)
                view = base.as_strided(value.shape, value.stride())
                view.copy_(value)
                packed[id(tensor)] = view
            value = packed[id(tensor)]
        bindings[key] = value
    if packed:
        logger.info("Repacked %d NCDHW tensors (%d bytes)", len(packed), sum(t.nbytes for t in packed.values()))
    return bindings


def serve(model: torch.nn.Module, config: OmniDiffusionConfig, revision: str, address: str) -> None:
    if "ipc_structure_only" not in inspect.signature(type(model).__init__).parameters:
        Path(address).with_suffix(".unsupported").touch()
        raise ValueError("Pipeline has no IPC structure constructor")
    spec, tensors = describe(model, config, revision)
    bindings = _export_bindings(tensors)
    codec = TorchNpuIpcCodec()
    validate_spec(spec)
    codec.inspect(bindings, spec, context(uuid4().hex))
    expected = msgspec.msgpack.encode(spec)
    if len(expected) > MAX_MESSAGE:
        raise ValueError("Weight metadata exceeds protocol limit")
    with Listener(address, family="AF_UNIX") as listener:
        logger.info("Weight owner ready at %s with %d tensor names", address, len(bindings))
        while True:
            with listener.accept() as conn:
                try:
                    if _receive(conn, MAX_MESSAGE) != expected:
                        conn.send_bytes(b"incompatible")
                        continue
                    ctx = context(uuid4().hex)
                    conn.send_bytes(ctx.identity.session_id.encode("ascii"))
                    if _receive(conn, 128) != ctx.identity.device_uuid.encode("ascii"):
                        conn.send_bytes(b"incompatible")
                        continue
                except (EOFError, OSError):
                    logger.warning("Candidate disconnected before export", exc_info=True)
                    continue
                if checkpoint_id(config) != revision:
                    raise RuntimeError("Checkpoint changed while owner was running")
                _share_once(conn, bindings, spec, ctx)
                # Publish only after the backend has verified the release receipt.
                released = Path(address).with_suffix(".released")
                tmp = released.with_suffix(".tmp")
                tmp.write_text(ctx.identity.session_id, encoding="ascii")
                tmp.replace(released)


def _share_once(
    conn: Connection, bindings: dict[str, torch.Tensor], spec: WeightSpec, ctx: SessionContext
) -> None:
    # A fresh bundle and backend per candidate. Never replay a claimed bundle.
    backend = TorchIpcBackend(codec=TorchNpuIpcCodec())
    exported = backend.prepare_export(bindings, spec, ctx)
    try:
        conn.send_bytes(backend.claim_export(exported))
        backend.confirm_import(_receive(conn, 65536))
        conn.send_bytes(b"attached")
        logger.info("IPC candidate attached: %s", ctx.identity.session_id)
        # Inference duration is unbounded. Only an explicit receipt proves release.
        backend.confirm_release(conn.recv_bytes(65536))
        if backend.release_export(exported).status != "CLOSED":
            raise RuntimeError("Owner still holds an active export")
    except Exception:
        # Keep the producer and allocations alive until the operator has stopped
        # the candidate. Do not issue more handles after ambiguous ownership.
        import signal

        logger.exception("Uncertain IPC ownership. Stop the candidate, then terminate this owner.")
        while True:
            signal.pause()
    try:
        conn.send_bytes(b"released")
    except (BrokenPipeError, ConnectionResetError):
        logger.warning("Candidate exited after confirmed release")
    logger.info("IPC candidate released: %s", ctx.identity.session_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    args = parser.parse_args()
    if os.getenv("VLLM_OMNI_EXPERIMENTAL_WEIGHT_SOCKET"):
        parser.error("Do not set the candidate socket variable on the owner")
    address = private_socket(args.socket)
    config = OmniDiffusionConfig.from_kwargs(
        model=str(args.model.resolve(strict=True)),
        dtype=getattr(torch, args.dtype),
        num_gpus=1,
        enforce_eager=True,
        weight_backend="legacy",
    )
    config.enrich_config()
    revision = checkpoint_id(config)
    worker = DiffusionWorker(local_rank=0, rank=0, od_config=config, skip_load_model=True)
    try:
        require_supported(config, config.diffusion_load_format, worker.device)
        worker.load_model(load_format=config.diffusion_load_format)
        if checkpoint_id(config) != revision:
            raise RuntimeError("Checkpoint changed during model load")
        serve(worker.model_runner.pipeline, config, revision, address)
    finally:
        worker.shutdown()


if __name__ == "__main__":
    main()
