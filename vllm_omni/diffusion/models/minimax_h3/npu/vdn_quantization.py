# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""W8A8 projections backed by streamed checkpoint buffers."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from vllm.logger import init_logger

from ..offload_manifest import read_weight_sources

logger = init_logger(__name__)

W8A8_PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_FRACTAL_NZ = 29


def projection_names(block: nn.Module, extended: bool):
    yield from W8A8_PROJECTIONS
    if extended:
        for suffix in ("beta_proj", "output_gate.down", "output_gate.up"):
            yield f"attn.vdn.linear_attention.{suffix}"
        yield "attn.vdn.to_out_linear"
        if block.attn.vdn.softmax_gate is not None:
            yield "attn.vdn.softmax_gate.up"


def quantize_projection(name, weight, arch):
    """Keep native FC1 gate/up order and export QKV in projection order."""
    from vllm_omni.quantization.activation_cache import quantize_npu_int8_weight

    from ..minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    if name.endswith(".attn.qkv_proj"):
        weight = _reorder_grouped_qkv_to_qkv(
            weight, num_query_groups=arch.num_attention_heads, heads_per_group=1, head_dim=arch.attention_head_dim
        )
    values, scales = quantize_npu_int8_weight(weight)
    return values.cpu(), scales.cpu()


class AscendW8A8Projection(nn.Module):
    """Consume a prepared [input, output] int8 matrix and one scale per output.

    The exporter groups Q, K, V before quantization. FC1 uses native gate/up
    order. Reordering either tensor here would break its channel alignment.
    """

    def __init__(self, linear: nn.Module) -> None:
        super().__init__()
        if getattr(linear, "tp_size", 1) != 1 or not linear.weight.is_meta:
            raise ValueError("Streamed W8A8 requires a TP1 projection on meta")
        self.bias = linear.bias
        rows, columns = linear.weight.shape
        self.register_buffer("w8_weight", torch.empty(columns, rows, dtype=torch.int8, device="meta"))
        self.register_buffer("w8_scale", torch.empty(rows, dtype=torch.float32, device="meta"))

    def project_qkv_parts(self, x: torch.Tensor, heads: int, dim: int):
        """Quantize once. The returned callback owns only this forward's activation and weights."""
        import torch_npu

        from vllm_omni.quantization.activation_cache import dynamic_int8_activation

        parts = self.w8_weight._vdn_qkv_parts
        if self.bias is not None or len(parts) != 3 or self.w8_scale.shape != (3 * heads * dim,):
            raise ValueError("Expected bias-free QKV with one scale per output channel")
        scales = self.w8_scale.chunk(3)
        values, token_scale = dynamic_int8_activation(x, torch_npu.npu_dynamic_quant)

        def project_one(index: int) -> torch.Tensor:
            output = torch_npu.npu_quant_matmul(
                values, parts[index], scales[index], pertoken_scale=token_scale, output_dtype=x.dtype
            )
            return output.view(x.shape[0], heads, dim)

        return project_one

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        import torch_npu

        from vllm_omni.quantization.activation_cache import dynamic_int8_activation

        values, scales = dynamic_int8_activation(x, torch_npu.npu_dynamic_quant)
        weight = self.w8_weight
        if getattr(weight, "_vdn_keep_nd", False):
            weight = weight.contiguous()
        elif not getattr(weight, "_vdn_prepared_nz", False):
            weight = torch_npu.npu_format_cast(weight.contiguous(), _FRACTAL_NZ)
        result = torch_npu.npu_quant_matmul(
            values,
            weight,
            self.w8_scale,
            pertoken_scale=scales,
            output_dtype=x.dtype,
        )
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*x.shape[:-1], self.w8_weight.shape[-1]), None


def prepare_resident_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert only final INT8 matrices, once per checkpoint load."""
    from mindiesd.layers.weight_layout import ensure_nz_weight, nz_weights_available

    if not nz_weights_available(weight.device):
        return weight
    try:
        return ensure_nz_weight(weight)
    except (RuntimeError, TypeError) as error:
        logger.warning_once("Keeping resident INT8 weight in ND: %s", error)
        return weight


def try_qbmm_swiglu(linear: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Return the eligible TP1 fc1 + SwiGLU result, or request the normal MLP path."""
    if x.device.type != "npu" or x.dtype != torch.bfloat16:
        return None

    import torch_npu
    from mindiesd.layers.eagle_ffn_linear import try_int8_swiglu

    from vllm_omni.quantization.activation_cache import dynamic_int8_activation

    if isinstance(linear, AscendW8A8Projection):
        weight, scale = linear.w8_weight, linear.w8_scale
    else:
        from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

        if (
            getattr(linear, "tp_size", None) != 1
            or getattr(linear, "bias", None) is not None
            or not isinstance(getattr(linear, "quant_method", None), NPUInt8LinearMethod)
        ):
            return None
        weight, scale = linear.weight, linear.weight_scale
    nz_weight = getattr(weight, "_eagle_swiglu_weight_nz", None)
    return try_int8_swiglu(
        x, weight, scale, nz_weight=nz_weight,
        pretransposed=getattr(weight, "_vdn_pretransposed_fc1", False),
        quantize=lambda tensor: dynamic_int8_activation(tensor, torch_npu.npu_dynamic_quant),
    )


def _write_overlay(destination, base, checkpoint, arch, projections, device, names):
    from safetensors import safe_open
    from safetensors.torch import save_file

    groups = defaultdict(list)
    for name in names:
        block = int(name.split(".")[1]) if name.startswith("blocks.") else -1
        groups[block].append(name)

    index = {}
    for block, names in groups.items():
        tensors = {}
        for name in names:
            with safe_open(base[name]["shard"], framework="pt", device="cpu") as source:
                weight = checkpoint._fuse(name, source.get_tensor(base[name]["source_name"]).to(device))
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
