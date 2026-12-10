# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional W8A8 ablation for the four large Ref2VA DiT projections."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def project(module, x):
    values, scales = torch_npu.npu_dynamic_quant(x)
    weight = torch_npu.npu_format_cast(module.w8_weight, 29)
    result = torch_npu.npu_quant_matmul(
        values,
        weight,
        module.w8_scale,
        pertoken_scale=scales,
        output_dtype=x.dtype,
    )
    return result, None


def enable_w8a8(model):
    torch.npu.config.allow_internal_format = True
    for block in model.blocks:
        # The BF16 FC1+SwiGLU kernel loads FC1's BF16 weight directly.
        block.mlp._fuse_fc1_swiglu = lambda _: False
        for name in PROJECTIONS:
            module = block.get_submodule(name)
            rows, columns = module.weight.shape
            del module.weight
            module.register_buffer("w8_weight", torch.empty(columns, rows, dtype=torch.int8, device="meta"))
            module.register_buffer("w8_scale", torch.empty(rows, dtype=torch.float32, device="meta"))
            module.forward = project.__get__(module)


@torch.inference_mode()
def prepare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--device", required=True, type=int)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    args.destination.mkdir()
    source_index = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    index = {}
    for block in range(50):
        tensors = {}
        for projection in PROJECTIONS:
            name = f"blocks.{block}.{projection}"
            key = f"{name}.weight"
            with safe_open(args.source / source_index[key], framework="pt", device="cpu") as source:
                weight = source.get_tensor(key).to(f"npu:{args.device}")
            if projection == "attn.qkv_proj":
                weight = _reorder_grouped_qkv_to_qkv(weight, num_query_groups=56, heads_per_group=1, head_dim=128)
            qweight, scale = torch_npu.npu_dynamic_quant(weight)
            tensors[f"{name}.w8_weight"] = qweight.T.contiguous().cpu()
            tensors[f"{name}.w8_scale"] = scale.contiguous().cpu()
        filename = f"w8a8-{block}.safetensors"
        save_file(tensors, args.destination / filename)
        index.update(dict.fromkeys(tensors, filename))
        print(f"W8A8 block={block} projections={len(PROJECTIONS)}", flush=True)
    (args.destination / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}, indent=2))


if __name__ == "__main__":
    prepare()
