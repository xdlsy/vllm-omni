# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the K5 fused BF16 and W8A8 checkpoint overlays on an allocated Ascend device."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


def fuse(transformer, config, adapter_dir, destination):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint

    checkpoint = VDNCheckpoint.from_path(adapter_dir, head_dim=config["attention_head_dim"])
    if checkpoint is None:
        raise ValueError(f"Expected an OpenVDN H3 checkpoint at {adapter_dir}")
    weights = json.loads((transformer / "model.safetensors.index.json").read_text())["weight_map"]
    groups = defaultdict(list)
    for name in checkpoint._loras:
        block = int(name.split(".")[1]) if name.startswith("blocks.") else -1
        groups[block].append(name)
    index = {}
    for block, names in sorted(groups.items()):
        tensors = {}
        for name in sorted(names):
            with safe_open(transformer / weights[name], framework="pt", device="cpu") as source:
                tensors[name] = checkpoint._fuse(name, source.get_tensor(name)).cpu().contiguous()
        filename = f"fused-{block}.safetensors"
        save_file(tensors, destination / filename)
        index.update(dict.fromkeys(tensors, filename))
        print(f"Fused block {block}", flush=True)
    if set(index) != checkpoint._fused:
        raise ValueError("Adapter coverage differs from the written overlay")
    return index


def quantize(config, fused, destination, device):
    import torch_npu
    from safetensors import safe_open
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    weights = json.loads((fused / "model.safetensors.index.json").read_text())["weight_map"]
    index = {}
    for block in range(config["num_layers"]):
        tensors = {}
        for proj in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            module = f"blocks.{block}.{proj}"
            key = f"{module}.weight"
            with safe_open(fused / weights[key], framework="pt", device="cpu") as source:
                weight = source.get_tensor(key).to(device)
            if proj == "attn.qkv_proj":
                weight = _reorder_grouped_qkv_to_qkv(
                    weight,
                    num_query_groups=config["num_attention_heads"],
                    heads_per_group=1,
                    head_dim=config["attention_head_dim"],
                )
            quantized, scales = torch_npu.npu_dynamic_quant(weight)
            tensors[f"{module}.w8_weight"] = quantized.T.contiguous().cpu()
            tensors[f"{module}.w8_scale"] = scales.contiguous().cpu()
        filename = f"w8a8-{block}.safetensors"
        save_file(tensors, destination / filename)
        index.update(dict.fromkeys(tensors, filename))
        print(f"Quantized block {block}", flush=True)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", required=True, type=Path, help="Ref2VA transformer directory")
    parser.add_argument("--device", required=True, type=int, help="Process-visible NPU ordinal")
    parser.add_argument("--output", required=True, type=Path, help="New checkpoint directory")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("fuse").add_argument("--adapter", required=True, type=Path)
    stages.add_parser("quantize").add_argument("--fused", required=True, type=Path)
    args = parser.parse_args()

    import torch
    import torch_npu

    config = json.loads((args.transformer / "config.json").read_text())
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch_npu.npu.set_device(args.device)
    with torch.inference_mode(), TemporaryDirectory(prefix=".prepare-k5-", dir=output.parent) as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        if args.stage == "fuse":
            index = fuse(args.transformer, config, args.adapter, stage)
        else:
            index = quantize(config, args.fused, stage, f"npu:{args.device}")
        (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}, indent=2))
        stage.rename(output)


if __name__ == "__main__":
    main()
