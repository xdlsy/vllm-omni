# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""W8A8 projections backed by streamed checkpoint buffers."""

import torch
from torch import nn

W8A8_PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_FRACTAL_NZ = 29


class AscendW8A8Projection(nn.Module):
    """Consume a prepared [input, output] int8 matrix and one scale per output.

    The exporter groups Q, K, V before quantization. FC1 uses native gate/up
    order. Reordering either tensor here would break its channel alignment.
    """

    def __init__(self, linear: nn.Module) -> None:
        super().__init__()
        if linear.bias is not None or linear.tp_size != 1 or not linear.weight.is_meta:
            raise ValueError("Streamed W8A8 requires a bias-free TP1 projection on meta")
        rows, columns = linear.weight.shape
        self.register_buffer("w8_weight", torch.empty(columns, rows, dtype=torch.int8, device="meta"))
        self.register_buffer("w8_scale", torch.empty(rows, dtype=torch.float32, device="meta"))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        import torch_npu

        values, scales = torch_npu.npu_dynamic_quant(x)
        weight = torch_npu.npu_format_cast(self.w8_weight, _FRACTAL_NZ)
        result = torch_npu.npu_quant_matmul(
            values,
            weight,
            self.w8_scale,
            pertoken_scale=scales,
            output_dtype=x.dtype,
        )
        return result, None
