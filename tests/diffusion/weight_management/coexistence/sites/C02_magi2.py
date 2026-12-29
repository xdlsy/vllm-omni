# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C02"
PR = "14-magi2"
SITES = (
    "vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py::BF16Magi2MultiHeadMoE.__init__",
    "vllm_omni/diffusion/models/magi2/modeling_magi2.py::Magi2PreviewTransformer.__init__",
)
