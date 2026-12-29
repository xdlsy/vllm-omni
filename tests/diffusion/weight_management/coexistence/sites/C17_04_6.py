# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register complete request/stepwise runtime execution scopes for RFC 04-6."""

ROW = "C17"
PR = "04-6"
SITES = ("vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner._weight_execution",)
NEW_ROW = None
