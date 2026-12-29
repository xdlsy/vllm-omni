# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the standalone preloader boundary without importing the model stack."""

import runpy
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion/weight_management/ipc_standby.py"


def test_preload_accepts_only_dependencies():
    check = runpy.run_path(str(_SCRIPT))["check_boundary"]
    check(("torch", "torch_npu", "vllm", "transformers", "diffusers"), False)


@pytest.mark.parametrize(
    ("modules", "initialized"),
    [(("vllm_omni",), False), (("vllm_omni.diffusion",), False), (("torch_npu",), True)],
)
def test_standby_rejects_early_initialization(modules, initialized):
    check = runpy.run_path(str(_SCRIPT))["check_boundary"]
    with pytest.raises(RuntimeError, match="boundary"):
        check(modules, initialized)
