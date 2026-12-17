# SPDX-License-Identifier: Apache-2.0
"""Bootstrap contracts for the optional independent VDN return domain."""

import sys
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.distributed import parallel_state


@pytest.mark.parametrize("degree", [2, 4, 8])
def test_independent_group_order_and_selection(monkeypatch, degree):
    groups = [list(range(degree)), list(range(degree, 2 * degree))]
    local = object()
    calls = []

    def create(ranks):
        calls.append(ranks)
        return local if degree in ranks else None

    modules = SimpleNamespace(create_hccl_window_group=create, create_aicpu_window_group=None)
    monkeypatch.setitem(sys.modules, "mindiesd.parallel.vdn_collectives", modules)
    monkeypatch.setattr(parallel_state, "_SP_WINDOW_RETURN", None)
    monkeypatch.setattr(parallel_state, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: degree * 2)
    monkeypatch.delenv("VLLM_OMNI_VDN_AICPU_WINDOW_GROUP", raising=False)
    monkeypatch.delenv("VLLM_OMNI_VDN_HCCL_WINDOW_GROUP", raising=False)
    parallel_state._init_sp_window_return_group(groups, degree, 1, 1)
    assert not calls
    monkeypatch.setenv("VLLM_OMNI_VDN_HCCL_WINDOW_GROUP", "1")
    parallel_state._init_sp_window_return_group(groups, degree, 1, 1)
    assert calls == groups
    assert parallel_state.get_sp_window_return_group() is local
    monkeypatch.setenv("VLLM_OMNI_VDN_AICPU_WINDOW_GROUP", "1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        parallel_state._init_sp_window_return_group(groups, degree, 1, 1)
