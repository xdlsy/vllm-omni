# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import vdnh3_npu
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _reference(q, k, v, window, scale):
    rows = torch.arange(window.used)
    frame = (rows - window.video_start) // window.tokens_per_frame
    global_rows = (rows < window.video_start) | (rows >= window.video_end)
    group = frame // max(1, window.chunk)
    mask = (group[:, None] - group[None, :]).abs() <= window.radius
    mask |= global_rows[:, None] | global_rows[None, :]
    for anchor in window.dense_row_frames:
        mask |= frame[:, None] == anchor
    for anchor in window.dense_column_frames:
        mask |= frame[None, :] == anchor
    inputs = [x[:, : window.used].transpose(1, 2).float() for x in (q, k, v)]
    out = torch.zeros_like(q)
    out[:, : window.used] = F.scaled_dot_product_attention(*inputs, attn_mask=mask, scale=scale).transpose(1, 2)
    return out


@pytest.mark.cpu
@pytest.mark.parametrize("anchors", ["none", "rows", "columns", "both"])
@pytest.mark.parametrize("radius", [0, 8])
def test_sd_window_matches_dense_mask_with_suffix_and_padding(anchors, radius):
    pytest.importorskip("mindiesd.layers.flash_attn")
    window = VDNLayout(37, 2, 5, 7, 1, 4, 2, radius, anchors)
    generator = torch.Generator().manual_seed(153)
    q, k, v = [torch.randn(1, 41, 2, 128, generator=generator).bfloat16() for _ in range(3)]
    v[:, window.used :] = float("nan")
    provider, ratio = vdnh3_npu.prepare_vdn_npu_provider(None, q.shape[-1], 0.0)
    result = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, provider=provider, softmax_scale=0.07, sparsity=ratio)
    torch.testing.assert_close(result, _reference(q, k, v, window, 0.07), rtol=0.01, atol=0.005)
    assert not result[:, window.used :].count_nonzero()


@pytest.mark.cpu
@pytest.mark.parametrize("provider", ["flash_attn", "laser", "eagle_bsa", "custom"])
def test_window_adapter_preserves_suffix(monkeypatch, provider):
    window = VDNLayout(17, 2, 3, 3, 1, 4, 1, 0, "none")
    q = torch.zeros(1, 20, 2, 8, dtype=torch.bfloat16)
    calls = []

    def execute(query, key, value, groups, used, **kwargs):
        assert query.shape == q.shape[1:]
        assert query.data_ptr() == q.data_ptr()
        assert used == 17
        assert kwargs["window"] is window
        assert sum(stop - start for start, stop, _ in groups) == used
        calls.append(kwargs["backend"])
        return query

    monkeypatch.setattr(vdnh3_npu, "_window_sdk", lambda: (None, execute))
    result = vdnh3_npu.vdn_window_attention_npu(q, q, q, window, provider=provider, softmax_scale=0.5)
    assert calls == [provider]
    assert result.shape == q.shape


@pytest.mark.cpu
def test_window_requires_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", None)
    with pytest.raises(ImportError, match="vdn_window_attention"):
        vdnh3_npu.prepare_vdn_npu_provider(None, 128, 0.0)
