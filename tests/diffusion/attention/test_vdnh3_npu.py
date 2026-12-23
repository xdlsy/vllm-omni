# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import vdnh3_npu
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _install_ops(monkeypatch, ops):
    sdk = pytest.importorskip("mindiesd.layers.flash_attn.vdn_attn_ops")
    monkeypatch.setattr(sdk, "custom_ops", ops)
    monkeypatch.setattr(sdk, "is_npu_available", lambda: False)
    monkeypatch.setattr(sdk, "is_a5_device", lambda: False)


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


def _eagle(query, key, value, **kwargs):
    assert kwargs["q_input_layout"] == kwargs["kv_input_layout"] == "TND"
    assert kwargs["actual_seq_lengths"] == [len(query)]
    assert kwargs["actual_seq_lengths_kv"] == [len(key)]
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    mask = kwargs["block_sparse_mask"]
    assert mask.dtype == torch.int8 and mask.shape[:2] == (1, query.shape[1])
    qb, kb = kwargs["block_shape"]
    mask = mask.bool().repeat_interleave(qb, -2).repeat_interleave(kb, -1)[0, :, : len(query), : len(key)]
    q, k, v = (x.transpose(0, 1).float() for x in (query, key, value))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=kwargs["scale_value"])
    return out.transpose(0, 1).to(query.dtype), None


def _laser(query, key, value, **kwargs):
    assert kwargs["input_layout"] == "BNSD"
    assert query.size(-2) % 256 == key.size(-2) % 256 == 0
    assert query.size(-1) == key.size(-1) == value.size(-1) == 128
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    assert value.dtype == torch.float16 and torch.isfinite(value).all()
    padding = kwargs["pre_tokens"]
    used = key.size(-2) if padding == 2**31 - 1 else key.size(-2) - padding
    out = F.scaled_dot_product_attention(
        query.float(), key[:, :, :used].float(), value[:, :, :used].float(), scale=kwargs["scale_value"]
    )
    return None, out.to(query.dtype)


@pytest.mark.cpu
@pytest.mark.parametrize("provider", ["eagle_bsa", "laser"])
@pytest.mark.parametrize("anchors", ["none", "rows", "columns", "both"])
def test_exact_window_with_global_audio_ref_and_mixed_tail_blocks(monkeypatch, provider, anchors):
    window = VDNLayout(
        used=37,
        text_len=2,
        video_start=5,
        num_frames=7,
        frame_height=1,
        frame_width=4,
        chunk=2,
        radius=0,
        anchor_frames=anchors,
    )
    rng = torch.Generator().manual_seed(0)
    q, k, v = [torch.randn(1, 41, 2, 128, generator=rng).bfloat16() for _ in range(3)]
    ops = SimpleNamespace(eagle_block_sparse_attention=_eagle, laser_attention=_laser)
    _install_ops(monkeypatch, ops)
    result = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, provider=provider, softmax_scale=0.07, sparsity=0, laser_input_scale=4
    )
    torch.testing.assert_close(result, _reference(q, k, v, window, 0.07), rtol=0.01, atol=0.005)


@pytest.mark.cpu
def test_eagle_prunes_unprotected_keys(monkeypatch):
    block = 128
    window = VDNLayout(11 * block, 7, block, 9, 1, block, 0, 2, "both")
    q = torch.ones(1, window.used, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[:, window.frame_rows(6)[0] : window.frame_rows(6)[1]] = 2
    v = torch.arange(window.used, dtype=torch.float32)[:, None, None].expand_as(k[0]).unsqueeze(0).bfloat16()
    masks = []

    def capture(query, key, value, **kwargs):
        masks.append(kwargs["block_sparse_mask"])
        return _eagle(query, key, value, **kwargs)

    _install_ops(monkeypatch, SimpleNamespace(eagle_block_sparse_attention=capture))
    actual = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, sparsity=0.9)
    assert masks[0].all() and masks[1].all()
    assert masks[5].flatten().tolist() == [1, 1, 0, 0, 1, 0, 1, 1, 1]
    keep = torch.zeros(window.used, dtype=torch.bool)
    for index in (0, 1, 5, 7, 9, 10):
        keep[index * block : (index + 1) * block] = True
    start, stop = window.frame_rows(4)
    expected = (
        F.scaled_dot_product_attention(
            q[:, start:stop].transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            attn_mask=keep.reshape(1, -1),
            scale=0.07,
        )
        .transpose(1, 2)
        .bfloat16()
    )
    torch.testing.assert_close(actual[:, start:stop], expected)


@pytest.mark.cpu
def test_eagle_full_cover_disables_pruning(monkeypatch):
    window = VDNLayout(259, 1, 3, 2, 1, 128, 5, 1)
    q, k, v = [torch.randn(1, 260, 1, 128).bfloat16() for _ in range(3)]
    masks = []

    def capture(query, key, value, **kwargs):
        masks.append(kwargs["block_sparse_mask"])
        return _eagle(query, key, value, **kwargs)

    _install_ops(monkeypatch, SimpleNamespace(eagle_block_sparse_attention=capture))
    actual = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, sparsity=0.8)
    assert len(masks) == 1 and masks[0].all()
    torch.testing.assert_close(actual, _reference(q, k, v, window, 0.07))


@pytest.mark.cpu
def test_laser_recovers_fp16_value_overflow_and_retries_scores(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 4, 1, 128, dtype=torch.bfloat16)
    v = torch.full_like(q, 2**17)
    scales = []

    def inject_overflow(query, key, value, **kwargs):
        scales.append(kwargs["scale_value"])
        if len(scales) == 1:
            return None, torch.full_like(query, float("nan"))
        return _laser(query, key, value, **kwargs)

    _install_ops(monkeypatch, SimpleNamespace(laser_attention=inject_overflow))
    out = vdnh3_npu.vdn_window_attention_npu(q, q, v, window, provider="laser", softmax_scale=0.125)
    assert scales == [0.125, 0.25]
    torch.testing.assert_close(out, v)


@pytest.mark.cpu
def test_laser_persistent_overflow_raises(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 4, 1, 128, dtype=torch.bfloat16)
    scales = []

    def nonfinite(query, key, value, **kwargs):
        scales.append(kwargs["scale_value"])
        return None, torch.full_like(query, float("nan"))

    _install_ops(monkeypatch, SimpleNamespace(laser_attention=nonfinite))
    with pytest.raises(FloatingPointError, match="Laser"):
        vdnh3_npu.vdn_window_attention_npu(
            q, q, q, window, provider="laser", softmax_scale=0.125, laser_input_scale=256
        )
    assert scales == [8192.0, 16384.0, 32768.0]


@pytest.mark.cpu
def test_laser_does_not_reuse_values_across_forwards(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 6, 1, 128, dtype=torch.bfloat16)
    _install_ops(monkeypatch, SimpleNamespace(laser_attention=_laser))

    for fill in (1, 3):
        v = torch.full_like(q, fill)
        v[:, window.used :] = float("nan")
        actual = vdnh3_npu.vdn_window_attention_npu(q, q, v, window, provider="laser", softmax_scale=0.125)
        torch.testing.assert_close(actual[:, : window.used], v[:, : window.used])
        assert not actual[:, window.used :].count_nonzero()

    with pytest.raises(FloatingPointError, match="Laser"):
        vdnh3_npu.vdn_window_attention_npu(q, q, v.fill_(float("inf")), window, provider="laser", softmax_scale=0.125)


@pytest.mark.cpu
@pytest.mark.parametrize("used", [17, 256])
def test_laser_reuses_aligned_dense_keys_and_excludes_padding(monkeypatch, used):
    window = VDNLayout(used, 2, 3, 3, 1, 4, 1, 0, "none")
    generator = torch.Generator().manual_seed(7)
    query, key, value = [
        torch.randn(1, 2, used + 1, 128, generator=generator).bfloat16().transpose(1, 2) for _ in range(3)
    ]
    key[:, used:] = value[:, used:] = float("nan")
    banks = []

    def capture(query, key, value, **kwargs):
        banks.append((key, value))
        padding = kwargs["pre_tokens"]
        if padding != 2**31 - 1:
            assert not key[:, :, -padding:].count_nonzero()
            assert not value[:, :, -padding:].count_nonzero()
        return _laser(query, key, value, **kwargs)

    _install_ops(monkeypatch, SimpleNamespace(laser_attention=capture))
    actual = vdnh3_npu.vdn_window_attention_npu(query, key, value, window, provider="laser", softmax_scale=0.125)
    torch.testing.assert_close(actual, _reference(query, key, value, window, 0.125), rtol=0.01, atol=0.0078125)
    assert len(banks) == 5
    assert all(first.data_ptr() == second.data_ptr() for first, second in zip(banks[0], banks[1], strict=True))


@pytest.mark.cpu
def test_window_adapter_preserves_suffix_without_sdk(monkeypatch):
    window = VDNLayout(17, 2, 3, 3, 1, 4, 1, 0, "none")
    q = torch.zeros(1, 20, 2, 8, dtype=torch.bfloat16)
    calls = []

    def execute(query, key, value, groups, used, **kwargs):
        assert query.shape == q.shape[1:]
        assert query.data_ptr() == q.data_ptr()
        assert used == 17
        assert kwargs["protected_columns"] == [(0, 3), (15, 17)]
        assert sum(stop - start for start, stop, _ in groups) == used
        calls.append(kwargs["backend"])
        return query

    monkeypatch.setattr(vdnh3_npu, "_window_sdk", lambda: (None, execute))
    result = vdnh3_npu.vdn_window_attention_npu(q, q, q, window, provider="eagle_bsa", softmax_scale=0.5)
    assert calls == ["eagle_bsa"]
    assert result.shape == q.shape


@pytest.mark.cpu
def test_native_flash_keeps_padding_zero_without_sd(monkeypatch):
    def attend(q, k, v, **kwargs):
        result = F.scaled_dot_product_attention(
            *(x.transpose(1, 2).float() for x in (q, k, v)), scale=kwargs["softmax_scale"]
        )
        return result.transpose(1, 2).to(q.dtype)

    monkeypatch.setattr(vdnh3_npu, "_window_sdk", lambda: pytest.fail("Native FA must not load SD"))
    monkeypatch.setattr(vdnh3_npu.FlashAttentionImpl, "_npu_fusion_attention", attend, raising=False)
    window = VDNLayout(17, 2, 3, 3, 1, 4, 1, 0, "none")
    generator = torch.Generator().manual_seed(153)
    q, k, v = [torch.randn(1, 20, 2, 8, generator=generator).bfloat16() for _ in range(3)]
    v[:, window.used :] = float("nan")
    result = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, provider="flash_attn", softmax_scale=0.5)
    torch.testing.assert_close(result, _reference(q, k, v, window, 0.5))


@pytest.mark.cpu
@pytest.mark.parametrize("provider", ["laser", "eagle_bsa"])
def test_explicit_provider_requires_window_sdk(monkeypatch, provider):
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", None)
    with pytest.raises(ImportError, match="vdn_window_attention"):
        vdnh3_npu.prepare_vdn_npu_provider(provider, 128, 0.0)
