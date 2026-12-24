# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify per-forward VDN RoPE gathering in the real DiT block loop."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn


class _ObserveBlock(nn.Module):
    def __init__(self, observations: list[torch.Tensor]) -> None:
        super().__init__()
        self.observations = observations

    def forward(
        self, hidden: torch.Tensor, *, rope_table: torch.Tensor, defer_gate: bool = False, **kwargs: object
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert kwargs["vdn_window"] is not None
        self.observations.append(rope_table)
        return (hidden, hidden.new_ones(1)) if defer_gate else hidden


class _Prepare(nn.Module):
    def __init__(self, start: int, rows: int) -> None:
        super().__init__()
        self.start, self.rows = start, rows

    def forward(
        self, hidden: torch.Tensor, rope: torch.Tensor, combined: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return hidden, rope, combined.narrow(0, self.start, self.rows)


class _Final(nn.Module):
    def forward(self, hidden: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        return hidden[:, :2], hidden[:, 2:]


def _inputs(total: int, used: int) -> dict[str, object]:
    from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout, VideoTokenSpan

    video = torch.tensor([3, 4])
    return {
        "x": torch.zeros(1, total, 2),
        "audio_x": torch.zeros(1, total, 1),
        "img_position_ids": torch.zeros(1, total, 3, dtype=torch.long),
        "unique_timesteps": torch.tensor([0.5]),
        "inverse_indices": torch.zeros(total, dtype=torch.long),
        "update_mask": torch.ones(len(video)),
        "token_tags": torch.zeros(total, dtype=torch.long),
        "prompt_embeds": torch.zeros(1, 2),
        "img_pos_info": {"position_ids": video},
        "audio_pos_info": {"position_ids": torch.tensor([1])},
        "text_pos_info": {"position_ids": torch.tensor([0])},
        "img_pos_for_infer_output_info": {"position_ids": video},
        "packed_seq_params": {"cu_seqlens_q": torch.tensor([0, used, total]), "max_seqlen_q": used},
        "refiner_packed_seq_params": {"cu_seqlens_q": torch.tensor([0, 1, 1]), "max_seqlen_q": 1},
        "video_token_layout": VideoTokenLayout(
            used_len=used, video_spans=(VideoTokenSpan(start=3, latent_grid=(used - 3, 1, 1), role="target"),)
        ),
    }


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_vdn_gathers_rope_once_and_reuses_it_only_within_a_forward(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

    model = object.__new__(h3.MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.arch = h3.MiniMaxH3DiTArchConfig(
        rope_inv_freq_len=1, latents_dim=2, audio_latents_dim=1, patch_size=(1, 1, 1)
    )
    model.vdn_config = h3.VDNConfig(
        chunk=1,
        radius=1,
        anchor_frames="both",
        enable_softmax_gate=True,
        enable_text_state=False,
        bridge="alpha",
        short_conv=(),
    )
    local_rows = 7
    start, total = (size - 1) * local_rows, size * local_rows
    group = object()
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    monkeypatch.setattr(model, "_rope_local_span", lambda _seq_len: (start, local_rows))
    local_hidden = torch.zeros(local_rows, 3)
    monkeypatch.setattr(model, "_embed", lambda **_kwargs: (local_hidden, torch.zeros(1)))
    model.sp_prepare = _Prepare(start, local_rows)
    model.local_sp_prepare = _Prepare(start, local_rows)
    model.sp_gather = lambda _tensor: torch.zeros(total, 3)
    model.final_layer = _Final()
    block_tables: list[torch.Tensor] = []
    model.blocks = nn.ModuleList(_ObserveBlock(block_tables) for _ in range(5))
    gather_outputs: list[torch.Tensor] = []
    payload = torch.empty(0)

    def gather(output: torch.Tensor, local: torch.Tensor, *, group: object) -> None:
        assert group is parallel_state.get_sp_group().ulysses_group
        assert not block_tables
        assert local.is_contiguous()
        torch.testing.assert_close(local, payload[start : start + local_rows], atol=0, rtol=0)
        output.copy_(payload)
        gather_outputs.append(output)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    for index, used in enumerate((total - 1, total - 2)):
        payload = (torch.arange(total * 6).reshape(total, 6) + index * 512).to(torch.bfloat16)
        padded = torch.stack((payload, payload), dim=-1)
        local_rope = padded[start : start + local_rows, :, 0]
        model(**_inputs(total, used), rope_table=local_rope)
        expected = local_rope if size == 1 else gather_outputs[index]
        assert len(gather_outputs) == ((index + 1) if size > 1 else 0)
        assert len(block_tables) == 5 and all(table is expected for table in block_tables)
        torch.testing.assert_close(expected, payload, atol=0, rtol=0)
        block_tables.clear()
    if size > 1:
        assert gather_outputs[0] is not gather_outputs[1]
