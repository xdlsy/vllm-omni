# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import dataclass

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.ascend_vdn_config import AscendVDNOffloadConfig
from vllm_omni.diffusion.models.minimax_h3.dit_replay import DiTReplay, DiTReplayConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass(frozen=True)
class VideoLayout:
    used_len: int
    roles: tuple[str, ...]


def test_replay_loads_recorded_inputs_only_at_selected_step(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    record = DiTReplay(DiTReplayConfig(action="record", output_dir=reference, step=4))
    replay = DiTReplay(DiTReplayConfig(action="replay", output_dir=candidate, reference_dir=reference, step=4))

    def predict(video, *, audio, video_token_layout):
        assert isinstance(video_token_layout, VideoLayout)
        return video + 1, audio.square()

    layout = VideoLayout(4, ("target",))
    example = torch.tensor([2, 4], dtype=torch.bfloat16)
    current = torch.zeros_like(example)
    record.run(predict, example, audio=example, video_token_layout=layout, step_index=2)
    assert not reference.exists()
    record.run(predict, example, audio=example, video_token_layout=layout, step_index=3)
    video, audio = replay.run(predict, current, audio=current, video_token_layout=layout, step_index=3)
    torch.testing.assert_close(video, torch.tensor([3, 5], dtype=torch.bfloat16))
    torch.testing.assert_close(audio, torch.tensor([4, 16], dtype=torch.bfloat16))
    receipt = json.loads((candidate / "step-4/rank-0/receipt.json").read_text())
    assert receipt["comparison"]["audio"]["exact"]
    assert receipt["comparison"]["video"]["exact"]
    with pytest.raises(FileExistsError):
        record.run(predict, example, audio=example, video_token_layout=layout, step_index=3)

    broken_layout = VideoLayout(5, ("target",))
    mismatch = DiTReplay(
        DiTReplayConfig(action="replay", output_dir=tmp_path / "mismatch", reference_dir=reference, step=4)
    )
    with pytest.raises(ValueError, match="layouts differ"):
        mismatch.run(predict, current, audio=current, video_token_layout=broken_layout, step_index=3)
    with (reference / "step-4/rank-0/inputs.pt").open("ab") as stream:
        stream.write(b"unexpected change")
    damaged = DiTReplay(
        DiTReplayConfig(action="replay", output_dir=tmp_path / "damaged", reference_dir=reference, step=4)
    )
    with pytest.raises(ValueError, match="digest differs"):
        damaged.run(predict, current, audio=current, video_token_layout=layout, step_index=3)
    assert not (tmp_path / "damaged").exists()


@pytest.mark.parametrize("slots", [True, 1, 4, "2"])
def test_weight_streaming_config_rejects_unsupported_slot_counts(tmp_path, slots):
    with pytest.raises(ValueError, match="num_slots"):
        AscendVDNOffloadConfig.model_validate(
            {
                "fused_weights_dir": str(tmp_path / "fused"),
                "w8a8_weights_dir": str(tmp_path / "int8"),
                "num_slots": slots,
            }
        )


def test_weight_streaming_config_rejects_unrecognized_options(tmp_path):
    with pytest.raises(ValueError, match="extra_forbidden"):
        AscendVDNOffloadConfig.model_validate(
            {"fused_weights_dir": str(tmp_path / "fused"), "w8a8_weights_dir": str(tmp_path / "int8"), "unknown": False}
        )


@pytest.mark.parametrize("failing_vote", [1, 2])
def test_replay_propagates_another_ranks_snapshot_failure(tmp_path, monkeypatch, failing_vote):
    group = object()
    calls = []

    def all_reduce(failed, *, op, group):
        calls.append("vote")
        if calls.count("vote") == failing_vote:
            failed.fill_(1)

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 8)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    replay = DiTReplay(DiTReplayConfig(action="record", output_dir=tmp_path, step=4), group=group)

    def predict(video):
        calls.append("forward")
        return video, video

    with pytest.raises(RuntimeError, match="snapshot failed on another rank"):
        replay.run(predict, torch.zeros(1), step_index=3)
    assert calls == (["vote"] if failing_vote == 1 else ["vote", "forward", "vote"])
