# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise K5 offload scopes and frozen DiT replay without loading the service."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_record_and_replay_dit_call(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root / "vllm_omni/diffusion/models/minimax_h3"))
    from k5_runtime import frozen, rsi_observe

    @dataclass(frozen=True, slots=True)
    class Span:
        start: int
        role: str

    @dataclass(frozen=True, slots=True)
    class Layout:
        used_len: int
        spans: tuple

    class Model(torch.nn.Module):
        def forward(self, video, *, audio, video_token_layout):
            assert isinstance(video_token_layout, Layout)
            return video + 1, audio.square()

    monkeypatch.setenv("K5_ENABLE_FROZEN", "1")
    monkeypatch.setenv("K5_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("K5_CAPTURE_CONTROL", str(tmp_path / "control.json"))
    inputs = torch.tensor([2, 4], dtype=torch.bfloat16)
    forward = frozen.wrap_frozen(Model())

    def run(attempt, action, x, length=4, **control):
        config = dict(attempt=attempt, label=attempt, frozen_action=action, **control)
        (tmp_path / "control.json").write_text(json.dumps(config))
        return forward(x, audio=x, video_token_layout=Layout(length, (Span(1, "target"),)))

    monkeypatch.setattr(rsi_observe, "_current_step", 0)
    run("baseline", "record", inputs)
    assert not (tmp_path / "baseline").exists()
    monkeypatch.setattr(rsi_observe, "_current_step", 3)
    original = run("baseline", "record", inputs)
    actual = run("candidate", "replay", torch.zeros_like(inputs), frozen_reference="baseline")
    assert all(torch.equal(a, b) for a, b in zip(original, actual, strict=True))
    slot = Path("frozen/step-4/rank-0")
    receipt = json.loads((tmp_path / "candidate" / slot / "receipt.json").read_text())
    assert all(receipt["comparison"][k]["exact"] for k in ("video", "audio"))
    with pytest.raises(FileExistsError):
        run("baseline", "record", inputs)
    with pytest.raises(ValueError, match="layouts differ"):
        run("wrong-layout", "replay", inputs, length=5, frozen_reference="baseline")
    with (tmp_path / "baseline" / slot / "inputs.pt").open("ab") as stream:
        stream.write(b"unexpected change")
    with pytest.raises(ValueError, match="digest differs"):
        run("changed", "replay", inputs, frozen_reference="baseline")
    with pytest.raises(ValueError, match="single run directory"):
        run("../escape", "record", inputs)
    chosen = {"profile": True, "profile_ranks": list(range(8))}
    assert all(rsi_observe.profile_this_rank(chosen, 3, rank) for rank in range(8))
    assert not any(rsi_observe.profile_this_rank(chosen, 4, rank) for rank in range(8))
    assert rsi_observe.profile_this_rank({"profile": True, "profile_rank": 6}, 3, 6)
    assert not rsi_observe.profile_this_rank({"profile": True, "profile_rank": 6}, 3, 0)


def test_k5_scope_unwinds_after_block_failure(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.k5_runtime import rsi_observe
    from vllm_omni.diffusion.models.minimax_h3.k5_runtime.k5_formal_install import attach_offload
    from vllm_omni.diffusion.models.minimax_h3.k5_runtime.same_service_control import enabled

    events = []

    class Offloader:
        @contextmanager
        def run(self):
            events.append("enter request")
            try:
                yield
            finally:
                events.append("exit request")

        @contextmanager
        def layer(self, index):
            events.append(f"enter block {index}")
            try:
                yield
            finally:
                events.append(f"exit block {index}")

    class Block(torch.nn.Module):
        def forward(self, value, *, fail=False):
            assert enabled("K5_TEST_FEATURE")
            events.append("forward")
            if fail:
                raise ValueError("block failed")
            return value + 1

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block()])

        def forward(self, value, *, fail=False):
            return self.blocks[0](value, fail=fail)

    monkeypatch.setattr(rsi_observe, "_control", lambda: {"framework_options": ["K5_TEST_FEATURE"]})
    monkeypatch.delenv("K5_ENABLE_FROZEN", raising=False)
    monkeypatch.delenv("K5_TEST_FEATURE", raising=False)
    model = Model()
    attach_offload(model, Offloader())
    expected = ["enter request", "enter block 0", "forward", "exit block 0", "exit request"]

    with pytest.raises(ValueError, match="block failed"):
        model(1, fail=True)
    assert events == expected
    assert not enabled("K5_TEST_FEATURE")

    events.clear()
    assert model(1) == 2
    assert events == expected
