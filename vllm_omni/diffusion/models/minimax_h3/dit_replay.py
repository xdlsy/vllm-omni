# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in, rank-local DiT prediction snapshots for numerical validation."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DiTReplayConfig(BaseModel):
    """Startup-only configuration for one denoising step per validation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["record", "replay"]
    output_dir: Path
    reference_dir: Path | None = None
    step: Annotated[int, Field(strict=True, ge=1)] = 4

    @model_validator(mode="after")
    def validate_directories(self):
        if not self.output_dir.is_absolute() or (
            self.reference_dir is not None and not self.reference_dir.is_absolute()
        ):
            raise ValueError("DiT replay directories must be absolute paths")
        if (self.action == "replay") != (self.reference_dir is not None):
            raise ValueError("Only replay requires a reference_dir")
        if self.reference_dir is not None:
            source, target = self.reference_dir.resolve(), self.output_dir.resolve()
            if source.is_relative_to(target) or target.is_relative_to(source):
                raise ValueError("DiT replay input and output directories must be separate")
        return self


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compare(expected: torch.Tensor, actual: torch.Tensor) -> dict:
    if expected.dtype != actual.dtype or expected.shape != actual.shape:
        raise ValueError("Recorded and replayed DiT predictions differ in shape or dtype")
    if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
        raise ValueError("Non-finite DiT prediction")
    delta = actual.float() - expected.float()
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "exact": torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        ),
        "max_abs": delta.abs().max().item() if delta.numel() else 0.0,
        "rms": delta.square().mean().sqrt().item() if delta.numel() else 0.0,
    }


class DiTReplay:
    def __init__(self, config: DiTReplayConfig, *, group: dist.ProcessGroup | None = None):
        self.config = config
        self.group = group

    @contextmanager
    def _rank_io(self, phase: str) -> Iterator[None]:
        """Make every DiT rank observe an I/O failure before the next collective."""
        if self.group is None or dist.get_world_size(self.group) == 1:
            yield
            return
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        failed = torch.tensor(int(error is not None), dtype=torch.int32, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError(f"DiT snapshot failed on another rank during {phase}")

    def run(self, forward, *args, step_index: int, **kwargs):
        config = self.config
        if step_index + 1 != config.step:
            return forward(*args, **kwargs)

        rank = dist.get_rank() if self.group is not None or dist.is_initialized() else 0
        slot = Path(f"step-{config.step}") / f"rank-{rank}"
        output = config.output_dir / slot
        layout = kwargs.get("video_token_layout")
        geometry = asdict(layout) if layout is not None else None
        receipt: dict[str, object] = {"step": config.step, "rank": rank, "action": config.action}
        with self._rank_io("input preparation"):
            if config.reference_dir is not None:
                source = config.reference_dir / slot
                reference = json.loads((source / "receipt.json").read_text(encoding="utf-8"))
                if (reference["action"], reference["step"], reference["rank"]) != ("record", config.step, rank):
                    raise ValueError("Record and replay identify different DiT calls")
                inputs, predictions = source / "inputs.pt", source / "predictions.pt"
                if (
                    _digest(inputs) != reference["input_sha256"]
                    or _digest(predictions) != reference["prediction_sha256"]
                ):
                    raise ValueError("Reference tensor file digest differs")
                args, kwargs = torch.load(inputs, weights_only=True)
                if kwargs.get("video_token_layout") != geometry:
                    raise ValueError("Recorded and live video token layouts differ")
                if layout is not None:
                    kwargs["video_token_layout"] = layout

            output.mkdir(mode=0o700, parents=True, exist_ok=False)
            if config.action == "record":
                inputs = output / "inputs.pt"
                torch.save((args, {**kwargs, "video_token_layout": geometry} if layout is not None else kwargs), inputs)
        value = forward(*args, **kwargs)
        with self._rank_io("result recording"):
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise ValueError("DiT replay requires video and audio predictions")
            actual = tuple(tensor.detach().cpu() for tensor in value)
            if config.action == "record":
                if any(not torch.isfinite(tensor).all() for tensor in actual):
                    raise ValueError("Non-finite DiT prediction")
                predictions = output / "predictions.pt"
                torch.save(actual, predictions)
                receipt.update(input_sha256=_digest(inputs), prediction_sha256=_digest(predictions))
            else:
                expected = torch.load(predictions, weights_only=True, map_location="cpu")
                receipt.update(input_sha256=reference["input_sha256"], prediction_sha256=reference["prediction_sha256"])
                receipt["comparison"] = {
                    name: _compare(baseline, candidate)
                    for name, baseline, candidate in zip(("video", "audio"), expected, actual, strict=True)
                }
            (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return value
