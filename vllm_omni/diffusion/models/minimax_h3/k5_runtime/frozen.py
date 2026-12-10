# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Record and replay rank-local DiT calls for K5 service precision checks."""

import hashlib
import json
import os
from dataclasses import asdict
from functools import wraps
from pathlib import Path

import torch

from . import rsi_observe


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare(expected, actual):
    if expected.dtype != actual.dtype or expected.shape != actual.shape:
        raise ValueError("Frozen DiT prediction shape or dtype differs")
    if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
        raise ValueError("Non-finite frozen DiT prediction")
    delta = actual.float() - expected.float()
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "exact": torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8), expected.contiguous().reshape(-1).view(torch.uint8)
        ),
        "max_abs": delta.abs().max().item() if delta.numel() else 0.0,
        "rms": delta.square().mean().sqrt().item() if delta.numel() else 0.0,
    }


def attach(model, device):
    if os.environ.get("K5_ENABLE_FROZEN") != "1":
        return
    forward = model.forward

    @wraps(forward)
    def frozen_forward(*args, **kwargs):
        control = rsi_observe._control()
        action = control.get("frozen_action")
        index = rsi_observe._current_step
        if not action or index is None or index + 1 not in control.get("frozen_steps", [4]):
            return forward(*args, **kwargs)
        if action not in ("record", "replay"):
            raise ValueError(f"Unknown frozen action {action!r}")
        rank = rsi_observe._rank()
        slot = Path("frozen") / f"step-{index + 1}" / f"rank-{rank}"
        output = rsi_observe.result_path(control["attempt"], slot)
        # One DiT invocation per requested step/rank. A partial slot belongs to
        # its original attempt, so retries use a fresh attempt ID.
        output.mkdir(parents=True, exist_ok=False)
        reference_name = control["attempt"]
        if action == "replay":
            reference_name = rsi_observe.run_name(control["frozen_reference"])
            reference_receipt = rsi_observe.result_path(reference_name, slot, "receipt.json")
            record = json.loads(reference_receipt.read_text(encoding="utf-8"))
            if record["action"] != "record" or record["step"] != index + 1 or record["rank"] != rank:
                raise ValueError("Frozen record and replay identify different DiT calls")
        inputs = rsi_observe.result_path(reference_name, slot, "inputs.pt")
        outputs = rsi_observe.result_path(reference_name, slot, "predictions.pt")
        # Ref2VA's layout is a dataclass containing integers, role strings and
        # nested spans. Store these values without serializing Python classes.
        layout = kwargs.get("video_token_layout")
        geometry = asdict(layout) if layout is not None else None
        if action == "record":
            saved = {**kwargs, "video_token_layout": geometry} if layout is not None else kwargs
            torch.save((args, saved), inputs)
        else:
            if _digest(inputs) != record["input_sha256"] or _digest(outputs) != record["prediction_sha256"]:
                raise ValueError("Frozen reference tensor file digest differs")
            # This is a locally produced record. Preserve CPU tensors and load
            # rank-local device tensors on their original logical device.
            args, kwargs = torch.load(inputs, weights_only=True)
            if kwargs.get("video_token_layout") != geometry:
                raise ValueError("Frozen and live video token layouts differ")
            if layout is not None:
                kwargs["video_token_layout"] = layout
        value = forward(*args, **kwargs)
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("Expected video and audio predictions")
        actual = tuple(t.detach().cpu() for t in value)
        receipt = {"step": index + 1, "rank": rank, "action": action}
        if action == "record":
            if any(not tensor.isfinite().all() for tensor in actual):
                raise ValueError("Non-finite frozen DiT prediction")
            torch.save(actual, outputs)
            receipt.update(input_sha256=_digest(inputs), prediction_sha256=_digest(outputs))
        else:
            expected = torch.load(outputs, weights_only=True, map_location="cpu")
            receipt.update(input_sha256=record["input_sha256"], prediction_sha256=record["prediction_sha256"])
            receipt["comparison"] = {
                name: _compare(original, replay)
                for name, original, replay in zip(("video", "audio"), expected, actual, strict=True)
            }
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return value

    model.forward = frozen_forward
