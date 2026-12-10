# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in native v9 dispatch from frame features."""

import inspect
import logging
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)
_STOCK_REJECTION = "Full VDN dispatch rejected:"


@lru_cache(maxsize=16)
def _dispatch_parameters(frontend):
    try:
        return inspect.signature(frontend).parameters
    except (TypeError, ValueError):
        return {}


def try_shallow(frontend, inputs, options, *, allow_temp):
    q = inputs[0]
    if q.device.type != "npu" or torch.compiler.is_compiling():
        return None
    text = (options["text_k"], options["text_v"], options["text_beta"])
    if any(t is None or t.shape[0] == 0 for t in text) or set(options["short_conv"] or ()) != {"k", "v"}:
        # The archived short-conv launcher dispatches v11 when the seed is absent.
        return None
    parameters = _dispatch_parameters(frontend)
    options = dict(options, frame_tile=64)
    if "shallow_only" in parameters and "shallow_temp" in parameters:
        result = frontend(*inputs, **options, shallow_only=True, shallow_temp=allow_temp)
        if result is None:
            logger.debug(
                "Shallow provider rejected shape=%s grid=%s before launch",
                getattr(q, "shape", None),
                options.get("frame_size"),
            )
        return result
    if "require_native" not in parameters:
        logger.debug("Shallow dispatch unavailable without a strict native frontend")
        return None
    try:
        return frontend(*inputs, **options, require_native=True)
    except RuntimeError as exc:
        # The archived strict frontend emits this before any native launch.
        # Device launch and computation errors must propagate to the caller.
        if not str(exc).startswith(_STOCK_REJECTION):
            raise
        logger.debug("Shallow provider rejected the input before launch: %s", exc)
        return None
