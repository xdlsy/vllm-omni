# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Install the uniform LO policy on the existing K5 SP8 formal service."""

import os
from functools import wraps
from pathlib import Path

import torch.distributed as dist

from .frozen import attach
from .host_packed_projections import HostPackedProjectionsLO
from .same_service_control import request_features
from .vdn_lo import branch_sources, indexed_sources
from .vdn_w8a8 import enable_w8a8


def attach_offload(model, offload):
    def wrap(original, scope):
        @wraps(original)
        def forward(*args, **kwargs):
            with scope():
                return original(*args, **kwargs)

        return forward

    for index, block in enumerate(model.blocks):
        block.forward = wrap(block.forward, lambda index=index: offload.layer(index))
    model.forward = wrap(model.forward, offload.run)


def _install(model, checkpoint, device, base):
    adapter = Path(checkpoint.root).resolve()
    expected = os.getenv("VDN_ADAPTER_DIR")
    if expected and adapter != Path(expected).resolve():
        raise ValueError("VDN_ADAPTER_DIR differs from the selected VDN checkpoint")
    base = Path(os.environ.get("K5_BASE_TRANSFORMER_DIR", base))
    fused = Path(os.environ["FUSED_DIR"])
    quant = Path(os.environ["W8A8_DIR"])
    branch = adapter / "linear_branch/model.safetensors"
    fused_names, _ = indexed_sources(fused)
    branch_names, _ = branch_sources(branch)
    if set(checkpoint._loras) - fused_names.keys():
        raise ValueError("K5 overlay must cover every adapter target")
    if set(branch_names) != model.vdn_parameter_names():
        raise ValueError("K5 linear branch weights do not match the service model")
    enable_w8a8(model)

    placement = os.environ["K5_CACHE_PLACEMENT"]
    if placement != "all" or len(model.blocks) != 50:
        raise ValueError(f"Expected full prefetch of 50 DiT blocks: {placement}, {len(model.blocks)}")
    slots = int(os.environ["K5_LO_SLOTS"])
    if slots not in (2, 3):
        raise ValueError(f"Unsupported number of reusable K5 weight slots: {slots}")
    offload = HostPackedProjectionsLO(model, base, fused, branch, device, w8a8=quant, num_slots=slots)
    rank = dist.get_rank()
    print(f"K5_RESIDENT rank={rank} placement={placement} n=0 bytes=0 lo={list(range(len(model.blocks)))}", flush=True)
    attach_offload(model, offload)
    model.post_load_weights()
    offload.prepare_pinned_sources(range(len(model.blocks)))
    names = {*dict(model.named_parameters()), *dict(model.named_buffers())}
    checkpoint._loras.clear()
    print(f"K5_PROFILE_READY rank={rank} sp=8 tp=1 w8a8=1 adaln=runtime blocks={len(model.blocks)}", flush=True)
    return names, offload


def install(model, checkpoint, device, base):
    model._k5_enabled = True
    installed = _install(model, checkpoint, device, base)
    model_forward = model.forward

    @wraps(model_forward)
    def forward_with_feature_options(*args, **kwargs):
        from .rsi_observe import _control

        selected = _control().get("framework_options")
        common = os.getenv("K5_FRAMEWORK_COMMON_FLAGS", "").split()
        with request_features(None if selected is None else [*selected, *common]):
            return model_forward(*args, **kwargs)

    model.forward = forward_with_feature_options
    attach(model, device)
    return installed
