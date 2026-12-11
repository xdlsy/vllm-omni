# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Install the uniform LO policy on the existing K5 SP8 formal service."""

import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch.distributed as dist

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from .frozen import wrap_frozen
from .same_service_control import request_features

_OFFLOAD_HOOK = "minimax_h3_k5_offload"


class _OffloadScopeHook(ModelHook):
    def __init__(self, scope, *, allow_frozen=False):
        self._scope = scope
        self._forward = wrap_frozen(self._call_original) if allow_frozen else self._call_original

    def _call_original(self, *args, **kwargs):
        with self._scope():
            return self.fn_ref.original_forward(*args, **kwargs)

    def new_forward(self, module, *args, **kwargs):
        return self._forward(*args, **kwargs)


@contextmanager
def _request_scope(offload):
    from .rsi_observe import _control

    selected = _control().get("framework_options")
    common = os.getenv("K5_FRAMEWORK_COMMON_FLAGS", "").split()
    with request_features(None if selected is None else [*selected, *common]), offload.run():
        yield


def attach_offload(model, offload):
    hooks = [(model, _OffloadScopeHook(partial(_request_scope, offload), allow_frozen=True))]
    hooks.extend((block, _OffloadScopeHook(partial(offload.layer, index))) for index, block in enumerate(model.blocks))
    with ExitStack() as rollback:
        for module, hook in hooks:
            registry = HookRegistry.get_or_create(module)
            if registry.get_hook(_OFFLOAD_HOOK) is not None:
                raise RuntimeError("K5 offload is already installed")
            rollback.callback(registry.remove_hook, _OFFLOAD_HOOK)
            registry.register_hook(_OFFLOAD_HOOK, hook)
        rollback.pop_all()


def _finalize_file_backed_layers(model, offload):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    for module_name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if not isinstance(quant_method, QuantizeMethodBase):
            continue
        meta_names = {
            f"{module_name}.{name}" if module_name else name
            for name, tensor in (*module.named_parameters(), *module.named_buffers())
            if tensor.is_meta
        }
        if not meta_names:
            continue
        if type(quant_method) is not UnquantizedLinearMethod or not meta_names <= offload.targets.keys():
            raise ValueError(f"Unsupported K5 file-backed layer: {module_name}")
        # K5 binds the validated raw or W8A8 layout when the layer enters its device slot.
        module._already_called_process_weights_after_loading = True


def install(model, checkpoint, device, base):
    from .host_packed_projections import HostPackedProjectionsLO
    from .vdn_lo import branch_sources, indexed_sources
    from .vdn_w8a8 import enable_w8a8

    model._k5_enabled = True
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
    _finalize_file_backed_layers(model, offload)
    rank = dist.get_rank()
    print(f"K5_RESIDENT rank={rank} placement={placement} n=0 bytes=0 lo={list(range(len(model.blocks)))}", flush=True)
    model.post_load_weights()
    offload.prepare_pinned_sources(range(len(model.blocks)))
    names = {*dict(model.named_parameters()), *dict(model.named_buffers())}
    attach_offload(model, offload)
    checkpoint._loras.clear()
    print(f"K5_PROFILE_READY rank={rank} sp=8 tp=1 w8a8=1 adaln=runtime blocks={len(model.blocks)}", flush=True)
    return names, offload
