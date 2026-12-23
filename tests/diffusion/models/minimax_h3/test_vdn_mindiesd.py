# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 VDN delegated to MindIE-SD's ``vdn_attention`` layer."""

import importlib
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as transformer
from vllm_omni.diffusion.models.minimax_h3 import vdnh3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HEADS, DIM, HIDDEN, ROWS = 8, 4, 32, 24
ADAPTER = "vllm_omni.diffusion.models.minimax_h3.vdn_mindiesd"
OFFLOAD = {
    "minimax_h3_ascend_vdn_offload": {"fused_weights_dir": Path.cwd() / "f", "w8a8_weights_dir": Path.cwd() / "w"}
}
BRANCH = "vdn.linear_attention."


class Linear(nn.Module):
    """One rank of a vLLM linear: built with a prefix and returning ``(output, bias)``."""

    built: dict = {}

    def __init__(self, in_features, out_features, *, bias=False, prefix="", **options):
        super().__init__()
        self.prefix = prefix
        self.options = options
        self.weight = nn.Parameter(torch.zeros(out_features, in_features, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16)) if bias else None
        Linear.built[prefix] = self

    def forward(self, x):
        return F.linear(x, self.weight, self.bias), None


class Options(dict):
    @property
    def window_backend(self):
        return self["window_backend"] or "flash_attn"


class SDKLayer(nn.Module):
    """Stand-in for ``mindiesd.layers.flash_attn.vdn_attention``."""

    def __init__(
        self,
        config,
        window_backend,
        linear_backend,
        streaming,
        laser_input_scale,
        parallel,
        layer_factory,
        q_norm,
        k_norm,
        out_proj,
    ):
        super().__init__()
        heads, dim, hidden = (config[key] for key in ("num_heads", "head_dim", "hidden_size"))
        self.local_heads, self.head_dim = heads, dim
        self.sp_size = 8 if parallel and parallel["ulysses_group"] else 1
        if linear_backend == "unknown":
            raise ValueError("rejected by SD")
        self.options = Options(
            config=config,
            window_backend=window_backend,
            linear_backend=linear_backend,
            streaming=streaming,
            laser_input_scale=laser_input_scale,
            parallel=parallel,
        )
        self.calls = []
        self.q_norm, self.k_norm, self.out_proj = q_norm, k_norm, out_proj
        self.softmax_gate = nn.Module()
        self.softmax_gate.up = layer_factory("column", hidden, heads, bias=True, name="vdn.softmax_gate.up")
        self.vdn = nn.Module()
        self.vdn.linear_attention = linear = nn.Module()
        linear.alpha = alpha = nn.Module()
        alpha.down = layer_factory("replicated", hidden, dim, bias=False, name=BRANCH + "alpha.down")
        alpha.up = layer_factory("column", dim, heads * dim, bias=False, name=BRANCH + "alpha.up")
        alpha.A_log = nn.Parameter(torch.zeros(heads, dtype=torch.bfloat16))
        layer_factory.shard(alpha.A_log, 0)
        linear.norm = nn.Module()
        linear.norm.weight = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))
        self.vdn.to_out_linear = layer_factory("row", heads * dim, hidden, bias=False, name="vdn.to_out_linear")

    def forward(self, hidden_states, q, k, v, *, rope, layout):
        self.calls.append((hidden_states, q, k, v, rope, layout))
        self.sentinel = torch.ones(len(hidden_states), self.options["config"]["hidden_size"], dtype=torch.bfloat16)
        return self.sentinel


def backend(name):
    return SimpleNamespace(
        get_name=lambda: name,
        supports_packed_mask_free=lambda: True,
        supports_prefix_kv_slicing=lambda: True,
        supports_attention_mask=lambda spec: True,
    )


VDN, FLASH = backend("VDNH3_ATTN"), backend("FLASH_ATTN")


@pytest.fixture
def sdk(monkeypatch):
    """A fake MindIE-SD, TP1 without sequence parallelism and plain torch vLLM layers."""
    flash_attn = ModuleType("mindiesd.layers.flash_attn")
    monkeypatch.setattr(flash_attn, "vdn_attention", SDKLayer, raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd", ModuleType("mindiesd"))
    monkeypatch.setitem(sys.modules, "mindiesd.layers", ModuleType("mindiesd.layers"))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", flash_attn)
    monkeypatch.setitem(sys.modules, ADAPTER, sys.modules.get(ADAPTER))
    sys.modules.pop(ADAPTER, None)
    parent = sys.modules[transformer.__package__]
    monkeypatch.setattr(parent, "vdn_mindiesd", getattr(parent, "vdn_mindiesd", None), raising=False)
    if "vdn_mindiesd" not in vars(parent) or vars(parent)["vdn_mindiesd"] is None:
        del parent.vdn_mindiesd
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(vdnh3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vdnh3, "_column", Linear)
    monkeypatch.setattr(vdnh3, "_replicated", lambda i, o, *, prefix: Linear(i, o, prefix=prefix))
    monkeypatch.setattr(vdnh3, "RowParallelLinear", Linear)
    Linear.built.clear()
    module = importlib.import_module(ADAPTER)
    for name in ("_column", "_replicated", "RowParallelLinear"):
        monkeypatch.setattr(module, name, getattr(vdnh3, name))
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_tp_group", lambda: pytest.fail("TP1 passes no TP group"))
    monkeypatch.setattr(module, "get_sp_group", lambda: pytest.fail("no sequence parallelism"))
    return module


def resolve(linear, checkpoint=True, *, spec=None, **additional):
    config = {"minimax_h3_vdn_mindiesd": linear, **additional} if linear is not None else dict(additional)
    od_config = SimpleNamespace(
        additional_config=config,
        diffusion_attention_config=None if spec is None else SimpleNamespace(resolve_with_source=lambda *_: (spec, "")),
    )
    arch = SimpleNamespace(
        hidden_size=HIDDEN, num_attention_heads=HEADS, attention_head_dim=DIM, qk_norm_eps=1e-5, rope_inv_freq_len=1
    )
    return vdnh3.resolve_vdn_mindiesd(
        od_config,
        SimpleNamespace(config=vdnh3.VDNConfig(0, 1, "none", True, False, "alpha", ())) if checkpoint else None,
        lambda: arch,
    )


def old_layer(spec=None):
    """The ``MiniMaxH3Attention`` state the SDK layer reads, without building the in-tree hybrid."""
    old = blocks.MiniMaxH3Attention.__new__(blocks.MiniMaxH3Attention)
    nn.Module.__init__(old)
    old._prefix = "blocks.0.attn"
    old._gate_quant_config = None
    old.qkv_proj = Linear(HIDDEN, 3 * HEADS * DIM, prefix="blocks.0.attn.qkv_proj")
    old.q_norm = nn.RMSNorm(DIM, eps=1e-5)
    old.k_norm = nn.RMSNorm(DIM, eps=1e-5)
    old.out_proj = Linear(HEADS * DIM, HIDDEN, prefix="blocks.0.attn.out_proj")
    old.attention = SimpleNamespace(
        attn_backend=VDN,
        checks=[blocks._candidate_excludes_packed_padding],
        effective_attention=lambda: (None, VDN, spec),
        skip_sequence_parallel=False,
    )
    old.attention.add_schedule_candidate_check = old.attention.checks.append
    old.attention.remove_schedule_candidate_check = old.attention.checks.remove
    old.attention.add_schedule_candidate_check(old._sla_candidate_check)
    old.attention.checks.append(old._vsa_candidate_needs_gate)
    return old


def install(runtime, old=None):
    old = old or old_layer()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=old)])
    model.named_parameters = lambda: model.blocks[0].attn.named_parameters()
    model._mark_missing_params_required = transformer.MiniMaxH3DiTModel._mark_missing_params_required.__get__(model)
    transformer.MiniMaxH3DiTModel.enable_vdn(model, None, sdk=runtime)
    return model.blocks[0].attn


def packed(window, **overrides):
    return (
        dict(
            rope_table=torch.zeros(ROWS, 6, dtype=torch.bfloat16),
            cu_seqlens=torch.tensor([0, ROWS]),
            max_seqlen=window.used,
            packed_total=ROWS,
            vdn_window=window,
        )
        | overrides
    )


@pytest.fixture
def window():
    return VDNLayout(ROWS, 3, 8, 2, 2, 4, 2, 1, "both")


def test_unset_switch_keeps_the_in_tree_path_off_ascend(monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setitem(sys.modules, ADAPTER, None)
    assert resolve(None) is None and resolve(None, **OFFLOAD) is None


def test_npu_uses_sd_decisions_without_an_explicit_switch(sdk, monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    assert resolve(None, checkpoint=False) is None
    runtime = resolve(None)
    options = install(runtime).options
    assert not options["streaming"]
    assert options["linear_backend"] is None and options["window_backend"] is None


def test_backend_errors_are_not_silently_downgraded(sdk):
    with pytest.raises(ValueError, match="rejected by SD"):
        install(resolve("unknown"))


def test_explicit_sdk_requires_checkpoint():
    with pytest.raises(ValueError, match="requires a VDN-H3 checkpoint"):
        resolve("torch", checkpoint=False)


def test_missing_sdk_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    with pytest.raises(ImportError, match="minimax_h3_vdn_mindiesd='torch'.*MindIE-SD"):
        resolve("torch")


def test_fla_npu_accepts_weight_streaming_on_ascend(sdk, monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    options = install(resolve("fla_npu", **OFFLOAD)).options
    assert options["streaming"] and options["linear_backend"] == "fla_npu"


def test_runtime_maps_the_checkpoint_and_window_options(sdk):
    spec = SimpleNamespace(vdn_npu_provider="laser")
    runtime = resolve("torch", spec=spec)
    assert runtime["linear_backend"] == "torch"
    assert runtime["window_backend"] == "laser"
    assert runtime["parallel"] is None
    assert runtime["config"]["rotary_dim"] == 6
    assert runtime["config"]["num_heads"] == HEADS


def test_installation_requires_the_vdnh3_backend(sdk):
    old = old_layer()
    old.attention.attn_backend = FLASH
    with pytest.raises(ValueError, match="VDNH3_ATTN"):
        install(resolve("torch"), old)
    assert old._sla_candidate_check in old.attention.checks


def test_standard_qk_norm_exposes_its_actual_epsilon(sdk):
    old = old_layer()
    old.q_norm = blocks._norm(DIM, eps=1e-3)
    layer = install(resolve("torch"), old)
    assert layer.q_norm is old.q_norm and layer.rms_norm_eps(layer.q_norm) == 1e-3


def test_install_keeps_names_factories_and_schedule_checks(sdk):
    old = old_layer()
    previous = weakref.ref(old)
    layer = install(resolve("torch"), old)
    del old
    assert previous() is None
    legacy = vdnh3.VDNH3HybridAttention(
        HIDDEN, HEADS, DIM, vdnh3.VDNConfig(0, 1, "both", True, False, "alpha", ()), prefix="x"
    )
    names = dict(layer.named_parameters())
    assert {name for name in names if name.startswith("vdn.")} <= {
        "vdn." + name for name, _ in legacy.named_parameters()
    }
    built = dict(Linear.built)
    assert built["blocks.0.attn.vdn.to_out_linear"].bias is None
    assert built["blocks.0.attn.vdn.to_out_linear"].options["input_is_parallel"] is True
    assert built["blocks.0.attn.vdn.to_out_linear"].options["quant_config"] is None
    assert built["blocks.0.attn.vdn.linear_attention.alpha.up"].bias is None
    assert built["blocks.0.attn.vdn.softmax_gate.up"].bias is not None
    assert "quant_config" not in built["blocks.0.attn.vdn.linear_attention.alpha.down"].options
    assert (layer.qkv_proj.prefix, layer.out_proj.prefix) == (
        "blocks.0.attn.qkv_proj",
        "blocks.0.attn.out_proj",
    )
    assert layer.vdn.linear_attention.alpha.A_log.weight_loader is not None
    assert not hasattr(layer.vdn.linear_attention.norm.weight, "weight_loader")
    assert isinstance(layer, blocks.MiniMaxH3AttentionBase)
    checks = layer.attention.checks
    assert all(check(SimpleNamespace(backend_cls=VDN, spec=None)) is None for check in checks)
    assert any("VDNH3_ATTN" in (check(SimpleNamespace(backend_cls=FLASH)) or "") for check in checks)
    assert all(param.missing_param_init == "error" for param in layer.vdn.linear_attention.alpha.parameters())


def test_forward_projects_once_and_returns_the_sdk_tensor(sdk, window):
    layer = install(resolve("torch"))
    x = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    outputs = []
    layer.qkv_proj.register_forward_hook(lambda _, inputs, result: outputs.append(result[0]))
    assert layer(x, **packed(window)) is layer.sentinel
    [(hidden, q, k, v, rope, layout)] = layer.calls
    [qkv] = outputs
    assert hidden is x and rope.shape == (ROWS, 6)
    for raw, index in zip((q, k, v), range(3), strict=True):
        want = qkv[:, index * HEADS * DIM : (index + 1) * HEADS * DIM].view(ROWS, HEADS, DIM)
        assert raw.data_ptr() == want.data_ptr() and raw.shape == want.shape
    assert layout == {"used": ROWS, "text_len": 3, "video_start": 8, "grid": (2, 2, 4)}
    assert layer.options["laser_input_scale"] == blocks.MINIMAX_H3_LASER_INPUT_SCALE
    assert layer.options["window_backend"] is None


def test_forward_reads_the_replaced_projections(sdk, window):
    layer = install(resolve("torch"))

    layer.qkv_proj = nn.Linear(HIDDEN, 3 * HEADS * DIM, bias=False, dtype=torch.bfloat16)
    x = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    assert layer(x, **packed(window)) is layer.sentinel
    assert [tuple(tensor.shape) for tensor in layer.calls[0][1:4]] == [(ROWS, HEADS, DIM)] * 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_requests": 2},
        {"vdn_window": None},
        {"max_seqlen": ROWS - 1},
        {"packed_total": ROWS + 8},
        {"packed_total": ROWS - 8},
        {"reference_kv_compact": True},
        {"reference_kv_state": object()},
        {"reference_isolation": object()},
    ],
)
def test_forward_rejects_unsupported_requests(sdk, window, overrides):
    layer = install(resolve("torch"))
    with pytest.raises(ValueError, match="one complete VDN window"):
        layer(torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16), **packed(window, **overrides))
    assert layer.calls == []


def test_forward_rejects_another_scheduled_window(sdk, window):
    layer = install(resolve("torch"), old_layer(spec=SimpleNamespace(vdn_npu_provider="laser")))
    with pytest.raises(ValueError, match="configured VDNH3_ATTN window"):
        layer(torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16), **packed(window))
    assert layer.calls == []


@pytest.mark.parametrize("provider", ["flash_attn", "auto"])
def test_schedule_check_rejects_another_window_at_startup(sdk, provider):
    scheduled = SimpleNamespace(vdn_npu_provider=provider)
    configured = SimpleNamespace(vdn_npu_provider="laser")
    layer = install(resolve("torch", spec=configured), old_layer(spec=configured))
    check = layer.attention.checks[-1]
    assert check(SimpleNamespace(backend_cls=VDN, spec=configured)) is None
    assert "configured VDNH3_ATTN window" in check(SimpleNamespace(backend_cls=VDN, spec=scheduled))


def test_sequence_parallel_group_is_passed_to_the_sdk(sdk, window, monkeypatch):
    group = object()
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 8)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    runtime = resolve("fla_npu")
    assert runtime["parallel"] == {"tp_group": None, "ulysses_group": group}
    layer = install(runtime)
    assert layer.attention.skip_sequence_parallel
    x = torch.zeros(ROWS // 8, HIDDEN, dtype=torch.bfloat16)
    assert layer(x, **packed(window)) is layer.sentinel
    with pytest.raises(ValueError, match="one complete VDN window"):
        layer(x, **packed(window, packed_total=ROWS * 2))
