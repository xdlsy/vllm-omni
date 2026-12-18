# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 VDN delegated to MindIE-SD's ``VDNAttention`` layer."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.layers import custom_op
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as transformer
from vllm_omni.diffusion.models.minimax_h3 import vdnh3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HEADS, DIM, HIDDEN, ROWS = 2, 4, 8, 20
ADAPTER = "vllm_omni.diffusion.models.minimax_h3.vdn_mindiesd"
OFFLOAD = {"minimax_h3_ascend_vdn_offload": {"fused_weights_dir": "/f", "w8a8_weights_dir": "/w"}}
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


class SDKLayer(nn.Module):
    """Stand-in for ``mindiesd.layers.flash_attn.VDNAttention``."""

    window_capabilities = frozenset({"explicit_layout", "paged_adapter"})

    def __init__(
        self,
        config,
        window_backend,
        linear_backend,
        sparsity,
        laser_input_scale,
        dynamic_video,
        parallel,
        layer_factory,
        q_norm,
        k_norm,
        out_proj,
        **window_kwargs,
    ):
        super().__init__()
        self.window_kwargs = window_kwargs
        heads, dim, hidden = (config[key] for key in ("num_heads", "head_dim", "hidden_size"))
        self.options = dict(
            config=config,
            window_backend=window_backend,
            linear_backend=linear_backend,
            sparsity=sparsity,
            laser_input_scale=laser_input_scale,
            dynamic_video=dynamic_video,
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


VDN, FLASH, VSA = (backend(name) for name in ("VDNH3_ATTN", "FLASH_ATTN", "FASTVIDEO_VSA"))


@pytest.fixture
def sdk(monkeypatch):
    """A fake MindIE-SD, TP1 without sequence parallelism and plain torch vLLM layers."""
    flash_attn = ModuleType("mindiesd.layers.flash_attn")
    monkeypatch.setattr(flash_attn, "VDNAttention", SDKLayer, raising=False)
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


def resolve(linear, checkpoint=True, *, dynamic_video=False, spec=None, **additional):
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
        dynamic_video=dynamic_video,
    )


def old_layer(spec=None):
    """The ``MiniMaxH3Attention`` state the SDK layer reads, without building the in-tree hybrid."""
    old = SimpleNamespace(
        num_heads=HEADS,
        head_dim=DIM,
        _prefix="blocks.0.attn",
        _gate_quant_config=None,
        to_gate_compress=None,
        _vsa_candidate_needs_gate=None,
        qkv_proj=Linear(HIDDEN, 3 * HEADS * DIM, prefix="blocks.0.attn.qkv_proj"),
        q_norm=nn.RMSNorm(DIM, eps=1e-5),
        k_norm=nn.RMSNorm(DIM, eps=1e-5),
        out_proj=Linear(HEADS * DIM, HIDDEN, prefix="blocks.0.attn.out_proj"),
    )
    old.attention = SimpleNamespace(
        attn_backend=VDN,
        _schedule_candidate_checks=[blocks._candidate_excludes_packed_padding],
        effective_attention=lambda: (None, VDN, spec),
        skip_sequence_parallel=False,
    )
    old.attention.add_schedule_candidate_check = old.attention._schedule_candidate_checks.append
    old._vsa_candidate_needs_gate = blocks.MiniMaxH3Attention._vsa_candidate_needs_gate.__get__(old)
    old.attention._schedule_candidate_checks.append(old._vsa_candidate_needs_gate)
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
    return VDNLayout(ROWS, 3, 4, 2, 2, 4, 2, 1, "both")


def test_unset_switch_keeps_the_in_tree_path(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setitem(sys.modules, ADAPTER, None)
    assert resolve(None) is None and resolve(None, **OFFLOAD) is None


@pytest.mark.parametrize("value", ["cuda", True, 1])
def test_switch_rejects_unknown_values(value):
    with pytest.raises(ValueError, match="minimax_h3_vdn_mindiesd must be one of"):
        resolve(value)


@pytest.mark.parametrize(
    ("linear", "checkpoint", "dynamic", "additional", "error"),
    [
        ("torch", False, False, {}, "requires a VDN-H3 checkpoint"),
        ("torch", True, True, {}, "need minimax_h3_vdn_mindiesd='fla_npu'"),
        ("torch", True, False, OFFLOAD, "weight streaming need minimax_h3_vdn_mindiesd='fla_npu'"),
        ("fla_npu", True, False, {}, "requires an Ascend NPU"),
    ],
)
def test_switch_rejects_unsupported_combinations(monkeypatch, linear, checkpoint, dynamic, additional, error):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    with pytest.raises(ValueError, match=error):
        resolve(linear, checkpoint, dynamic_video=dynamic, **additional)


def test_missing_sdk_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    with pytest.raises(ImportError, match="minimax_h3_vdn_mindiesd='torch'.*MindIE-SD"):
        resolve("torch")


def test_fla_npu_accepts_dynamic_video_and_weight_streaming_on_ascend(sdk, monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    assert resolve("fla_npu", dynamic_video=True, **OFFLOAD) is not None


def test_runtime_maps_the_checkpoint_and_window_options(sdk):
    spec = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_npu_sparsity=0.5)
    runtime = resolve("torch", spec=spec)
    assert runtime.linear_backend == "torch" and runtime.window == ("eagle_bsa", 0.5, "contiguous", "flash_attn")
    assert runtime.parallel is None and runtime.sp_size == 1 and not runtime.dynamic_video
    assert runtime.config == dict(
        hidden_size=HIDDEN,
        num_heads=HEADS,
        head_dim=DIM,
        qk_norm_eps=1e-5,
        rotary_dim=6,
        scale=DIM**-0.5,
        chunk=0,
        radius=1,
        anchor_frames="none",
        bridge="alpha",
        enable_text_state=False,
        short_conv=(),
        enable_softmax_gate=True,
    )
    assert (sdk.window_options(None), sdk.window_options(SimpleNamespace(vdn_npu_provider="laser"))) == (
        ("flash_attn", 0.0, "contiguous", "flash_attn"),
        ("laser", 0.0, "contiguous", "flash_attn"),
    )


def test_paged_requires_sdk_and_ulysses(sdk):
    spec = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_kv_layout="paged")
    with pytest.raises(ValueError, match="minimax_h3_vdn_mindiesd"):
        resolve(None, spec=spec)
    with pytest.raises(ValueError, match="Ulysses"):
        resolve("torch", spec=spec)
    candidate = SimpleNamespace(backend_cls=VDN, spec=spec)
    assert "MindIE-SD" in blocks._vdn_requires_vdnh3_candidate(candidate)


@pytest.mark.parametrize("dense", [None, "laser"])
def test_paged_options_reach_sdk_and_are_part_of_schedule(sdk, monkeypatch, dense):
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=object()))
    monkeypatch.setattr(sdk, "get_sp_window_return_group", lambda: None)
    spec = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_kv_layout="paged", vdn_dense_backend=dense)
    layer = install(resolve("torch", spec=spec), old_layer(spec))
    assert layer.window_kwargs == {"kv_layout": "paged", "dense_backend": dense or "flash_attn"}
    check = layer._check_vdn_candidate
    assert check(SimpleNamespace(backend_cls=VDN, spec=spec)) is None
    for layout, backend in [("contiguous", None), ("paged", "flash_attn" if dense else "laser")]:
        changed = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_kv_layout=layout, vdn_dense_backend=backend)
        assert "configured VDNH3_ATTN window" in check(SimpleNamespace(backend_cls=VDN, spec=changed))


def test_legacy_paging_is_frozen_and_explicit_layout_wins(sdk, monkeypatch):
    monkeypatch.delenv("VDN_G3_PAGED", raising=False)
    spec = SimpleNamespace(vdn_npu_provider="eagle_bsa")
    layer = install(resolve("torch", spec=spec), old_layer(spec))
    assert layer.window_kwargs == {"kv_layout": "contiguous", "dense_backend": "flash_attn"}
    with monkeypatch.context() as legacy:
        legacy.delattr(SDKLayer, "window_capabilities")
        assert install(resolve("torch", spec=spec), old_layer(spec)).window_kwargs == {}
    monkeypatch.setenv("VDN_G3_PAGED", "1")
    monkeypatch.setenv("VDN_G3_DENSE_LASER", "1")
    contiguous = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_kv_layout="contiguous")
    layer = install(resolve("torch", spec=contiguous), old_layer(contiguous))
    assert layer.window_kwargs == {"kv_layout": "contiguous", "dense_backend": "flash_attn"}
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=object()))
    monkeypatch.setattr(sdk, "get_sp_window_return_group", lambda: None)
    layer = install(resolve("torch", spec=spec), old_layer(spec))
    monkeypatch.delenv("VDN_G3_PAGED")
    assert layer.window_kwargs == {"kv_layout": "paged", "dense_backend": "laser"}
    assert layer._check_vdn_candidate(SimpleNamespace(backend_cls=VDN, spec=spec)) is None


def test_installation_requires_the_vdnh3_backend(sdk):
    old = old_layer()
    old.attention.attn_backend = FLASH
    with pytest.raises(ValueError, match="VDNH3_ATTN"):
        install(resolve("torch"), old)
    assert old.attention._schedule_candidate_checks[-1].__self__ is old


def test_install_keeps_names_factories_and_schedule_checks(sdk):
    layer = install(resolve("torch"))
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
    assert blocks._is_attention_layer(layer) and not hasattr(layer, "_run_packed_attention")

    checks = layer.attention._schedule_candidate_checks
    assert checks[0] is blocks._candidate_excludes_packed_padding
    assert checks[1] == layer._vsa_candidate_needs_gate and checks[1].__self__ is layer
    assert checks[2] == layer._check_vdn_candidate
    assert all(check(SimpleNamespace(backend_cls=VDN, spec=None)) is None for check in checks)
    assert "VSA compression gate" in checks[1](SimpleNamespace(backend_cls=VSA))
    assert "VDNH3_ATTN" in checks[2](SimpleNamespace(backend_cls=FLASH))
    assert all(param.missing_param_init == "error" for param in layer.vdn.linear_attention.alpha.parameters())


def test_forward_projects_once_and_returns_the_sdk_tensor(sdk, window):
    layer = install(resolve("torch"))
    with torch.no_grad():
        layer.qkv_proj.weight.normal_()
    x = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    inputs = []
    outputs = []

    def project(value):
        inputs.append(value)
        outputs.append(F.linear(value, layer.qkv_proj.weight))
        return outputs[0]

    layer.qkv_proj.forward = project

    out = layer(x, **packed(window))

    assert out is layer.sentinel and inputs == [x] and len(layer.calls) == 1
    [(hidden, q, k, v, rope, layout)] = layer.calls
    qkv = outputs[0]
    assert hidden is x and rope.shape == (ROWS, 6)
    for raw, index in zip((q, k, v), range(3), strict=True):
        want = qkv[:, index * HEADS * DIM : (index + 1) * HEADS * DIM].view(ROWS, HEADS, DIM)
        assert raw.data_ptr() == want.data_ptr() and raw.shape == want.shape
    assert layout == {"used": ROWS, "text_len": 3, "video_start": 4, "grid": (2, 2, 4)}
    assert layer.options["laser_input_scale"] == blocks.MINIMAX_H3_LASER_INPUT_SCALE
    assert layer.options["window_backend"] == "flash_attn"


def test_h3_window_fusion_admits_only_standard_npu_norm_dispatch(sdk, window, monkeypatch):
    class QKV(Linear):
        def __init__(self, *, hidden_size, head_size, total_num_heads, total_num_kv_heads, **kwargs):
            super().__init__(hidden_size, 3 * total_num_heads * head_size, **kwargs)
            self.num_heads = total_num_heads
            self.num_kv_heads = total_num_kv_heads

    monkeypatch.setattr(blocks, "QKVParallelLinear", QKV)
    monkeypatch.setattr(blocks, "RowParallelLinear", Linear)
    monkeypatch.setattr(blocks, "RotaryEmbedding", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(blocks, "Attention", lambda **kwargs: old_layer().attention)
    monkeypatch.setattr(
        custom_op,
        "current_omni_platform",
        SimpleNamespace(is_rocm=lambda: False, is_cuda=lambda: False, is_npu=lambda: True),
    )
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=object()))
    monkeypatch.setattr(sdk, "get_sp_window_return_group", lambda: None)
    monkeypatch.setattr(SDKLayer, "_window_rms_norms_are_standard", lambda self: False, raising=False)
    monkeypatch.setattr(SDKLayer, "forward", lambda self, *args, **kwargs: self._window_rms_norms_are_standard())
    arch = SimpleNamespace(
        hidden_size=HIDDEN, num_attention_heads=HEADS, attention_head_dim=DIM, qk_norm_eps=1e-5, rope_inv_freq_len=1
    )
    old = blocks.MiniMaxH3Attention(arch, None, prefix="blocks.0.attn")
    old.attention._schedule_candidate_checks[-1] = old._vsa_candidate_needs_gate
    runtime = resolve("fla_npu", minimax_h3_vdn_runtime={"fused_window_qkv": True})
    layer = install(runtime, old)
    assert layer.options["parallel"]["fused_window_qkv"] is True
    layer.options = SimpleNamespace(qk_norm_eps=arch.qk_norm_eps)
    x = torch.zeros(ROWS // 2, HIDDEN, dtype=torch.bfloat16)

    assert type(layer.q_norm) is type(layer.k_norm) is RMSNorm
    assert layer.q_norm is old.q_norm and layer.k_norm is old.k_norm
    assert layer(x, **packed(window)) is True
    with monkeypatch.context() as state:
        state.setattr(layer.q_norm, "_forward_method", layer.q_norm.forward_native)
        assert layer(x, **packed(window)) is False
    with monkeypatch.context() as state:
        state.delattr(layer.q_norm, "_forward_method")
        assert layer(x, **packed(window)) is False
    with monkeypatch.context() as state:
        state.setattr(layer.k_norm, "forward", lambda value: value)
        assert layer(x, **packed(window)) is False
    with monkeypatch.context() as state:
        state.setattr(layer.k_norm, "variance_epsilon", 1e-4)
        assert layer(x, **packed(window)) is False
    layer.k_norm = nn.Identity()
    assert layer(x, **packed(window)) is False


def test_forward_reads_the_replaced_projections(sdk, window):
    layer = install(resolve("torch"))

    class Plain(nn.Module):
        """A projection replaced after construction that returns a plain tensor."""

        def forward(self, value):
            return torch.zeros(len(value), 3 * HEADS * DIM, dtype=value.dtype)

    layer.qkv_proj = Plain()
    layer.out_proj = Plain()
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


@pytest.mark.parametrize(
    "scheduled",
    [
        SimpleNamespace(vdn_npu_provider="laser"),
        SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_npu_sparsity=0.7),
    ],
)
def test_schedule_check_rejects_another_window_at_startup(sdk, scheduled):
    configured = SimpleNamespace(vdn_npu_provider="eagle_bsa", vdn_npu_sparsity=0.5)
    layer = install(resolve("torch", spec=configured), old_layer(spec=configured))
    check = layer.attention._schedule_candidate_checks[-1]
    assert check(SimpleNamespace(backend_cls=VDN, spec=configured)) is None
    assert "configured VDNH3_ATTN window" in check(SimpleNamespace(backend_cls=VDN, spec=scheduled))


@pytest.mark.parametrize("sp_size", [2, 4, 8])
def test_sequence_parallel_group_is_passed_to_the_sdk(sdk, monkeypatch, sp_size):
    group = object()
    monkeypatch.setitem(globals(), "HEADS", 8)
    monkeypatch.setitem(globals(), "HIDDEN", 8 * DIM)
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: sp_size)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    runtime = resolve("fla_npu", dynamic_video=True, **OFFLOAD)
    assert runtime.sp_size == sp_size and runtime.parallel == {"tp_group": None, "ulysses_group": group}
    layer = install(runtime)
    assert layer.attention.skip_sequence_parallel
    for frames, height, width in [(2, 2, 3), (3, 2, 4)]:
        used = 4 + frames * height * width + 3
        total = (used + sp_size - 1) // sp_size * sp_size
        window = VDNLayout(used, 3, 4, frames, height, width, 2, 1, "both")
        x = torch.zeros(total // sp_size, HIDDEN, dtype=torch.bfloat16)
        kwargs = packed(
            window,
            rope_table=torch.zeros(total, 6, dtype=torch.bfloat16),
            cu_seqlens=torch.tensor([0, total]),
            packed_total=total,
        )
        assert layer(x, **kwargs) is layer.sentinel
        assert [tuple(t.shape) for t in layer.calls[-1][1:4]] == [(total // sp_size, HEADS, DIM)] * 3
        assert layer.calls[-1][-1]["grid"] == (frames, height, width)
        with pytest.raises(ValueError, match="one complete VDN window"):
            layer(x, **(kwargs | {"packed_total": total + sp_size}))
