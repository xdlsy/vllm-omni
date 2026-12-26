# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 VDN delegated to MindIE-SD's ``vdn_attention`` layer."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as transformer
from vllm_omni.diffusion.models.minimax_h3 import vdnh3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HEADS, DIM, HIDDEN, ROWS = 8, 4, 32, 24
OFFLOAD = {
    "minimax_h3_ascend_vdn_offload": {"fused_weights_dir": Path.cwd() / "f", "w8a8_weights_dir": Path.cwd() / "w"}
}
BRANCH = "vdn.linear_attention."


class Linear(nn.Linear):
    """One rank of a vLLM linear: built with a prefix and returning ``(output, bias)``."""

    built: dict = {}

    def __init__(self, in_features, out_features, *, bias=False, prefix="", **options):
        super().__init__(in_features, out_features, bias=bias, dtype=torch.bfloat16)
        self.prefix = prefix
        self.options = options
        Linear.built[prefix] = self

    def forward(self, x):
        return super().forward(x), None


class Options(dict):
    @property
    def window_backend(self):
        return self["window_backend"] or "flash_attn"


class SDKLayer(nn.Module):
    """Stand-in for ``mindiesd.layers.flash_attn.vdn_attention``."""

    def __init__(self, config, layer_factory, q_norm, k_norm, out_proj, **options):
        super().__init__()
        heads, dim, hidden = (config[key] for key in ("num_heads", "head_dim", "hidden_size"))
        self.local_heads, self.head_dim = heads, dim
        parallel = options["parallel"]
        self.sp_size = 8 if parallel and parallel["ulysses_group"] else 1
        if options["linear_backend"] == "unknown":
            raise ValueError("rejected by SD")
        self.options = Options(config=config, **options)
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

    def prepare_frame_stats(self, hidden_states, *, layout):
        return hidden_states, layout

    def forward(self, hidden_states, q, k, v, *, rope, layout, frame_stats=None):
        if self.sp_size > 1:
            assert frame_stats[0] is hidden_states and frame_stats[1] is layout
        else:
            assert frame_stats is None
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
    from vllm import distributed
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.distributed import parallel_state

    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(vdnh3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vdnh3, "_column", Linear)
    monkeypatch.setattr(vdnh3, "_replicated", lambda i, o, *, prefix: Linear(i, o, prefix=prefix))
    monkeypatch.setattr(vdnh3, "RowParallelLinear", Linear)
    Linear.built.clear()
    monkeypatch.setattr(linear, "RowParallelLinear", Linear)
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: pytest.fail("TP1 passes no TP group"))
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: pytest.fail("no sequence parallelism"))
    return parallel_state


def resolve(linear, checkpoint=True, *, spec=None, eps=1e-5, **additional):
    config = {"minimax_h3_vdn_mindiesd": linear, **additional} if linear is not None else dict(additional)
    od_config = SimpleNamespace(
        additional_config=config,
        diffusion_attention_config=None if spec is None else SimpleNamespace(resolve_with_source=lambda *_: (spec, "")),
    )
    arch = SimpleNamespace(
        hidden_size=HIDDEN, num_attention_heads=HEADS, attention_head_dim=DIM, qk_norm_eps=eps, rope_inv_freq_len=1
    )
    return vdnh3.resolve_vdn_attention(
        od_config,
        SimpleNamespace(config=vdnh3.VDNConfig(0, 1, "none", True, False, "alpha", ())) if checkpoint else None,
        lambda: arch,
    )


def install(attention_cls, spec=None, *, backend=VDN, eps=1e-5):
    arch = SimpleNamespace(
        hidden_size=HIDDEN,
        attention_head_dim=DIM,
        num_attention_heads=HEADS,
        norm_eps=1e-5,
        qk_norm_eps=eps,
        adaln_out_features=18 * HIDDEN,
    )
    checks = []

    def attention(**kwargs):
        return SimpleNamespace(
            attn_backend=backend,
            effective_attention=lambda: (None, backend, spec),
            checks=checks,
            add_schedule_candidate_check=checks.append,
            skip_sequence_parallel=kwargs["skip_sequence_parallel"],
        )

    def qkv(**kwargs):
        return Linear(kwargs.pop("hidden_size"), 3 * HEADS * DIM, **kwargs)

    with (
        patch("vllm_omni.diffusion.attention.layer.build_attention", attention),
        patch.object(blocks, "QKVParallelLinear", qkv),
        patch.object(blocks, "MiniMaxH3MLP", return_value=nn.Identity()),
        patch.object(blocks, "MiniMaxH3AdalnProj", return_value=nn.Identity()),
        patch.object(blocks.MiniMaxH3Attention, "__init__", side_effect=AssertionError("native layer constructed")),
    ):
        block = blocks.MiniMaxH3DiTBlock(
            arch, None, prefix="blocks.0", layer_index=0, attention_cls=attention_cls
        )
    transformer.MiniMaxH3DiTModel._mark_missing_params_required(block)
    return block.attn


def packed(window, **overrides):
    return dict(
        rope_table=torch.zeros(ROWS, 6, dtype=torch.bfloat16),
        cu_seqlens=torch.tensor([0, ROWS]),
        max_seqlen=window.used,
        packed_total=ROWS,
        vdn_window=window,
    ) | overrides


@pytest.fixture
def window():
    return VDNLayout(ROWS, 3, 8, 2, 2, 4, 2, 1, "both")


def test_unset_switch_keeps_the_in_tree_path_off_ascend(monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    assert resolve(None) is None and resolve(None, **OFFLOAD) is None


def test_npu_uses_sd_decisions_without_an_explicit_switch(sdk, monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    assert resolve(None, checkpoint=False) is None
    options = install(resolve(None)).options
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
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", None)
    from vllm_omni.diffusion.models.minimax_h3.npu import vdn_npu

    eye = torch.eye(2)
    torch.testing.assert_close(vdn_npu.newton_schulz_inverse(eye), eye)
    with pytest.raises(ImportError, match="minimax_h3_vdn_mindiesd='torch'.*MindIE-SD"):
        resolve("torch")


def test_fla_npu_accepts_weight_streaming_on_ascend(sdk, monkeypatch):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    options = install(resolve("fla_npu", **OFFLOAD)).options
    assert options["streaming"] and options["linear_backend"] == "fla_npu"


def test_runtime_maps_the_checkpoint_and_window_options(sdk):
    spec = SimpleNamespace(vdn_npu_provider="laser")
    runtime = install(resolve("torch", spec=spec), spec).options
    assert runtime["linear_backend"] == "torch"
    assert runtime["window_backend"] == "laser"
    assert runtime["parallel"] is None
    assert runtime["config"]["rotary_dim"] == 6
    assert runtime["config"]["num_heads"] == HEADS


def test_installation_requires_the_vdnh3_backend(sdk):
    with pytest.raises(ValueError, match="VDNH3_ATTN"):
        install(resolve("torch"), backend=FLASH)


def test_standard_qk_norm_exposes_its_actual_epsilon(sdk):
    layer = install(resolve("torch", eps=1e-3), eps=1e-3)
    assert layer.rms_norm_eps(layer.q_norm) == 1e-3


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


@pytest.mark.parametrize("pipeline", [False, True])
def test_sp8_forward_dispatches_resident_w8a8_qkv(sdk, window, monkeypatch, pipeline):
    from vllm_omni.diffusion.models.minimax_h3.npu.vdn_quantization import AscendW8A8Projection

    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 8)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=object()))
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    layer = install(resolve("fla_npu", **OFFLOAD))
    width = HEADS * DIM
    projection = AscendW8A8Projection(nn.Linear(HIDDEN, 3 * width, bias=False, device="meta"))
    layer.qkv_proj = projection
    weight = torch.arange(HIDDEN * 3 * width).reshape(HIDDEN, -1).remainder(11).to(torch.int8)
    weight._vdn_prepared_nz = True
    if pipeline:
        weight._vdn_qkv_parts = tuple(part.contiguous() for part in weight.chunk(3, dim=1))
    projection.w8_weight = weight
    projection.w8_scale = torch.arange(1, 3 * width + 1, dtype=torch.float32)
    x = torch.arange(ROWS // 8 * HIDDEN, dtype=torch.bfloat16).view(-1, HIDDEN)
    inputs = packed(window)
    calls = []

    def multiply(values, matrix, scale, *, pertoken_scale, output_dtype):
        calls.append(matrix.shape)
        return (values.float().mm(matrix.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

    def split_forward(self, hidden_states, project_one, *, rope, layout):
        assert pipeline
        self.calls.append((hidden_states, *(project_one(i) for i in range(3)), rope, layout))
        return hidden_states

    npu = SimpleNamespace(npu_dynamic_quant=lambda t: (t.to(torch.int8), torch.ones(len(t))), npu_quant_matmul=multiply)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(SDKLayer, "forward_qkv_pipeline", split_forward, raising=False)
    if pipeline:
        monkeypatch.setattr(layer, "prepare_frame_stats", lambda *a, **kw: pytest.fail("packed path"))
    result = layer(x, **inputs)
    assert result is (x if pipeline else layer.sentinel)
    assert calls == ([(HIDDEN, width)] * 3 if pipeline else [(HIDDEN, 3 * width)])
    [(hidden, q, k, v, rope, layout)] = layer.calls
    assert hidden is x and rope is inputs["rope_table"]
    assert layout == {"used": ROWS, "text_len": 3, "video_start": 8, "grid": (2, 2, 4)}
    assert all(part.shape == (ROWS // 8, HEADS, DIM) for part in (q, k, v))
    expected = (x.float().mm(weight.float()) * projection.w8_scale).to(x.dtype)
    assert torch.equal(torch.stack((q, k, v), dim=1).flatten(1), expected)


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
    layer = install(resolve("torch"), SimpleNamespace(vdn_npu_provider="laser"))
    with pytest.raises(ValueError, match="configured VDNH3_ATTN window"):
        layer(torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16), **packed(window))
    assert layer.calls == []


@pytest.mark.parametrize("provider", ["flash_attn", "auto"])
def test_schedule_check_rejects_another_window_at_startup(sdk, provider):
    scheduled = SimpleNamespace(vdn_npu_provider=provider)
    configured = SimpleNamespace(vdn_npu_provider="laser")
    layer = install(resolve("torch", spec=configured), configured)
    checks = layer.attention.checks
    assert all(check(SimpleNamespace(backend_cls=VDN, spec=configured)) is None for check in checks)
    candidate = SimpleNamespace(backend_cls=VDN, spec=scheduled)
    assert any("configured VDNH3_ATTN window" in (check(candidate) or "") for check in checks)


@pytest.mark.parametrize("provider", [None, "laser"])
def test_sequence_parallel_group_is_passed_to_the_sdk(sdk, window, monkeypatch, provider):
    group = object()
    window_group = object() if provider else None
    monkeypatch.setattr(sdk, "get_sp_window_return_group", lambda: window_group)
    monkeypatch.setattr(sdk, "get_sequence_parallel_world_size", lambda: 8)
    monkeypatch.setattr(sdk, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    spec = SimpleNamespace(vdn_npu_provider=provider)
    layer = install(resolve("fla_npu", spec=spec, **OFFLOAD), spec)
    expected = {"tp_group": None, "ulysses_group": group}
    if window_group is not None:
        expected["window_return_group"] = window_group
    assert layer.options["parallel"] == expected
    assert layer.options["window_backend"] == provider
    assert layer.attention.skip_sequence_parallel
    x = torch.zeros(ROWS // 8, HIDDEN, dtype=torch.bfloat16)
    assert layer(x, **packed(window)) is layer.sentinel
    with pytest.raises(ValueError, match="one complete VDN window"):
        layer(x, **packed(window, packed_total=ROWS * 2))

def test_runtime_keeps_projection_flags_out_of_sdk(sdk):
    runtime = dict(weight_nz=True, qbmm_swiglu=True, fused_linear_output=True, linear_output_rounding="bf16")
    layer = install(resolve("torch", minimax_h3_vdn_runtime=runtime))
    assert layer.vdn_runtime.weight_nz and layer.vdn_runtime.qbmm_swiglu
    assert "weight_nz" not in layer.options and "qbmm_swiglu" not in layer.options
    assert layer.options["fused_linear_output"] and layer.options["linear_output_rounding"] == "bf16"
    with pytest.raises(ValueError, match="weight_nz"):
        resolve("torch", minimax_h3_vdn_runtime={"weight_nz": "false"})


def test_vdn_layout_requires_sdk_support(sdk, monkeypatch):
    assert "kv_layout" not in install(resolve("torch")).options
    assert "bsa_sparsity" not in install(resolve("torch")).options
    runtime = {"kv_layout": "paged", "bsa_sparsity": 0.5}
    with pytest.raises(ValueError, match="delegation"):
        resolve(None, minimax_h3_vdn_runtime=runtime)
    with pytest.raises(ValueError, match="does not support"):
        resolve("torch", minimax_h3_vdn_runtime=runtime)
    monkeypatch.setattr(SDKLayer, "supported_kv_layouts", {"contiguous", "paged"}, raising=False)
    layer = install(resolve("torch", minimax_h3_vdn_runtime=runtime))
    assert layer.options["kv_layout"] == "paged"
    assert layer.options["bsa_sparsity"] == 0.5
    with pytest.raises(ValueError, match="bsa_sparsity"):
        resolve("torch", minimax_h3_vdn_runtime={"bsa_sparsity": 0.5})
    with pytest.raises(ValueError, match="kv_layout"):
        resolve("torch", minimax_h3_vdn_runtime={"kv_layout": "invalid"})


@pytest.mark.parametrize("runtime", [{"bsa_sparsity": 0.5}, {"kv_layout": "invalid"}, {"kv_layout": "paged"}])
def test_native_path_validates_window_options(sdk, runtime):
    with pytest.raises(ValueError, match="kv_layout"):
        resolve(None, minimax_h3_vdn_runtime=runtime)
