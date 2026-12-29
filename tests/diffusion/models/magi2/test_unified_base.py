# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The released MAGI-2 checkpoint under unified host weight management."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.models.magi2.test_magi2_model import _checkpoint_dir, _inputs, _is_expert_bank, _oracle
from tests.diffusion.models.magi2.test_magi2_pipeline import _checkpoint_tree, _TopologyStub
from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.diffusion.weight_management.offload.test_planner import plan
from vllm_omni.diffusion.models.magi2 import ear_vae, modeling, pipeline
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.unified_build import declare_base_components
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.hooks import install_hooks
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.policy import cached_policy, parse_unified_config
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def unified_worker():
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_backend(owner=owner)


def _config(transfer):
    config = _TopologyStub()
    config.weight_backend = "unified"
    config.model_class_name = "Magi2VideoPipeline"
    components: dict[str, dict[str, object]] = {"text_encoder": {"mode": "module"}, "vae": {"mode": "module"}}
    if transfer == "hybrid":
        components["transformer"] = {"mode": "layer", "weight_transfer": "allgather", "units": ["dense"]}
        components["moe"] = {"mode": "layer", "weight_transfer": "rank-local", "units": ["banks"]}
    else:
        components["dit"] = {"mode": "layer", "weight_transfer": transfer}
    config.diffusion_offload_policy = {"components": components}
    parse_unified_config(config)
    return config


def test_base_sp_experts_require_rank_local_transfer():
    assert pipeline._validate_base_topology(_config("rank-local")) == (8, None)
    assert pipeline._validate_base_topology(_config("hybrid")) == (8, None)
    with pytest.raises(ValueError, match="rank-local"):
        pipeline._validate_base_topology(_config("allgather"))


@pytest.mark.parametrize("key", ["transformer", "moe"])
def test_base_allgather_requires_both_explicit_groups(key):
    config = _config("hybrid")
    del config.diffusion_offload_policy["components"][key]["units"]
    parse_unified_config(config)
    with pytest.raises(ValueError, match="rank-local"):
        pipeline._validate_base_topology(config)


def _load(tmp_path, monkeypatch, construct):
    loader = UnifiedLoader(context_for(tmp_path))
    monkeypatch.setattr(loader, "_construct", construct)
    try:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        manifest = loader.preflight(catalog, None).expected_manifest
        storage = Storage(manifest, {entry.name for entry in manifest.entries})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        return model, catalog
    finally:
        loader.close()


@pytest.mark.parametrize("transfer", ["rank-local", "hybrid"])
def test_base_unified_pipeline_reads_only_local_experts(tmp_path, monkeypatch, transfer):
    reference = _oracle()
    _checkpoint_tree(tmp_path)
    _checkpoint_dir(reference, tmp_path / "base")
    save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, tmp_path / "base/audio_latent_stats.safetensors")
    group = Magi2ParallelGroup(None, 2, 1)
    config = _config(transfer)
    config.parallel_config.sequence_parallel_size = config.parallel_config.ulysses_degree = group.world_size
    config.parallel_config.ulysses_mode = "strict"
    config.parallel_config.hsdp_data_parallel = False
    config.model = str(tmp_path)
    config.step_execution = config.streaming_output = False
    monkeypatch.setattr(pipeline, "MAGI2_CONFIG", reference.config)
    platform = SimpleNamespace(
        device_type="cuda", is_available=lambda: True, is_cuda=lambda: False, is_npu=lambda: False
    )
    monkeypatch.setattr(pipeline, "current_omni_platform", platform)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(pipeline, "get_magi2_replica_group", lambda _: group)
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: group)

    def unexpected_read(*args, **kwargs):
        pytest.fail("unified loading must not reopen the checkpoint for expert banks")

    monkeypatch.setattr(modeling.Magi2Transformer, "load_expert_weights", unexpected_read)
    model, catalog = _load(tmp_path, monkeypatch, lambda: pipeline.Magi2VideoPipeline(config))
    owner = "moe" if transfer == "hybrid" else "transformer"
    assert catalog.entries[owner].decl.shard_group == ShardGroupSpec("magi2_moe_heads", 2, 1)
    if transfer == "hybrid":
        assert catalog.entries["transformer"].decl.shard_group is None
        assert catalog.owner("transformer.block.layers.1.mlp.moe_mlp.W_gate_up") == "moe"
        assert catalog.owner("transformer.block.layers.1.attention.linear_qkv.weight") == "transformer"
    actual = model.transformer.state_dict()
    for name, weight in reference.state_dict().items():
        expected = weight.chunk(2)[1] if _is_expert_bank(name) else weight
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)
    torch.testing.assert_close(model.transformer.pre_adapter.rope.bands, reference.pre_adapter.rope.bands)


def test_base_dense_and_expert_hooks_never_nest_across_rings():
    model = nn.Module()
    model.od_config = _config("hybrid")
    model.transformer = _oracle()
    declare_base_components(model)
    placement, _ = plan(model, cached_policy(model.od_config), ranks=8)
    assert placement.components["transformer"].group_size == 8
    assert placement.components["moe"].resident_tensors == ()
    assert len(placement.components["transformer"].units) == 6
    assert len(placement.components["moe"].units) == 2
    for unit in placement.units.values():
        if unit.component == "moe":
            assert unit.transport is Transport.RANK_LOCAL
            assert any(_is_expert_bank(name) for name in unit.tensors)
        else:
            assert unit.transport is Transport.ALLGATHER
            assert not any(_is_expert_bank(name) for name in unit.tensors)

    class Recorder:
        def __init__(self):
            self.stack = []
            self.order = []

        def enter_unit(self, unit, path):
            if self.stack:
                assert self.stack[-1] == unit, path
            else:
                self.order.append(unit)
            self.stack.append(unit)

        def exit_unit(self, unit):
            assert self.stack.pop() == unit

    recorder = Recorder()
    restores: list[Callable[[], None]] = []
    with torch.no_grad():
        expected = model.transformer(*_inputs())
        try:
            install_hooks(model, placement, recorder, restores)
            actual = model.transformer(*_inputs())
        finally:
            for restore in reversed(restores):
                restore()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not recorder.stack
    for name, component in placement.components.items():
        assert tuple(unit for unit in recorder.order if placement.units[unit].component == name) == component.units


def test_unified_ear_vae_loads_original_weight_norm_and_audio_stats(tmp_path, monkeypatch):
    weights = tmp_path / ear_vae.Magi2EarVAE.weights_file
    weights.parent.mkdir()
    reference = nn.Sequential(nn.utils.weight_norm(nn.Conv1d(2, 3, 1)), ear_vae.ResidualUnit(3, 1))
    torch.save(reference.state_dict(), weights)
    stats = tmp_path / "audio_latent_stats.safetensors"
    mean, std = torch.arange(64).float(), torch.arange(1, 65).float()
    save_file({"mean": mean, "std": std}, stats)
    monkeypatch.setattr(
        ear_vae, "EAR_VAE", lambda: nn.Sequential(ear_vae.WNConv1d(2, 3, 1), ear_vae.ResidualUnit(3, 1))
    )

    def construct():
        model = nn.Module()
        model.audio_vae = ear_vae.Magi2EarVAE(tmp_path, stats)
        declare_components(model, [ComponentDecl("audio_vae", "vae", "audio_vae")])
        return model

    model, _ = _load(tmp_path, monkeypatch, construct)
    waveform = torch.arange(8).float().reshape(1, 2, 4)
    torch.testing.assert_close(model.audio_vae.vae(waveform), reference(waveform), atol=0, rtol=0)
    torch.testing.assert_close(model.audio_vae.latent_mean, mean.view(1, 64, 1))
    torch.testing.assert_close(model.audio_vae.latent_std, std.view(1, 64, 1))


def test_unified_ear_vae_rejects_conflicting_aliases():
    unit = ear_vae.ResidualUnit(3, 1)
    weights = [("layers.0.alpha", torch.zeros(3)), ("layers.2.alpha", torch.ones(3))]
    with torch.no_grad(), pytest.raises(ValueError, match="Conflicting εar-VAE aliases"):
        ear_vae._write_ear_vae(unit, weights)
