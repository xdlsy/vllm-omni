# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 component ownership for unified weight management."""

from torch import nn

from vllm_omni.diffusion.weight_management.components import (
    ComponentDecl,
    ShardGroupSpec,
    declare_components,
    layer_unit_groups,
)

from .parallel import get_magi2_ep_group


def declare_base_components(pipeline: nn.Module) -> None:
    """The released DiT partitions MoE heads across the full sequence group, even with TP."""
    group = pipeline.transformer.layout.sp
    shard = ShardGroupSpec("magi2_moe_heads", group.world_size, group.rank) if group.world_size > 1 else None
    if layer_unit_groups(pipeline.od_config, allgather=True):
        roots = tuple(f"transformer.block.layers.{index}.mlp" for index in pipeline.transformer.config.moe.layers)
        dit = [
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                unit_groups={"dense": ("block.layers.*.attention", "block.layers.*.mlp")},
            ),
            ComponentDecl("moe", "dit", roots, shard_group=shard, unit_groups={"banks": ("",)}),
        ]
    else:
        dit = [ComponentDecl("transformer", "dit", "transformer", repeated_blocks=("block.layers",), shard_group=shard)]
    declare_components(
        pipeline,
        [
            *dit,
            ComponentDecl(
                "text_encoder", "text_encoder", "text_encoder", repeated_blocks=("module.model.language_model.layers",)
            ),
            ComponentDecl("image_vae", "vae", "image_vae"),
            ComponentDecl("video_decoder", "vae", "video_decoder"),
            ComponentDecl("audio_vae", "vae", "audio_vae"),
        ],
    )


def declare_native_components(pipeline: nn.Module) -> None:
    """Keep distinct MoE-head slices out of the same host sharing cohort."""
    group = get_magi2_ep_group()
    shard_group = None
    if group.world_size > 1 and not group.replicated_sequence:
        shard_group = ShardGroupSpec("magi2_moe_heads", group.world_size, group.rank)
    declare_components(
        pipeline,
        [
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                repeated_blocks=("block.layers",),
                shard_group=shard_group,
            ),
            ComponentDecl(
                "text_encoder", "text_encoder", "text_encoder", repeated_blocks=("module.text_model.layers",)
            ),
            ComponentDecl("image_vae", "vae", "image_vae"),
            ComponentDecl("video_decoder", "vae", "video_decoder.module"),
            ComponentDecl("audio_decoder", "vae", "audio_decoder"),
        ],
    )
