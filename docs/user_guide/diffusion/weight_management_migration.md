# Migrating MAGI-2 to unified weight management

The default `legacy` backend stages MAGI-2 auxiliary components separately.
With `--weight-backend unified`, the offload policy controls placement.
Select `text_encoder` and `vae` explicitly to stage them as whole modules.
Both pipelines require `--text-encoder-tp-size 1`.

## Released MAGI-2

[Prepare the five checkpoint directories](../../../recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
under `/models/MAGI-2`. For `sand-ai/MAGI-2`, use native BF16 weights.
Keep `magi2_reference_parallel_size` and `magi2_vae_encoder_parallel_size`
at 1. Deployments using FlashInfer MoE, quantization, HSDP or merged LoRA
need the legacy backend.

This example streams each sequence-parallel rank's own DiT blocks.

```bash
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --num-gpus 8 --tensor-parallel-size 1 --ulysses-degree 8 \
  --text-encoder-tp-size 1 --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 2400 --stage-init-timeout 1800 \
  --weight-backend unified \
  --diffusion-offload-policy '{"components":{"dit":{"mode":"layer"},"text_encoder":{"mode":"module"},"vae":{"mode":"module"}}}'
```

Sequence-parallel ranks own different expert banks. The pipeline rejects
whole-block AllGather, including the `distributed-layerwise` preset. To
shard only replicated weights across ranks, replace the JSON argument
above with this policy. Both named groups are required.

```json
{
  "components": {
    "transformer": {"mode": "layer", "weight_transfer": "allgather", "units": ["dense"]},
    "moe": {"mode": "layer", "weight_transfer": "rank-local", "units": ["banks"]},
    "text_encoder": {"mode": "module"},
    "vae": {"mode": "module"}
  }
}
```

The `dense` group includes attention and non-expert MLPs. Each rank streams
its own MoE banks. Hyperconnection weights stay resident. See the
[checkpoint layout](../../design/module/diffusion/weight_management.md#magi-2-base-checkpoint-ownership).

## MAGI-2 Preview

Use `Magi2Pipeline` for `sand-ai/MAGI-2-preview`. Preview declares a single
`transformer` with repeated blocks. The released model's `dense` and `banks`
groups are unavailable.

For sequence parallelism alone (TP, CFG and DP sizes all 1), use
`"weight_transfer": "rank-local"` for transformer layers. Each SP rank
owns a different MoE head shard, so each whole-layer AllGather group would
contain only one rank. AllGather requires at least two ranks with the
same shard.

For data parallelism, keep tensor, CFG and VAE
patch parallel sizes at 1. See the [Preview launch options](../../../recipes/SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md#unified-weight-management).

## Check the effective policy

Review [legacy flag translation](cpu_offload.md#legacy-flag-translation)
and inspect the [startup events](startup_and_loading.md#unified-startup).
The old distributed `--dlo-resident-layers` count applies to released
MAGI-2 with rank-local transfers. Preview ignores this count and logs
`legacy_resident_ignored`. Use `resident_layers` on a rank-local DiT layer
policy to specify a resident prefix directly.

For either pipeline, `vae` selects `image_vae`, `video_decoder` and the
audio component (`audio_vae` on MAGI-2 or `audio_decoder` on Preview).
Check their `component_plan` entries before relying on auxiliary offload.
