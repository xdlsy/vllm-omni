# MiniMax-H3 Ref2VA on Ascend

Serve the native MiniMax-H3 Ref2VA partition with the OpenVDN hybrid
attention adapter and file-backed DiT weight streaming. This experimental
configuration uses eight-way Ulysses sequence parallelism (SP8), DiT tensor
parallelism of one, and W8A8 for the attention and feed-forward projections.
Use eager, non-streaming, full-request execution and submit one request
at a time. The SP8 path uses strict Ulysses with an unchunked HCCL all-to-all.
Keep other DiT weight managers disabled.

With `minimax_h3_vdn_mindiesd=fla_npu`, the adapter also accepts pure Ulysses
SP2 and SP4 if the worker memory budget allows. Use the same settings on all ranks.
Frame statistics start before QKV projection. By default both return paths share
the Ulysses process group. Set `VLLM_OMNI_VDN_HCCL_WINDOW_GROUP=1` for a separate
window return group, or `VLLM_OMNI_VDN_AICPU_WINDOW_GROUP=1` with a qualified
`VLLM_OMNI_VDN_AICPU_WINDOW_RUNTIME` for AICPU mode. The flags are mutually exclusive.

This example uses MindIE-SD Laser on eight Ascend A2 devices. Reference
image, video, and audio tokens remain global context. The
[VDN-H3 backend guide](attention_backends/vdnh3_attn.md#ascend-window-attention)
describes the attention window and provider choices.

## Prerequisites

- A vLLM-Omni installation with the Ascend VDN integration, a compatible
    CANN and `torch_npu` stack, and Ascend Triton.
- An FLA-NPU wheel exposing `fla_npu.ops.ascendc.vdn_forward_from_features`
    and the matching VDN operator for your device. Install MindIE-SD's Laser
    operator for this example and expose both operators to every worker.
- A local [MiniMax-H3 checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3).
    Set `MODEL_DIR` to the root containing `model_index.json` and `Ref2VA/`.
    Set `VDN_ADAPTER_DIR` to the `stage-dmd-step-250` directory from
    [OpenVDN](https://huggingface.co/OpenVDN/vdn-minimax-h3).
- A writable cache directory shared by the workers. Allow space for
    one set of overlays per checkpoint and adapter revision.

## Prepare weights

On first use, one worker fuses the adapters and quantizes the four DiT
projections per block. Other workers wait for the completed cache and reuse
it. Subsequent starts with the same sources reuse those files. By default
they live under `$VLLM_CACHE_ROOT/minimax_h3_vdn`. Set `cache_dir` to an
absolute path in `minimax_h3_ascend_vdn_offload` to override the location.

To use existing overlays instead, supply both `fused_weights_dir` and
`w8a8_weights_dir` as absolute paths and omit `cache_dir`. Both directories
must come from the same Ref2VA checkpoint and VDN adapter.

## Start the server

Set `API_PORT` to an available port. The example uses automatic preparation.
`num_slots` accepts 2 or 3 and defaults to 3.

Use the same FLA-NPU frontend and operator revision on all ranks.

Ascend VDN delegates both branches to MindIE-SD by default. Install a
build that exposes `vdn_attention` in
`mindiesd.layers.flash_attn`. MindIE-SD selects the linear frontend and
validates window settings. This streaming configuration requires FLA-NPU.
See the [VDN-H3 backend guide](attention_backends/vdnh3_attn.md#mindie-sd-execution).

```bash
additional_config='{
  "minimax_h3_vdn_mindiesd": "fla_npu",
  "minimax_h3_ascend_vdn_offload": {"num_slots": 3}
}'

VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve "$MODEL_DIR" --omni --host 127.0.0.1 --port "$API_PORT" \
  --trust-remote-code --task-type ref2va --dtype bfloat16 --num-gpus 8 \
  --tensor-parallel-size 1 --usp 8 --ring 1 --text-encoder-tp-size 8 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --enforce-eager --lora-path "$VDN_ADAPTER_DIR" \
  --additional-config "$additional_config" \
  --diffusion-attention-config '{"per_role":{"minimax_h3.dit":{"backend":"VDNH3_ATTN","vdn_npu_provider":"laser"}}}'
```

Wait for the health endpoint to respond successfully before sending a request.

## Generate video and audio from references

Set `PROMPT_FILE`, `REFERENCE_IMAGE`, and `REFERENCE_VIDEO` to local files.
The adapter uses eight Euler denoising steps and video and audio flow shifts
of 12 and 3.

```bash
curl --fail-with-body --silent --show-error --max-time 480 \
  "http://127.0.0.1:$API_PORT/v1/videos/sync" \
  -F "prompt=<$PROMPT_FILE" \
  -F width=1344 -F height=768 -F fps=24 -F num_inference_steps=8 -F seed=0 -F flow_shift=12 \
  -F quality=lossless \
  -F 'extra_params={"task":"ref2va","duration":10,"audio_flow_shift":3.0,"sampler":"euler"}' \
  -F "input_references=@$REFERENCE_IMAGE;type=image/jpeg" \
  -F "input_references=@$REFERENCE_VIDEO;type=video/mp4" \
  -o output.mp4
```

### Reusing streamed VDN weights across requests

Set `VDN_PREFETCH_HOST_BUDGET` in bytes per worker to keep all DiT blocks in pinned CPU memory.
The default (`0`) streams blocks from disk. A positive budget must cover all blocks in that worker,
in addition to the regular staging slots. The first activation populates the cache. Request teardown
releases device slots, and full offloader deactivation releases the host weights.

On Linux, `VDN_PREFETCH_CPU_SETS` optionally specifies one inclusive CPU range per local device
(e.g. `0-15,16-31` for two devices). Cache allocation temporarily uses the intersection of that
range with the current CPU affinity.

### Optional VDN projection optimizations

Set the following fields in `additional_config.minimax_h3_vdn_runtime`. All are disabled by default.

- `weight_nz` prepares eligible resident INT8 matrices in FRACTAL_NZ when the checkpoint loads.
- `qbmm_swiglu` lets MindIE-SD dispatch the TP1 INT8 FC1 and SwiGLU fusion.
  Unsupported inputs use the normal MLP. FC2 runs in either case.
- `reuse_activation_quant` shares dynamic INT8 quantization only between projections of the
  same read-only input during one attention call. It does not quantize additional weights.
- `fused_linear_output` and `verify_linear_output` control the SDK output kernel and its comparison
  with the reference. `linear_output_rounding` defaults to `fp32` and also accepts `bf16`.
  `split_qkv_aux` defaults to true. Set it to false to combine the two forward exchanges.

To quantize the VDN branch projections in addition to the four base projections, set
`extended_int8` in `minimax_h3_ascend_vdn_offload`. This requires automatic weight preparation.
It uses a separate cache key and can change model quality. Keep it off for existing offline overlays.

### Streaming INT8 weights

With file-backed VDN offload, `weight_nz` adds reusable NZ matrices to each device slot.
The copy stream prepares them before signaling readiness. Budget device memory for these
matrices in addition to the original ND staging buffers. Unsupported layouts keep the ND path.

Set `VDN_PREFETCH_HOST_BUDGET` in bytes per worker to pin all blocks. The budget must cover
the full local shard. Pinned blocks allow ShortConv and enabled AdaLN caches to reuse results
across slot rotations. Deactivation invalidates these caches. With both `weight_nz` and
`qbmm_swiglu`, set `VDN_PREFETCH_PRETRANSPOSE_FC1=1` to transpose eligible FC1 weights once
while filling the pinned cache. The original checkpoint remains unchanged.

### Keep INT8 QKV projections on the NPU

Set `VDN_PREFETCH_QKV_NZ_BUDGET` in bytes per worker to keep each block's existing INT8
QKV weight in device NZ storage. The default is `0` (disabled). Enable `weight_nz` and
pin all blocks with `VDN_PREFETCH_HOST_BUDGET` first. If any block lacks an eligible QKV
matrix or NZ slots are unavailable, the offloader keeps its usual staging path.

For example, `VDN_PREFETCH_QKV_NZ_BUDGET=6442450944` allows 6 GiB per worker.
A positive budget must cover all eligible QKV matrices including layout padding or
activation raises `ValueError`. Allow additional memory for staging and activations.
The first activation uploads these weights once. Subsequent prefetches skip their bytes
unless a full block cache needs the entire block. The cache preserves the original INT8
values. Parking the device releases the NZ weights and reactivation reloads them.

Set `VDN_PREFETCH_QKV_PIPELINE=1` on **every rank** to start each Ulysses exchange as
soon as its Q, K or V projection finishes. The default is off. This requires the
MindIE-SD `forward_qkv_pipeline` entry point, SP8, `split_qkv_aux=true`, and bias-free
W8A8 QKV. Each forward quantizes the input once and uses three slices of the existing
output scales. The kernel shape changes, so check numerical equivalence against the
same quantized baseline.

The pipeline keeps the full resident matrix and three NZ pieces per block. Include both
in `VDN_PREFETCH_QKV_NZ_BUDGET`. For the 50-block 5376 × 21504 model, allow 12 GiB per
worker (`12884901888` bytes) for this cache. Activation fails if prerequisites or budget
are missing. Use the same software, cache settings and projection layout on every rank.
To return to packed QKV exchange, unset the option on all workers before activation.


### Reuse INT8 output and MLP projections

Set `VDN_PREFETCH_EXTRA_NZ_BUDGET` to an independent byte budget per worker.
The default is zero. This option needs the full host cache and eligible
`weight_nz` slots. It caches `attn.out_proj`, `mlp.fc1` and `mlp.fc2` in the
same NZ format used by the rotating slots. It works with or without QKV
residency. A positive budget below the required physical storage raises an
error during activation. Account separately for activation memory, staging
slots, and any QKV budget.

The initial upload includes each eligible weight. Later transfers skip
resident weights except when populating a full block cache or preserving the
ND fallback for fused FC1. Parking releases these weights. No new rounding or
quantization is applied.

### Keep AdaLN projection weights on the NPU

Set `VDN_PREFETCH_ADALN_BUDGET` in bytes per worker. The default is zero.
With all blocks pinned in the host cache, this stores the original AdaLN
projection weights and biases on the device until it is parked. The budget
covers tensor bytes only. For example, 25 GiB covers 26,020,915,200 bytes
of AdaLN tensors for the 50-block Ref2VA configuration. Allow separate
headroom for allocator overhead, activations, staging and any NZ caches.
An insufficient positive budget raises an error during activation.

Activation uploads the tensors once. Later prefetches skip their bytes
unless a full block cache needs the complete block. This option works
independently of weight quantization and the timestep cache. It preserves
the original projection inputs and does not change timestep lookup.
