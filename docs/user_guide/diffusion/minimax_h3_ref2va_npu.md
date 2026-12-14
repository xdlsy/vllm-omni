# MiniMax-H3 Ref2VA on Ascend

Serve the native MiniMax-H3 Ref2VA partition with the OpenVDN hybrid
attention adapter and file-backed DiT weight streaming. This experimental
configuration uses eight-way Ulysses sequence parallelism (SP8), DiT tensor
parallelism of one, and W8A8 for the attention and feed-forward projections.
Use eager, non-streaming, full-request execution and submit one request
at a time. The SP8 path uses strict Ulysses with an unchunked HCCL all-to-all.
Keep other DiT weight managers disabled.

This example uses MindIE-SD Laser on eight Ascend A2 devices. Reference
image, video, and audio tokens remain global context. The
[VDN-H3 backend guide](attention_backends/vdnh3_attn.md#ascend-window-attention)
describes the attention window and provider choices.

## Prerequisites

- A vLLM-Omni installation with the Ascend VDN integration, a compatible
    CANN and `torch_npu` stack, and Ascend Triton.
- The [FLA-NPU VDN frontend](https://github.com/flashserve/flash-linear-attention-npu/pull/1394)
    and matching operators. Install MindIE-SD's Laser operator for this example
    and expose the matching custom operator directories to every worker.
- A local [MiniMax-H3 checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3).
    Set `MODEL_DIR` to the root containing `model_index.json` and `Ref2VA/`.
    Set `VDN_ADAPTER_DIR` to the `stage-dmd-step-250` directory from
    [OpenVDN](https://huggingface.co/OpenVDN/vdn-minimax-h3).
- Separate `FUSED_DIR` and `W8A8_DIR` directories for the prepared BF16
    and INT8 overlays from the same model and adapter. Use absolute paths.

## Prepare the weights

From a vLLM-Omni checkout, run the converter in your serving environment on
one allocated Ascend device. Set `NPU_ID` to the device ordinal visible to
the process and use new output directories.

```bash
converter=tools/ascend/vdn/prepare_ref2va_weights.py
python "$converter" --transformer "$MODEL_DIR/Ref2VA/transformer" --device "$NPU_ID" \
  --output "$FUSED_DIR" fuse --adapter "$VDN_ADAPTER_DIR"
python "$converter" --transformer "$MODEL_DIR/Ref2VA/transformer" --device "$NPU_ID" \
  --output "$W8A8_DIR" quantize --fused "$FUSED_DIR"
```

## Start the server

Set `API_PORT` to an available port. Use `--additional-config` to select the
prepared overlays. `num_slots` accepts 2 or 3 and defaults to 3. Every rank
must be able to read the checkpoint and overlays.

For dynamic single-kernel video or deterministic VDN execution, build FLA-NPU from
[revision c4ebf60](https://github.com/flashserve/flash-linear-attention-npu/commit/c4ebf60ee5919eb59b05d760a665fd432b25fd98)
with the [frontend selector patch](gh-file:tools/ascend/vdn/fla_npu_vdn_video_only.patch)
and install the matching native operators. In the FLA-NPU checkout, apply
the patch with `git apply --ignore-space-change /path/to/fla_npu_vdn_video_only.patch`
before building the wheel.

Set the top-level `minimax_h3_vdn_dynamic_video` key in `--additional-config`
to `true` to select the dynamic video kernel when the device and tensor layout
are supported. The key defaults to `false`. The dynamic video dispatch works
with either PyTorch deterministic setting and leaves that setting untouched.
With the selector installed, FLA-NPU always uses its eager FP32 frontend for
frame decay and prompt state.

This example leaves VDN delegation disabled. To delegate both attention
branches to MindIE-SD, add
`"minimax_h3_vdn_mindiesd": "fla_npu"` to the top level of the same
`--additional-config` JSON. This SP8 streaming setup requires `fla_npu` and
rejects `torch`. The selection needs a MindIE-SD installation that exports
`mindiesd.layers.flash_attn.VDNAttention`. The
[VDN-H3 backend guide](attention_backends/vdnh3_attn.md#optional-mindie-sd-execution)
describes the option.

```bash
additional_config="$(python - "$FUSED_DIR" "$W8A8_DIR" <<'PY'
import json
import sys

fused, w8a8 = sys.argv[1:]
print(json.dumps({"minimax_h3_ascend_vdn_offload": {
    "fused_weights_dir": fused,
    "w8a8_weights_dir": w8a8,
    "num_slots": 3,
}}))
PY
)"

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

See [Validating MiniMax-H3 Ref2VA on Ascend](../../contributing/minimax_h3_ref2va_npu_validation.md)
for numerical checks and profiling.
