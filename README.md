# MiniMax-H3 validation after the offload rollback fix

This branch records the test setup and results for [xdlsy/vllm-omni#18](https://github.com/xdlsy/vllm-omni/pull/18). It does not modify the PR code.

| Revision | Runtime changes applied to a temporary copy |
| --- | --- |
| Base 4ba2830aeddbd94263e5c256fd73fd51ca18ddb7 | [Patch](4ba2830ae.patch) |
| Head 8618d60f5c7f5012050a6106bb68b254f62be603 | [Patch](8618d60f5.patch) |

Both copies used the same five-file patch for the vLLM 0.34 chat import, fail-fast guard for unavailable paged KV, the fallback for a missing Ascend 950 Eagle kernel, the older indexed_gate output argument and per-rank memory counters. The 3,018 tracked files under vllm_omni for the head were compared with the remote copy. Only these five files differed. No production offload code was patched at runtime.

## Test design

Four exclusively leased Ascend 950DT devices with 96 GiB each. Other devices on the host were shared. Driver 25.6.rc3.1, PyTorch 2.10, vLLM 0.34, MindIE-SD 3.3.1. BF16 FL2VA, Flash Attention, USP4, text encoder TP4, tiled VAE on a single rank. [Request](request.json) uses 1344 × 768 at 24 fps for 5 seconds, seed 1101, four denoising steps and video/audio shifts 6 and 3.

[Raw CSV](measurements.csv) contains the full 42 requests, in run order. Each group started a fresh server. Samples 0 and 1 are warmups. Samples 2 through 6 contribute to the arithmetic mean and sample standard deviation. No measured request was discarded. The client measured localhost synchronous HTTP latency through receipt of the last MP4 byte, at concurrency one. Each rank synchronized and reset PyTorch NPU allocator counters before model execution and synchronized again before recording peak allocated and reserved bytes. The timing includes that instrumentation. Waiting for the rank files is outside the timer. Peak memory denotes the maximum per counter over all four ranks and five measured requests, excluding startup. This does not include memory outside the framework allocator.

The base received no encoder transfer flag. Both head arms include the NPU hidden-state change. Comparing off with on isolates the transfer option including its cache policy. LO is ordinary layerwise offload. CPU denotes model-level CPU offload on the same NPUs. One server start per arm cannot establish small gains against temporal drift. DLO and resident mode were not benchmarked.

## Reproduction

Use a fresh working directory with enough memory for a private DiT copy. Adjust device IDs, model location and scratch directories to your host. The following scripts are snapshots of the lab harness. No weights are distributed.

1. Extract each revision's vllm_omni directory under /dev/shm/h3dual18 in its nine-character SHA directory and apply the corresponding patch there.
2. Mount MiniMax-H3 at /models/MiniMax-H3. Place the single adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors from lightx2v/Minimax-h3-Turbo revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e under /dev/shm/h3dual18. Run [merge2.py](merge2.py) once. It verifies the adapter SHA-256 and applies all 312 pairs at alpha/rank 128/128 to private BF16 copies.
3. Create the r3bench subdirectory and run `python3 test.py lo-on lo-off lo-base cpu-base cpu-off cpu-on`. See [test.py](test.py) for exact flags.
4. Compare the SHA-256 of every response to [sample.mp4](sample.mp4). The shared file represents all matching responses. The criterion is byte identity for this single prompt and seed. Run `ffmpeg -v error -i sample.mp4 -map 0:v -map 0:a -f null -` to check decoding. Both tracks start at zero. The H.264 stream has 124 frames at 24 fps and lasts 5.1667 seconds. Stereo AAC at 32 kHz lasts 5.175 seconds. Timing alignment is within one frame. Perceptual sync was not rated.

## CPU checks

The new staging failure test was run against 5ea54e5ff first. It reproduced the un-restored DiT weight using simulated tensor movement. It passes on the new head. The CPU set covers the H3 transfer, hidden device, contract and offload tests, shared sequential and module residency tests and Qwen Image 2.1 decode graph tests. With accelerator devices hidden, five Qwen constructor tests could not select a platform backend on either revision. [lab_sdpa.py](lab_sdpa.py) selects CPU SDPA only for those cases. With this test fixture, 574 passed, 10 skipped and 10 were deselected.
