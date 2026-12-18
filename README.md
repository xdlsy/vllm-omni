# MiniMax-H3 encoder transfer measurements for xdlsy/vllm-omni#18

The base is 4ba2830aeddbd94263e5c256fd73fd51ca18ddb7. The candidate is 5ea54e5ff020f5d175d1cb695bede7325990edb0. This evidence branch is independent of the code branch.

## Measurement protocol

Four Ascend 950DT devices with 96 GiB each, driver 25.6.rc3.1, PyTorch 2.10, vLLM 0.34 and MindIE-SD 3.3.1. BF16 FL2VA serving, USP4, text encoder TP4, Flash Attention and tiled VAE on one rank. The NPU devices were exclusively leased. Other devices on the same host were in use. A fresh process served each group. The client used concurrency one, a monotonic timer around a synchronous localhost POST through the full response body, two warmups and five timed requests. See [request.json](request.json) for the exact 768p T2VA request.

- [Round 1](round1.csv) compared the base to the enabled candidate. LO ran candidate first. Model-level CPU offload ran base first. No memory instrumentation was used.
- [Round 2](round2.csv) reversed the order of those two endpoints and inserted the disabled candidate between them. CPU denotes whole-component CPU offload on NPU. LO denotes ordinary layerwise offload. Both candidate settings include the hidden-state optimization. Compare off with on within round 2 to isolate the transfer policy including its cache behavior.
- Each rank synchronized, reset the PyTorch NPU peak counters just before model execution, then synchronized and recorded allocated and reserved bytes just after execution. The HTTP timing includes this instrumentation. The client waited for all four rank records outside the timer before starting the next request. The counters exclude server startup and do not measure all device memory used by the driver or other processes. Compare arms within a round. Do not pool timings across rounds.
- One [MP4](sample.mp4) represents all responses with the matching SHA-256. The acceptance criterion was exact file identity. Decode with `ffmpeg -v error -i sample.mp4 -map 0:v -map 0:a -f null -`. The 24 fps H.264 stream has 124 frames at 1344x768. The 32 kHz stereo AAC and video streams start at zero. Durations are 5.175 and 5.1667 seconds respectively. The test covers one seed and prompt.

## Reproduction notes

The scripts document the specific lab setup. Adjust device IDs, model location and temporary directories before running elsewhere. Use an empty working directory with enough RAM for a separate copy of the DiT weights. No checkpoint is included.

1. Extract the tracked vllm_omni directory for each pinned revision under /dev/shm/h3dual18 using its nine-character SHA as directory name. Apply the corresponding patch from inside each checkout for round 2. The patches capture runtime compatibility changes, instrumentation and the candidate-only stager diagnostic. Round 1 used the same compatibility edits without the diffusion_worker.py measurement or the rank-file collection.
2. Place the BF16 MiniMax-H3 model at /models/MiniMax-H3. Put the LightX2V Minimax-h3-Turbo adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors (revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e) in /dev/shm/h3dual18. Run merge2.py once. It verifies the adapter hash and consumes 312 pairs at alpha/rank 128/128. Both revisions use that same offline merge.
3. Create an empty r2 subdirectory and run `python3 test.py cpu-on cpu-off cpu-base lo-base lo-off lo-on`. The script contains the service flags. Sample IDs 0 and 1 are warmups. The base receives no transfer flag.
4. A preliminary instrumentation trial ended before timed samples when one worker's record arrived after the response. It is excluded. The complete six-arm run uses the wait described above. There is one server start per arm, so process and time effects can still influence small differences.
