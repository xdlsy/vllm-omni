# MiniMax-H3 encoder offload and pageable fallback

[Baseline 5b4685dcf](https://github.com/vllm-project/vllm-omni/commit/5b4685dcf6880e1525385fe9d799378b1fa715d1) and [candidate bf7d546ba](https://github.com/xdlsy/vllm-omni/commit/bf7d546bad702f9ea6eaf6e3b8bf8bde6693eafc). Same Ascend 950DT host, vLLM 0.34, torch-npu 2.10, BF16 MiniMax-H3 FL2VA, T2VA, 1344 × 768, 24 fps, 5 seconds requested, seed 1101, flow shift 12. The four-step run uses stock weights without a Turbo adapter. It measures latency and exact repeatability on one input, not perceptual quality or performance at 50 steps.

## Method

Each mode uses baseline without a transfer flag, candidate with the flag disabled and enabled, plus an injected failure on the enabled model-level path. Each arm starts a fresh server twice. Trial 2 reverses trial 1. Two warmups followed by five synchronous requests per start, 98 video responses including warmups. HTTP timing starts immediately before POST and ends after receipt of all response bytes on localhost. It includes the same telemetry in both revisions and excludes startup, file writes and polling. Server starts are the independent replicates. Within-server requests need not be independent. The shared host can introduce drift.

The failure test wraps pin_memory only during prepare_weight_offload. The first request to pin a tensor uses the actual allocator. The second raises a synthetic MallocHost error. Inference, staging and video encoding run on the real device. This tests recovery without exhausting host memory. Per-rank pin audit files record the requested mode and effective number of pinned storage groups. The injected condition runs once during setup, outside steady-state measurements.

Stages use local NPU synchronization before each timestamp. Setup starts at _encode_text_hidden entry. Encode spans encode_ids including output placement. The gap extends to the first encoder release call, which can occur later on the baseline. Release spans _to_cpu or offload_to_cpu through completion. Their sum is the encoder window. These numbers include synchronization and scheduling, not isolated DMA. Peak allocated and reserved memory are per-request PyTorch NPU counters reset at model execution entry, excluding startup.

## Reproduction

1. Use isolated copies of the archived vllm_omni package at each revision under pin11base and pin11head. Apply [lab.patch](lab.patch) identically for the older lab runtime and allocator telemetry. Before stage instrumentation the five patch targets were the only source hash differences from each Git archive.
2. Copy stages.py into each tree. Append the following to vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py, including the final line only on the candidate.

```python
from stages import install as _install_times, audit as _audit
_install_times(MiniMaxH3Pipeline, MiniMaxH3Qwen3VLEncoder)
_audit(MiniMaxH3Qwen3VLEncoder)
```

3. Adjust scratch, cache, model paths and port in base_model.py. Create pin11/single, set ASCEND_RT_VISIBLE_DEVICES to your allocation and run the following with stdout redirected to a fresh log.

```sh
RUN=single python3 base_model.py cpu-fail-1 cpu-on-1 cpu-off-1 cpu-base-1 lo-base-1 lo-off-1 lo-on-1 lo-on-2 lo-off-2 lo-base-2 cpu-base-2 cpu-off-2 cpu-on-2 cpu-fail-2
```

4. In the run directory, save stdout lines starting with [ as http.jsonl. Run ../summarize.py and ../pooled.py with Python. Index 0 and 1 are warmups. Summary columns show mean, sample SD, P50 and P100 across the remaining requests by server. The pooled comparison weights both starts equally.

## Single-device results

One Ascend 950DT, TP1/USP1, vLLM 0.34.0+empty, torch 2.10.0+cpu, torch-npu 2.10.0.post7. [Input](single/request.json), [all samples](single/samples.csv), [server-level statistics](single/summary.csv), [response hashes from disk](single/hashes.txt) and [media probe](single/media.json). Each row links to the first measured response of its first start.

| Arm | HTTP mean ± SD, s | P50 / P100, s | Setup / encode / gap / release, ms | Window, ms | Peak allocated / reserved, GiB |
|---|---:|---:|---:|---:|---:|
| [Model base](single/cpu-base-1-2.mp4) |78.970 ± 0.760|79.147 / 79.917|2384.88 / 26.09 / 53.53 / 1679.46|4143.95|67.014 / 67.865|
| [Model off](single/cpu-off-1-2.mp4) |79.483 ± 0.610|79.587 / 80.009|2379.33 / 25.94 / 70.06 / 1685.08|4160.41|67.014 / 67.865|
| [Model on](single/cpu-on-1-2.mp4) |77.936 ± 0.529|78.128 / 78.348|2199.28 / 26.53 / 0.04 / 661.46|2887.31|67.014 / 67.846|
| [Model injected](single/cpu-fail-1-2.mp4) |78.807 ± 0.233|78.809 / 79.230|2806.18 / 26.41 / 0.04 / 655.65|3488.27|67.014 / 67.846|
| [LO base](single/lo-base-1-2.mp4) |71.203 ± 0.553|71.352 / 71.684|81.09 / 1077.69 / 0.03 / 55.42|1214.22|18.472 / 19.137|
| [LO off](single/lo-off-1-2.mp4) |71.633 ± 0.223|71.682 / 71.909|80.32 / 1084.54 / 0.06 / 54.36|1219.29|18.472 / 19.137|
| [LO on](single/lo-on-1-2.mp4) |70.924 ± 0.668|71.128 / 71.452|79.59 / 1075.60 / 0.05 / 4.61|1159.85|18.472 / 19.137|

Compared with base, mean model-level latency fell 1.31% and LO latency fell 0.39%. Compared with flag off at the same revision, the reductions were 1.95% and 0.99%. Only two independent starts per arm were measured. The small LO difference is within observed variation. The flag-off candidate retains the NPU hidden-state change. The HTTP measurement includes denoising, VAE and media encoding but these were not individually timed.

All 752 storage groups were pinned in both normal enabled starts. Both [first](single/cpu-fail-1/pin0.json) and [second](single/cpu-fail-2/pin0.json) injected starts fell back to 0/752 pinned groups. The average penalty vs normal enabled was 0.871 s. The 98 MP4s had one common SHA-256 both when received and on disk. All seven linked examples decoded successfully with FFmpeg. H.264 1344 × 768, 124 frames at 24 fps, 5.1667 s. AAC 5.175 s. Both tracks start at zero, ending within 8.4 ms of each other. This checks timestamps and byte identity for one fixed request, without perceptual assessment.
