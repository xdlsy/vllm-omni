# Four-device regression and flag comparisons

Ascend 950DT × 4, TP4 text encoder, USP4, ring 1, tiled VAE, FLASH_ATTN. Stock BF16 MiniMax-H3, [T2VA request](request.json), 1344 × 768, 5 seconds requested, seed 1101, 4 steps. Old is bf7d546bad702f9ea6eaf6e3b8bf8bde6693eafc, new is e37dd62fcf9655d559877e2698e81d574ad207aa. Same software and lab adaptations as the [single-device checks](../README.md), with HCCL_OP_EXPANSION_MODE=AI_CPU and a [worker memory probe](peak.patch) in both trees.

Each row uses one fresh server per revision, one warmup and three timed synchronous HTTP requests including download. Mean ± sample SD in seconds. The peak columns give the maximum across four ranks and all timed requests in GiB, identical between revisions. The probe synchronizes, resets allocator peaks before execute_model, synchronizes again after execution and records max_memory_allocated and max_memory_reserved. [All 128 rank readings](ranks.csv) and [32 requests](requests.csv) include warmups as request 0.

|Mode|Flag|Old|New|Allocated|Reserved|
|---|---|---:|---:|---:|---:|
|Model-level|off|33.295 ± 0.267|33.390 ± 0.207|64.072|64.350|
|Model-level|on|32.415 ± 0.245|32.425 ± 0.177|64.072|64.350|
|Layerwise|off|26.258 ± 0.232|26.235 ± 0.285|18.472|19.156|
|Layerwise|on|26.292 ± 0.216|26.298 ± 0.243|18.472|19.156|

On the candidate, enabling transfer reduced mean model-level latency by 2.89%. Layerwise was 63 ms slower with the flag enabled, below within-arm variability. No reliable layerwise HTTP speedup established. The old/new changes with transfer enabled were +10 ms and +6 ms, respectively. These are short-run observations on a shared host.

[All 32 hashes](hashes.txt) match. FFmpeg decoded both streams with -xerror for the first timed output from every arm. [Metadata](media.json) shows 124 H.264 frames at 24 fps (5.166667 s) and AAC (5.175 s), both starting at zero. Playable samples by mode and flag:

|Mode|Old off|New off|Old on|New on|
|---|---|---|---|---|
|Model-level|[MP4](cpu-old-off-1.mp4)|[MP4](cpu-new-off-1.mp4)|[MP4](cpu-old-on-1.mp4)|[MP4](cpu-new-on-1.mp4)|
|Layerwise|[MP4](lo-old-off-1.mp4)|[MP4](lo-new-off-1.mp4)|[MP4](lo-old-on-1.mp4)|[MP4](lo-new-on-1.mp4)|

[Additional start](../first/requests.csv) measured old → new 32.835 → 32.656 s for CPU on, 26.279 → 26.208 s for LO on and 33.566 → 33.758 s for CPU off. All [24 files](../first/hashes.txt) matched the same hash. Only 89 of 96 rank samples completed before server shutdown, so this start is excluded from the peak comparison. The main run waits for every rank after the HTTP timer stops. Earlier attempts failed on host allocation, communications or kernel compatibility before producing a full comparison.

## Reproduction

Use the environment, tree layout, compat.patch and lab_index.py preparation in the parent README. Also apply peak.patch with patch -p1 in each tree. Save this directory's bench.py in /tmp/encoder-run and run there with four allocated devices visible.

```sh
mkdir quad
export HCCL_OP_EXPANSION_MODE=AI_CPU GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
RUN=quad TP=4 python -u bench.py cpu-old-off cpu-new-off lo-old-on lo-new-on lo-new-off lo-old-off cpu-new-on cpu-old-on
```

## HTTP percentiles

Three warm observations per arm. These measurements include allocator probes only. The [stage comparison](../stages/README.md) uses separate synchronized starts against the merge base.

|Arm|P50 s|P100 s|
|---|---:|---:|
|cpu-old-off|33.276|33.571|
|cpu-new-off|33.323|33.622|
|lo-old-on|26.253|26.524|
|lo-new-on|26.307|26.536|
|lo-new-off|26.194|26.538|
|lo-old-off|26.353|26.427|
|cpu-new-on|32.409|32.610|
|cpu-old-on|32.410|32.662|
