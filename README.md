# MiniMax-H3 encoder regression checks

Compare bf7d546bad702f9ea6eaf6e3b8bf8bde6693eafc (old) and e37dd62fcf9655d559877e2698e81d574ad207aa (new). Ascend 950DT, vLLM 0.34.0, torch-npu 2.10.0.post7, MindIE-SD 3.3.0, triton-ascend 3.6.0.post2. Stock BF16 T2VA, [cats request](request.json), seed 1101, 1344 × 768, 5 s requested, four sampling steps. Short-run regression check only.

[HTTP records](timings.csv) measure synchronous POST through receipt of the entire MP4. One server per arm, one warmup, three timed requests. CPU denotes model-level CPU offload, LO denotes layerwise offload. On/off selects encoder_weight_transfer. Mean ± sample SD in seconds. [Sampled HBM](system-hbm.csv) is device-wide MiB approximately every 3–5 seconds (epoch, arm, request, used), including other processes. It can miss peaks.

|Single device|Old|New|Sampled max MiB old/new|
|---|---:|---:|---:|
|CPU off|76.099 ± 0.611|76.450 ± 0.501|86327 / 75357|
|CPU on|75.288 ± 0.220|75.196 ± 0.459|75377 / 75377|
|LO on, shared device|82.179 ± 21.294|108.663 ± 68.778|85103 / 86601|

Concurrent jobs used the same device during LO. The 106.611 s and 188.080 s samples are included. These shared-host numbers cannot establish a latency change.

[Hashes](hashes.txt) match across all 24 MP4s. [Decoded sample metadata](media.json) shows H.264, 124 frames at 24 fps, 5.166667 s, AAC 5.175 s. Both tracks start at 0 s. FFmpeg decoded both tracks of each first timed output without errors. Compare [CPU off old](cpu-old-off-1.mp4) / [new](cpu-new-off-1.mp4), [CPU on old](cpu-old-on-1.mp4) / [new](cpu-new-on-1.mp4), [LO on old](lo-old-on-1.mp4) / [new](lo-new-on-1.mp4).

[Two-device encoder data](encoder.csv) uses USP2 with a TP1 encoder. The [probe](wrap.py) runs encode_prompt five times on the same input with the prompt cache disabled. Barrier before timing, synchronize through output broadcasts, hash BF16 hidden states and integer tags outside timing, then deliberately stop before DiT. All 40 rank records match for both tensors. Mean ± sample SD of the slower rank per iteration after one warmup was 3128.22 ± 68.17 → 3110.84 ± 39.26 ms for CPU on and 1032.19 ± 0.69 → 1033.03 ± 1.27 ms for LO on. See [four-device HTTP and allocator measurements](quad/README.md). Initial multi-device attempts failed before valid output due to concurrent memory use, unavailable kernels, HCCL timeouts and driver/AICPU errors.

## Reproduction

Place the two code snapshots under /tmp/encoder-run/{old,new}. Apply compat.patch with patch -p1 in each. Both use the same vLLM API shims, indexed modulation adapter and QKV fallback because the installed Eagle kernel lacks 950 support. Place bench.py at the root. With the stock checkpoint at /models/MiniMax-H3 and ASCEND_RT_VISIBLE_DEVICES set to one allocated device, run from that root.

```sh
src=$(python -c 'from importlib.util import find_spec; print(find_spec("mindiesd").submodule_search_locations[0])')
sed 's/, care_padding=False//g;s/care_padding=False,//g;s/from \.triton_utils/from mindiesd.layers.triton_utils/g' "$src/layers/index_modulation.py" >lab_index.py
mkdir results
export HCCL_OP_EXPANSION_MODE=AIV GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
RUN=results TP=1 python -u bench.py cpu-old-off cpu-new-off cpu-new-on cpu-old-on lo-old-on lo-new-on
```

For a separate two-device run, put wrap.py on PYTHONPATH, append `from wrap import install` and `install(MiniMaxH3Pipeline, _dit_cpu_rank_world, torch)` at module end in pipeline_minimax_h3.py in both copies. Set TRACE to a unique output prefix per arm. Run each flag-on arm separately with two visible devices and TP=1. Expect the sentinel LAB_PROBE_FINISHED on the first request and five rows in each rank file.

## LO repeats

Same settings, independent starts. Request 0 is warmup. Both repeat sets match the same MP4 hash on all eight outputs each, for 40 matching files overall.

|Order|Old HTTP s|New HTTP s|Sampled max MiB old/new|
|---|---:|---:|---:|
|[Old first](r10.csv), [shared device](r10-hbm.csv)|82.205 ± 21.300|69.345 ± 0.086|85210 / 25011|
|[New first](r11.csv), [similar HBM](r11-hbm.csv)|70.022 ± 0.522|69.780 ± 0.628|24998 / 24998|

The reverse-order run avoids the large HBM imbalance seen in the first two runs. The difference was smaller than each arm's sample SD. These short runs do not establish a speedup.
