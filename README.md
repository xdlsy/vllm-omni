# MiniMax-H3 encoder timing

Base 5b4685dcf vs PR f5a329e46 (runtime and tests identical to 1d853015b). Both use the [same lab patch](lab.patch) for compatibility with vLLM 0.34 and allocator counters. Ascend 950DT, BF16, stock MiniMax-H3 FL2VA weights without an adapter. [T2VA request](request.json), 1344 × 768, 24 fps, 5 s, seed 1101, four denoising steps with flow shift 12. This short run checks timing and consistency only. It cannot establish generation quality, or be pooled with the single-card Turbo run.

## TP4/USP4

One fresh server per arm, model-level base then enabled, LO enabled then base. One warmup and five measured requests per server. Each request runs to completion including audio and video. [HTTP samples](http.jsonl) include the full response and instrumentation. All 24 responses have identical SHA-256. FFmpeg decoded both tracks in [one example](cpu-on-1.mp4).

[Measurements](measurements.csv) include all four ranks. Index 0 is warmup. The HTTP measurement repeats for each rank of the same request. [Analysis](analyze.py) selects the rank with the longest local window per request and uses that rank for all phases to preserve additivity. Results are mean ± sample SD across requests. The rank can vary and collective waits can shift time between setup and encoding.

[Instrumentation](stages.py) synchronizes the local NPU before each timestamp. Setup starts on entry to _encode_text_hidden and ends on entry to encode_ids. Encode includes the return placement. Gap runs from that return to the first encoder offload call, which can occur later under sequential offload. Offload measures SequentialOffloadHook._to_cpu for this encoder or offload_to_cpu for LO through synchronization. The sum is the local window to completed release. It includes scheduling, synchronization and other work in the gap and does not measure DMA alone.

To reproduce in an isolated scratch directory, copy the two patched runtime trees into t10base and t10. Put stages.py inside both trees and append these lines to each pipeline_minimax_h3.py.

```python
from stages import install as _install_times
_install_times(MiniMaxH3Pipeline, MiniMaxH3Qwen3VLEncoder)
```

Adapt paths and device IDs in base_model.py to the allocation. Create t10bench and run `python3 base_model.py cpu-base cpu-on lo-on lo-base`. Save only JSON array lines from stdout as http.jsonl. Run analyze.py alongside the four per-arm directories.

| TP4 arm | Setup ms | Encode ms | Gap ms | Offload ms | Window ms | HTTP s |
|---|---:|---:|---:|---:|---:|---:|
| Model base |818.01|46.26|58.86|855.16|1778.29 ± 17.16|34.955 ± 0.311|
| Model on |815.88|145.96|0.04|11.17|973.05 ± 9.54|34.158 ± 0.273|
| LO base |36.43|337.24|0.03|29.84|403.54 ± 0.99|27.400 ± 0.333|
| LO on |37.32|502.69|0.03|4.68|544.72 ± 1.06|27.592 ± 0.318|

Model-level HTTP time fell 2.28%. LO offload was faster but encoding was slower and HTTP time rose 0.70%. One server start per arm limits attribution. No repeatable LO end-to-end gain is established.

## TP2 LO encoder probe

Copy t10 and t10base to t10probe and t10baseprobe. Copy probe/encoder_probe.py into both. Run probe/prepare.py once from the scratch root, create t10probeout and run `python3 probe/test.py lo-off1 lo-on1 lo-base lo-on2 lo-off2`. An intentional exception immediately after broadcast stops each request before denoising. Run analyze_probe.py in probe/ to summarize raw files.

All 80 rank outputs matched for both tensors. Each row uses seven measured requests after one warmup, in launch order. Off and on use the same PR revision. These are separate starts on the same two devices. The base is contextual and excluded from the two comparisons.

| Arm | Window ms | Encode ms | Offload ms |
|---|---:|---:|---:|
| Off 1 |619.23 ± 1.27|523.27|42.76|
| On 1 |583.63 ± 9.40|522.86|4.34|
| Base |621.21 ± 3.79|525.81|42.39|
| On 2 |739.77 ± 3.08|673.33|4.57|
| Off 2 |783.41 ± 9.63|674.86|47.81|

Within adjacent pairs the window shrank by 5.75% and 5.57%. Absolute encode time shifted for both settings between pairs. This does not identify the cause of the TP4 variation or establish TP2 full-generation latency.
