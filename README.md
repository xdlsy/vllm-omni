# MiniMax-H3 on four Ascend 950DT devices

Compare 5b4685dcf6880e1525385fe9d799378b1fa715d1 (base) and bf7d546bad702f9ea6eaf6e3b8bf8bde6693eafc (encoder_weight_transfer off/on). BF16 stock weights, TP4 text encoder, USP4, tiled VAE, T2VA [request](quad3/request.json), synchronous HTTP including video retrieval. Each configuration has two fresh starts in reverse order, each with two warmups and five timed requests. See [per-start results](quad3/summary.csv), [rank measurements](quad3/samples.csv) and [HTTP records](quad3/http.jsonl). Mean ± sample SD over ten timed requests. Phase times use the rank with the longest synchronized encoder window per request.

|Mode|Release ms|Load through release ms|HTTP s|
|---|---:|---:|---:|
|CPU base|675.51 ± 18.26|1500.68 ± 24.52|33.668 ± 0.132|
|CPU off|652.68 ± 17.93|1522.79 ± 53.82|33.801 ± 0.305|
|CPU on|11.16 ± 0.36|789.26 ± 10.57|32.835 ± 0.438|
|CPU on with injected failure|11.11 ± 0.23|1617.57 ± 8.86|33.319 ± 0.123|
|LO base|31.16 ± 6.31|412.54 ± 9.48|26.719 ± 0.202|
|LO off|30.72 ± 3.95|375.92 ± 40.30|26.876 ± 0.278|
|LO on|4.60 ± 0.14|312.82 ± 2.82|26.784 ± 0.250|

LO saves 63.10 ms in the encoder window against flag off, about 0.23% of the request. HTTP timing varies by start. LO on was 256 ms faster in round one and 71 ms slower in round two versus off. The base comparison also includes the hidden-state path change.

All [98 hashes](quad3/hashes.txt) match within this test. Seven MP4 samples (request 2 of each first start) decode with FFmpeg. [Media metadata](quad3/media.json) shows zero audio and video start times. This single seed and four-step run checks equivalence only. Each rank retained 752/752 pinned groups normally and 0/752 after injecting a second allocation failure in both CPU fail starts. No physical host OOM was induced.

Run from quad3 with Python 3 to regenerate the CSVs and pooled HTTP figures.

```sh
python3 ../summarize.py
python3 ../pooled.py
```

Lab environment uses vLLM 0.34.0, torch-npu 2.10.0.post7, MindIE-SD 3.3.3, HCCL_OP_EXPANSION_MODE=AIV and loopback sockets. Both trees use [lab.patch](lab.patch) for compatibility and probes, including the indexed Triton RMSNorm import, four-argument indexed gate and an unused paged-KV guard. See stages.py and base_model.py for instrumentation. Only complete starts are included. An interrupted LO baseline warmup and a driver allocation failure during CPU off startup required restarts. The separate eight-device attempt hit a DiT pinned allocation failure and is excluded.
