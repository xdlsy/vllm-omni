# Direct merge-base comparison

The baseline is 5b4685dcf6880e1525385fe9d799378b1fa715d1 with no encoder option. The candidate is e37dd62fcf9655d559877e2698e81d574ad207aa with encoder_weight_transfer enabled. These arms include all PR changes. See the [separate flag control](../quad/README.md) for the incremental effect at the candidate revision.

Use the four-device [setup](../quad/README.md), with HCCL_OP_EXPANSION_MODE=AIV, and unpack the merge base under base instead of old. Apply the same lab patches and run [instrument.py](instrument.py) in the run directory before starting the servers. Use cpu-base-off and cpu-new-on for model-level offload, lo-base-off and lo-new-on for layerwise. Keep all comparisons within the same protocol. The synchronized phase probes can affect overlap. Each arm uses a fresh start, one excluded warmup and three timed HTTP responses. All arms use the same stock BF16 T2VA [input](request.json), seed 1101, 4 steps, 1344 × 768, 124 output frames at 24 fps and AAC audio. No autoregressive token generation.

[HTTP records](requests.csv), [per-rank allocator peaks](ranks.csv), [individual phase times](phases.csv), [MP4 hashes](hashes.txt) and [decoded stream properties](media.json). Times are milliseconds on rank 0 for model internals. End-to-end includes the entire HTTP response. The worker streams VAE decoding and MP4 muxing together inside decode_to_mp4, so those times cannot be separated. The API receives pre-encoded bytes. Its additional encoding time was logged as 0.00 ms. The single diffusion stage has no inter-stage handoff. forward_other is forward minus the three named subcalls. http_remaining is end_to_end minus forward and postprocessing, including scheduling, transport and client overhead. Percentiles are computed independently per row from the three warm requests. The maximum is P100. Sum the component times per request before calculating percentiles.

|ms, P50 / P100|cpu-base-off|cpu-new-on|lo-new-on|
|---|---:|---:|---:|
|end_to_end|34161.295 / 34580.501|32596.832 / 32701.471|26498.920 / 26690.820|
|forward|34050.659 / 34261.355|32520.786 / 32642.899|26432.635 / 26445.477|
|encode_prompt|802.217 / 808.704|783.837 / 787.636|308.932 / 316.441|
|diffuse|18361.095 / 18492.100|17385.408 / 17433.840|14472.843 / 14522.983|
|decode_to_mp4|14906.887 / 14954.476|14419.847 / 14455.193|11515.748 / 11608.632|
|forward_other|6.076 / 6.268|4.368 / 5.375|6.109 / 127.603|
|_minimax_h3_post_process|0.008 / 0.010|0.010 / 0.017|0.010 / 0.011|
|http_remaining|115.767 / 319.139|76.036 / 80.274|53.433 / 258.175|

[Model-level baseline](cpu-base-off-1.mp4) and [candidate](cpu-new-on-1.mp4) averaged 34.284 ± 0.258 and 32.609 ± 0.087 s. The 4.89% difference is not attributable to the encoder alone. Diffusion and VAE/MP4 timings also moved. Allocated and reserved peaks, output hashes, step counts and frame counts stayed unchanged. The [LO candidate](lo-new-on-1.mp4) is a standalone observation. Its merge-base run failed during driver allocation and is excluded. No base-to-head LO speedup is claimed. The complete LO flag comparison is in the separate four-device table.
