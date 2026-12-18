# MiniMax-H3 layerwise offload ablation

Historical experiment for [PR #18](https://github.com/xdlsy/vllm-omni/pull/18) at [8618d60f5](https://github.com/xdlsy/vllm-omni/commit/8618d60f5c7f5012050a6106bb68b254f62be603), before packing was removed. All arms use ordinary LO and the same NPU hidden-state path. A disables both changes, B packs only, C retains bounded allocator cache only and D uses both. The probe checks the number of groups (28 or 5) and cache selection. Both CPU layouts are built ahead of time, so these results cover steady state only.

Run `python3 stats.py` here to reproduce [the summary](results.txt) and [per-sample measurements](samples.csv) from four rank logs and the HTTP response records in `progress`. Times are in ms. Each encoder sample is the maximum synchronized load, encode and offload duration across four ranks. The summary reports count, mean, median and sample SD. Pairwise rows show mean savings, a descriptive 95% paired bootstrap interval (10,000 resamples) and individual paired differences. Loop samples pair by block mean. HTTP samples pair by round. A single server start does not measure between-start variation.

- Four Ascend 950DT devices, BF16, TP4, USP4, single-rank tiled VAE. T2VA 1344 × 768, 5 s, seed 1101, four steps. See [request](request.json) and [weight preparation](merge2.py).
- Independent encoder loop runs four blocks per arm with four warmups and twelve measured calls per block. The first HTTP request includes the loop. Of eight interleaved HTTP requests per arm, the first two are warmups. The instrumentation and layout switch are included in HTTP latency. Compare arms within this run only.
- All hidden-state hashes match. All 32 MP4 responses match [this sample](https://raw.githubusercontent.com/xdlsy/vllm-omni/8439e8104fd408bc2824d7087ab07c6e298ed0fa/sample.mp4) by SHA-256.

To repeat the experiment use a temporary checkout of the historical revision with the supplied compatibility patch. Follow the paths in test.py and adjust devices to your lease. Place h3_probe.py in lo5/code. In pipeline_minimax_h3.py immediately after distributing the encoder inputs replace the call to self._encode_text_hidden with the following.

```python
from h3_probe import run
hidden = run(self, ids, vision_kwargs, rank)
```

Run `python3 test.py ab-lo-on >progress` in a fresh lab directory. The archived progress file contains just the JSON response records.
