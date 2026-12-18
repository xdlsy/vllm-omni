# MiniMax-H3 model-level CPU offload

## Error recovery at 44335332f

[probe_npu.py](probe_npu.py) uses a single Ascend 950DT and the real H3 pipeline, sequential hook, stager and bounded allocator cache. Small BF16 layers stand in for full checkpoint weights. The probe injects an exception after an NPU operation and spies on the actual cache policy. It checks exception identity, CPU weight pointer restoration and a successful retry. It does not measure physical memory returned by the allocator. See [before](before.txt) and [after](after.txt). Use the same compatibility patch as [the earlier E2E run](https://github.com/xdlsy/vllm-omni/tree/8439e8104fd408bc2824d7087ab07c6e298ed0fa). With one visible NPU run the probe separately in each checkout.

```sh
PYTHONPATH="$CHECKOUT" python3 -P probe_npu.py
```

[CPU regression](cpu-before.txt) and [suite after the fix](cpu-after.txt) use the seven-file pytest command and SDPA fixture from the earlier E2E run. The two new tests cover a working cache and an exception raised by the cache release itself.

## Historical five-arm ablation at 8618d60f5

All arms use model-level CPU offload and the same on-device hidden state path. A uses the plain hook. B stages immutable CPU masters. C adds packing to B. D adds bounded allocator cache retention to B. E enables both. A to B includes a change in transfer scheduling and the offload boundary. This comparison does not isolate D2H by itself.

Run `python3 stats.py` to regenerate [statistics](results.txt) and [samples](samples.csv) from the archived rank logs and JSON response records in progress. Times are milliseconds. Summary columns are count, mean, median and sample standard deviation. Pairwise rows show mean savings, descriptive 95% intervals from 10,000 paired bootstrap resamples and individual paired differences. Pairing uses loop block means and HTTP rounds. One service start does not capture between-start variability.

- Four Ascend 950DT devices, TP4, USP4, single-rank tiled VAE, BF16, T2VA 1344 × 768, 5 seconds, seed 1101, four steps. See [request](request.json) and [weight preparation](merge2.py).
- The probe holds both layouts and switches between them outside encoder timing. Five loop blocks per arm each have two warmups and eight timed calls. The first HTTP request contains the loop. Each arm has two HTTP warmups and five timed requests with positions rotated across rounds. HTTP timing includes instrumentation.
- Encoder samples take the maximum rank duration. A uses explicit unloading in the loop. For HTTP A adds the longest deferred encoder offload on each rank to the local encode time before taking the maximum. This is an estimate of stage cost. B through E unload within the context. No startup cost or host peak comparison is implied.
- All recorded hidden states share one hash. All 35 MP4 files match the [sample](https://raw.githubusercontent.com/xdlsy/vllm-omni/8439e8104fd408bc2824d7087ab07c6e298ed0fa/sample.mp4) by SHA-256.

For the ablation only, apply the supplied compatibility patch to a temporary copy of 8618d60f5. Place h3_probe.py under lo6/code and replace the call to self._encode_text_hidden after input distribution in pipeline_minimax_h3.py with the following.

```python
from h3_probe import run
hidden = run(self, ids, vision_kwargs, rank)
```

Adapt the lab paths and visible devices to your allocation, then run `python3 test.py ab-cpu-off >progress` in a fresh directory. The switch starts disabled and the probe selects the actual hook state per arm.
