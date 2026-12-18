# MiniMax-H3 validation after updating #10169

[Base 5b4685dcf](https://github.com/vllm-project/vllm-omni/commit/5b4685dcf6880e1525385fe9d799378b1fa715d1) and [head 1d853015b](https://github.com/xdlsy/vllm-omni/commit/1d853015b2f494c057e52dbf083ab44db2afd51c). Both used the [same compatibility and telemetry patch](lab.patch) for the vLLM 0.34 chat import, unused paged KV path, unavailable Eagle kernel, older indexed gate API and NPU allocator counters. File hash checks against both archived revisions found only those five changed source files. The two-rank probe uses additional instrumentation described below.

## Full generation

Two concurrent single-device servers on the same host, one per offload mode. Each mode used a fixed Ascend 950DT device and separate server starts in the order on, base, off. Compare arms within each mode. The runs share host resources. One start per arm cannot establish repeatability across restarts or rule out drift.

BF16 MiniMax-H3 FL2VA serving T2VA, TP1/USP1, single-rank tiled VAE, Flash Attention, 1344 × 768, 24 fps, 5 seconds, four steps, seed 1101. [Input](request.json) and [raw measurements](measurements.csv). Each arm has two warmups followed by five timed requests. Latency includes the full synchronous localhost HTTP response and instrumentation. PyTorch NPU peak counters reset before execution with device synchronization at both boundaries. Report the maximum of each counter over the five timed samples, excluding startup. The wait for counter files is outside the timer.

All 42 responses have the same SHA-256. [The sample](sample.mp4) decoded fully with FFmpeg. H.264 has 124 frames at 24 fps and lasts 5.1667 s. AAC lasts 5.175 s. Both start at zero. This checks byte identity for one prompt and seed. No perceptual assessment or comparison across device counts is implied.

### Reproduction

1. Create a private scratch tree as in the scripts. Extract each revision's vllm_omni under u9base and u9, respectively. Apply lab.patch to both. Adjust paths and visible devices to your allocation.
2. Mount MiniMax-H3 at /models/MiniMax-H3. Use the single minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors adapter from lightx2v/Minimax-h3-Turbo revision ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e. Run merge2.py once on a private copy. It verifies SHA-256 and applies all 312 pairs.
3. Create u9single. Run `python3 cpu.py cpu-on cpu-base cpu-off` and `python3 lo.py lo-on lo-base lo-off` concurrently. The base receives no extra flag. The head uses device-side hidden states in both arms.
4. Run `ffmpeg -v error -i sample.mp4 -map 0:v -map 0:a -f null -` and compare the hashes in measurements.csv.

## Validation limits

Two-rank full generation encountered EI0006 socket timeouts in HcclAllGather during DiT denoising on both base and head. A separate communication port on base and an AIV retry on head did not complete. Those attempts produced no video or timing samples. The root cause remains undetermined.

## CPU

The post-push run passed 583 tests with 16 skipped and 10 deselected. With devices hidden, lab_sdpa.py selects SDPA for five Qwen constructor tests. CUDA was not tested.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ASCEND_RT_VISIBLE_DEVICES=-1 python3 -m pytest -o addopts= -p pytest_mock.plugin -p lab_sdpa -q --tb=short --disable-warnings tests/diffusion/models/minimax_h3/test_encoder_weight_transfer.py tests/diffusion/models/minimax_h3/test_hidden_device.py tests/diffusion/offloader/test_module_residency.py tests/diffusion/offloader/test_sequential_backend.py tests/diffusion/models/minimax_h3/test_minimax_h3_offload.py tests/diffusion/models/minimax_h3/test_minimax_h3_contract.py tests/diffusion/models/qwen_image_21/test_decode_graph.py -m cpu
```

## Two-rank encoder check

Copy u9 and u9base to u9probe and u9baseprobe, respectively. In the scratch root, run prepare_probe.py once and put encoder_probe.py on PYTHONPATH in both copies. Create u9probeout and run `python3 tp2.py cpu-on cpu-base lo-on lo-base`. Each fresh server processes one request. The intentional H3_PROBE_STOP_AFTER_BROADCAST error stops the pipeline before denoising.

In [tp2.json](tp2.json) each arm lists ranks 0 and 1, each with hidden states and tags in that order. Each tensor entry contains shape, dtype and SHA-256 of contiguous CPU bytes. All eight rank outputs match for both tensors. This provides no TP2 end-to-end latency or video result.

## Four-rank smoke test

Create u9quadbench and run `python3 quad.py cpu-on cpu-base lo-on lo-base` with TP4/USP4. [Two head model-level outputs](quad.jsonl) matched each other. A baseline worker then exited with SIGABRT and the remaining arms did not run. Another process was observed on one device after the failure. Causality is unknown. No four-rank performance or cross-revision comparison is available from this run.
