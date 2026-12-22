# MiniMax-H3 NPU recovery probes

Revision e37dd62fcf9655d559877e2698e81d574ad207aa. Ascend 950DT, torch-npu 2.10.0.post7, vLLM 0.34.0 with lab compatibility adjustments. Both production files under test matched the candidate. These are isolated small-tensor probes. They exercise encode_prompt with real Gloo status exchange and HCCL output broadcasts, replacing input distribution and the encoder forward. TP1 runs the encoder on rank 0. TP2 runs it on both ranks and injects on rank 1. Internal encoder TP collectives are outside this test.

[Rank records](ranks.csv) include control, fault and retry in the same workers. On both fault types the peer identified the source rank and neither rank entered the output broadcast. The retry produced the expected hidden values and nonempty tags.

- [RMSNorm](rms.py) used a 5119-element gamma for 5120 features. Both ranks reported 561002 within 3 ms. This error was synchronous.
- [Stream timeout](timeout_probe.py) delayed the current NPU stream with an eight-second host callback. The encoder returned before the real CANN synchronization timeout 507046 at the publication boundary. Both ranks reported the failure after 5.008 s (TP1) or 5.010 s (TP2). Retry took 2.994 s or 2.993 s including the outstanding work.
- [Stager](stage2.py) used a small linear layer and a five-second callback. [Device synchronization timed out](stager.txt) after two seconds. The stager retained the device pointer, loaded state and storage. After the work drained, both direct offload retry and subsequent load restored CPU weights exactly and released device storage.

A separate unsignaled-notification attempt left rank 0 unable to publish in time. Rank 1 timed out in Gloo after 60.007 s. Recovery requires the failing rank to reach status exchange. A CPU fallback for _assert_async and an initial device-timeout setting that did not trigger an error were excluded. No full-model fatal fault recovery claim.

## Reproduction

Use fresh isolated workers with two allocated devices visible for the rank checks and one for the stager. Put the candidate tree on PYTHONPATH. Use a new output prefix for each invocation.

```sh
export GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=AI_CPU TASK_QUEUE_ENABLE=1
torchrun --standalone --nproc-per-node=2 rms.py 1 a
torchrun --standalone --nproc-per-node=2 rms.py 2 b
ACL_STREAM_TIMEOUT=5000 torchrun --standalone --nproc-per-node=2 timeout_probe.py 1 e
ACL_STREAM_TIMEOUT=5000 torchrun --standalone --nproc-per-node=2 timeout_probe.py 2 f
ACL_DEVICE_SYNC_TIMEOUT=2 ACL_STREAM_TIMEOUT=3000 python -u stage2.py
```
