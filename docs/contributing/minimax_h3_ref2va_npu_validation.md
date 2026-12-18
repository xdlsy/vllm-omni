# Validating MiniMax-H3 Ref2VA on Ascend

Start with the [Ref2VA serving guide](../user_guide/diffusion/minimax_h3_ref2va_npu.md).
Record the vLLM-Omni revision, device mapping, provider versions and operator
paths, model and adapter revisions, weight hashes, and ordered reference
inputs. Keep the seed, sampling settings, and inputs fixed.

## Record and replay a DiT step

Use a dedicated development server and an absolute, private output directory
that every worker can access. Add `minimax_h3_dit_replay` to the start-up
`--additional-config` alongside the serving options. `step` is one-based.
Run the same single-output request once per server configuration.

For a baseline run at step 4, use:

```json
{
  "minimax_h3_dit_replay": {
    "action": "record",
    "step": 4,
    "output_dir": "/path/to/validation/reference"
  }
}
```

For a candidate run on the same rank and logical-device mapping, start the
candidate service with:

```json
{
  "minimax_h3_dit_replay": {
    "action": "replay",
    "step": 4,
    "reference_dir": "/path/to/validation/reference",
    "output_dir": "/path/to/validation/candidate"
  }
}
```

Each rank writes a separate `step-4/rank-N/receipt.json`. Replay verifies
the source files' SHA-256 digests and the current request's token layout
before using the recorded inputs. A snapshot I/O failure on any rank stops
replay across its DiT group. Use records produced by your own
validation run. Use a fresh output directory for each run.

Compare the video and audio `exact`, `max_abs`, and `rms` values on all eight
ranks. For data-movement changes, check bitwise equality. For changes to
arithmetic, define tolerances before the run and record the observed errors
per rank and modality.

## Measure latency and capture traces

Warm up the server, then time several identical synchronous responses.
For a comparison, interleave baseline and candidate runs with the same
devices, software stack, and inputs. Use services with replay disabled.
Record the whole response time and the generated stream metadata.

Start a separate profiling service with the shared
[online profiling configuration](profiling.md#start-the-server).
Start profiling, submit one Ref2VA request, and stop profiling to flush the
per-worker traces. Use the device traces to inspect DiT execution,
collectives, and host-to-device copies. Use the timing runs for latency.

## Historical reference run

The 2026-12-10 snapshot based on commit `1b32c18c16d65e08d79ccfaeb13cb023d387537b`
ran on eight Ascend 910B4-1 devices. The 1344×768 request produced 243 frames
at 24 fps and stereo AAC. The separate timing request took 82.236 seconds,
with a maximum step 4 device time of 7.848 seconds. A separate eight-rank
profile recorded one step 4 marker and 852 LaserAttention calls per rank.
These measurements describe the archived implementation. Re-run accuracy,
latency, and memory checks for the current file-backed streaming and Laser
paths on the target software stack.

The historical server used CANN 9.3.0, `torch_npu` 2.10.0.post7, Ascend Triton
3.6.0.post2, MindIE-SD 3.3.3 with the Laser payload, and a custom FLA-NPU VDN
build. The adapter used `stage-dmd-step-250` from OpenVDN revision
`2ce18deb1d1c6b115d6bb3732f3750fdbac95173`.

The historical request used an image followed by a video as its references.
Use these digests to identify the archived request inputs.

| Input | SHA-256 |
| --- | --- |
| Prompt | `2278587b96425535cb74a71921d50c86f5ecba1fa76d46588b7dc97afc1806a5` |
| Reference image | `bcefe867688d33da51b19613f596ff3d355fc1704f48af317b3ca129cd171d75` |
| Reference video | `162144992e61631d7e99f3269a89253563c4154d575b3af5ce020733d8573065` |

To verify a copy of the archived weights, run `sha256sum --check` with the
[weight manifest](../assets/minimax_h3_ref2va_npu_weights.sha256) from the
directory containing `model/`, `adapter/`, `fused/`, and `w8a8/`. For
newly generated overlays, record their own hashes and verify the tensor
names, shapes, dtypes, and values before treating them as equivalent.
