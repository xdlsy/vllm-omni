# Experimental NPU weight owner for sequential diffusion candidates

Development branch only. A single-device Wan smoke test is described below. Other configurations are unverified.
Base commit f03a15bf3 from upstream PR #13267 supplies StructureContext and the read trap.
This branch uses those construction primitives with legacy runner startup. It does
not migrate Wan to the complete unified writer, host storage or offloader.

## Process model

Launch the owner from a stable checkout. It uses the regular DiffusionWorker loader
once and retains the final pipeline. It has no generation endpoint. A candidate
process builds its own pipeline from its own Python source and model configs.
The socket transports metadata and one-use NPU IPC handles. Only the registered
parameters share the original allocations during inference. Registered buffers
are cloned into private storage. Runtime objects and workspaces remain private.

Use a trusted Linux environment, the same physical NPU, the same immutable local
model directory and matching dependencies in each process. Use one eager rank,
default load format, legacy startup and the native NPU allocator. The candidate
must not change parameter values or their interpretation. The first adapter is
the full Wan22Pipeline, including UMT5, VAE and the configured transformer(s).

## Intended invocation (unverified)

In a dedicated owner shell, use a short, unique socket path and a private directory.

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export MODEL=/models/Wan2.2-TI2V-5B-Diffusers
export RUN_DIR="$(mktemp -d)"
echo "$RUN_DIR"
python -m vllm_omni.diffusion.weight_management.ipc_owner \
    --model "$MODEL" --socket "$RUN_DIR/weights.sock" --dtype bfloat16
```

After the ready message, set RUN_DIR to the printed directory in the candidate
shell. Set MODEL to the same absolute path. Use the candidate source checkout
and scope the variable to the candidate command only.

```bash
PYTORCH_NPU_ALLOC_CONF=expandable_segments:False \
VLLM_OMNI_EXPERIMENTAL_WEIGHT_SOCKET="$RUN_DIR/weights.sock" \
vllm serve "$MODEL" --omni --enforce-eager --dtype bfloat16
```

Stop the candidate gracefully and wait for the owner to log the matching release
before launching the next candidate. Stop the owner last. Without the socket
variable, a new candidate uses ordinary loading. Stop the owner first if memory
is needed for a full reload. No automatic fallback or scheduler is installed.

## Boundaries

- The candidate and owner compare file metadata, model identity, tensor names,
  parameter/buffer roles, shapes, dtypes, strides, object aliases and device UUID.
  Metadata is not a content hash. Matching layouts cannot establish identical
  initialization semantics. Rebuild after checkpoint or weight processing changes.
- Parameters are writable through IPC. In-place edits, training, dynamic LoRA,
  quantization, graph capture, sleep, offloading and multiple ranks are outside
  the experiment. For suspected writes, discard the owner before another run.
- After uncertain transfer or disconnect the owner holds the allocation and
  stops dispatching. Stop the candidate first, then terminate and recreate the
  owner. A lost receipt cannot safely be treated as a confirmed release.
- The codec requires supported ND/NCHW device allocations and runtime UUIDs.
  The owner repacks contiguous zero-offset NCDHW tensors into ND once and keeps
  the originals. Distinct views sharing the storage are rejected. This adds
  memory proportional to the affected weights (about 234 MiB on the test model).
  CPU buffers, non-native allocations or unsupported subclasses may block export.
- Another pipeline must implement ipc_structure_only=True, reproduce the registered
  tensor structure without reading payloads, and restore process-local initialization.
  The shared transport has no model-name dispatch. Unregistered tensors, storage
  views cached outside modules and custom post-load hooks require model review.

## Optional standby interpreter

A supervisor can run the installed `ipc_standby.py` by absolute path with a
private directory argument. Start at most one while the service starts.
It imports torch, torch_npu, vLLM, transformers and diffusers, then publishes
`ready.json` with its PID and preload duration. It checks for premature Omni
imports and NPU initialization before readiness and again before dispatch.

Send one newline-delimited JSON object on stdin with the resolved Python CLI
`argv`, log `directory`, environment overrides in `env`, and the parent of
the candidate package in `source`. Use a trusted local CLI matching the same
Python interpreter. The process becomes the service in place. Child processes
need the candidate path in PYTHONPATH too. Close stdin to abandon an idle
standby. This protocol does not preload a model, an HTTP listener or an NPU
context. It is unsuitable for replacing the preloaded dependencies.

On clean release the owner atomically replaces the socket's sibling
`.released` file with the confirmed session ID. A supervisor must check that
specific ID before reusing the owner. A stale file or EOF is insufficient.

## Single-device smoke test

On one Ascend 910B3, a local Wan 1.3B pipeline with BF16 eager execution
generated a 128 x 128 five-frame clip in two denoising steps (seed 42).
The first fresh process replaced the self-attention QKV split with slices.
A second process used the original split. Both attached to the same owner,
executed the instrumented method 60 times each and matched a saved native
output exactly. The test used DiffusionWorker directly, without HTTP serving.
The older test image needed compatibility edits for unused KV planning and
multi-rank imports. These edits are outside this branch. The smoke test does
not establish quality across workloads or an end-to-end service speedup.
