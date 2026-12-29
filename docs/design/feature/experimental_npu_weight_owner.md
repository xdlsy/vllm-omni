# Experimental NPU weight owner for sequential diffusion candidates

Development branch only. No hardware, correctness or performance validation has been run.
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
  CPU buffers, non-native allocations or unsupported subclasses may block export.
- Another pipeline must implement ipc_structure_only=True, reproduce the registered
  tensor structure without reading payloads, and restore process-local initialization.
  The shared transport has no model-name dispatch. Unregistered tensors, storage
  views cached outside modules and custom post-load hooks require model review.
