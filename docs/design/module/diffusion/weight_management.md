---
title: Diffusion Weight Management
kind: module
status: draft
owners:
  - "@specture724"
  - "@david6666666"
  - "@yuanheng-zhao"
primary_code_paths:
  - vllm_omni/diffusion/weight_management/**
related_code_paths:
  - vllm_omni/diffusion/model_loader/construct.py
  - vllm_omni/diffusion/model_loader/hub_prefetch.py
  - vllm_omni/diffusion/registry.py
  - vllm_omni/diffusion/worker/diffusion_worker.py
  - vllm_omni/diffusion/worker/diffusion_model_runner.py
  - vllm_omni/diffusion/offloader/config.py
depends_on:
  - diffusion_runtime.md
  - offloader.md
validation_paths:
  - tests/diffusion/weight_management/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-12-15
---

# Diffusion weight management

The `vllm_omni/diffusion/weight_management/` package owns the unified startup
transaction, replica-wide coordination, implementation selector, error hierarchy,
and shared interfaces for the unified Loader, Host Weight Manager, and Offloader
(RFC #9536, startup RFC #9874 and loader RFC #9875).

## Structure construction and checkpoint reads

`StructureContext` is a process-wide, single-use context. Entering it installs
parameter registration and module transfer hooks. Registered parameters retain
their identity, ties and attributes on the meta device. Buffers remain real.
Constructors can still allocate temporary tensors before registration.
The unified loader rejects vLLM `SharedWeightParameter` before registration,
including on meta. Its separately stored partitions are invisible to the
catalog and writer. Use the legacy backend for models requiring this container.
Nested constructors must reuse the outer context. Enter after worker creation.
Do not hold a context across fork. On platforms with `os.register_at_fork`,
the child restores inherited hooks and starts without an active context or
trusted reader scope.

`seal()` restores module hooks while keeping the checkpoint read guard active.
Previously captured module methods follow the current construction phase.
Retained readers, handles and slices use the active startup’s trust scope.
Readers may inspect safetensors headers. Only a thread inside `trap.trusted()`
may read checkpoint payloads through the guarded APIs. Call `check_violations()`
at phase boundaries to catch reads even when a constructor swallowed the
original exception. `close()` restores hooks, releases the context and returns
up to 64 recent blocked reads (API, caller location, thread ID and status).
Allowed calls are not logged. Cleanup preserves the original exception.

An import can bind a reader during module creation and change it during
execution. The guard tracks the final reader, preserves unrelated assignments
and deletions, and hands off execution to the active guard if a new startup
begins while the module is being created.

Outside a context the guard does not restrict reads. Inside it, the guarded
APIs and their module-level aliases include the following.

- `torch.load`, `torch.serialization.load` and, during construction, real
  tensors passed to `nn.Module.load_state_dict`.
- `safetensors.torch.load` and `load_file`. Both `safetensors.safe_open`
  and `safetensors.torch.safe_open` permit `keys`, `metadata`, `offset_keys`
  and slice shape/dtype inspection. `get_tensor`, `get_tensors` and indexing
  the result of `get_slice` require trust.
- `from_pretrained` on Transformers `PreTrainedModel` and `_BaseAutoModelClass`,
  Diffusers `ModelMixin` and `DiffusionPipeline`, and `from_single_file` on
  `FromOriginalModelMixin`, including subclass overrides.

The guard cannot prevent arbitrary file I/O.

See `tests/diffusion/weight_management/loader/test_context.py`,
`test_context_gpu.py` and `test_trap.py` for lifecycle and read enforcement.

### Source declarations and native preflight

Model constructors use `build_component()` to dispatch one factory. During
unified construction, `declare_weights()` records ordered `WeightSource` and
`BufferSource` selections in the active context. Each module can register
once. A nested weight declaration owns its subtree even when another path
aliases it. A buffer source names one registered nonpersistent meta buffer.
Custom writers are recorded for the write stage. Closing the context releases
declarations and inspected checkpoint metadata.

Pipeline sources keep the first matching file pattern selected by the
pipeline resolver. Explicit `WeightSource.files` combines the files matched
by all its patterns. Both apply tensor-name filters before conversion. The
reader preserves source precedence within each pipeline namespace and uses
the longest matching prefix for converted names.

`hf_component()` creates a supported model from its configuration. It checks
the resolved class and installed library versions against the registered
rule table before construction. The initial table covers
`transformers.UMT5EncoderModel`. Generated tables are drafts. Validate
the dtype, key mapping, ties and conversions against a local checkpoint
before registering one. Legacy calls retain the original factory and arguments.
With `local_files_only=True`, repository IDs resolve to an existing cached
snapshot for the requested revision, without network prefetch. A missing
snapshot fails preflight. A cache directory is local to the worker and does
not contribute to the shared checkpoint identity.

Use `inspect_checkpoint()` to select a structure from local layout metadata.
Safetensors inspection reads the length and JSON header. Torch inspection
uses a ZIP checkpoint, memory mapping, `weights_only=True` and fake tensors.
Select a nested Torch state mapping explicitly with `nested_key`. The
reader checks file identity, modification time and size again at preflight
and before consuming values. The inspected path retains its symlink name
so changing the target also triggers this check.

`UnifiedLoader.build_structure()` builds a registered or custom pipeline,
checks parameter and buffer state, records the component catalog and seals
construction. `preflight()` returns the expected manifest, per-component
content identities and a lazy reader. A copy into a meta destination skips
payload reads. Real consumers can request slices before copying into their
destination. Close the loader after consumption, including on failure.
Cache reclamation waits for a later read or closure and only advises full
pages inside selected storage ranges. Torch views already carry their
storage offset. Transient memory accounting only includes real storage.
The startup factory, destination writer and finalization are separate
integration steps. This stage does not enable end-to-end unified startup.

See `test_construct_api.py`, `test_hf_entry.py`, `test_reader.py`,
`test_reader_scheduling.py`, `test_checkpoint_formats.py` and
`test_torch_sources.py` under `tests/diffusion/weight_management/loader/`.

## Backend selection and runtime ownership

The `weight_backend` configuration field selects a `WeightBackend` and
defaults to `legacy`. The process selector tracks worker ownership
independently of the active model.

A successful unified startup returns a `WeightRuntime`. The runner owns it
until `close_weight_runtime()` releases the model, catalog and offload runtime.
Startup errors derive from `WeightManagementError` and use the
`[weight-management]` prefix. The existing rendezvous keys are unchanged.

## Component ownership and tensor manifests

`declare_components()` describes component roots on a pipeline. In the absence
of declarations, `build_catalog()` uses the pipeline's discovery methods and
conventional module attributes. It walks parameters and buffers, carves nested
roots out of their parents, and groups aliases of the same tensor. A rank with
no local tensors for a component omits that component from its entries.

Tensor sources follow object identity across aliases. Quantization must cover
all bindings of a replaced tensor. Repeated blocks and fixed adapter targets
belong to their declaring component after carving. An explicit LoRA scan
root can span multiple owners without taking ownership of their weights.

Call `require_complete()` before allocation to reject missing or ambiguous
owners and incompatible dtypes together. `catalog(pipeline)` retrieves the
registered catalog. In unified mode, component and repeated-block queries
use that catalog. In legacy mode they evaluate the caller's original callback.
The registry uses weak keys so its lifetime follows the pipeline. Pipelines
must support weak references, as standard `nn.Module` instances do.
A catalog is a snapshot. Call `invalidate_catalog(pipeline)` before structural
edits outside planned loading, then rebuild it. Each `build_catalog()` retires
the previous snapshot before validation, preserving component declarations.
A retired catalog cannot produce a new expected manifest.

Aliases require the same tensor object. Distinct views sharing storage have
separate records. All source paths for an object must agree on its binding.
Quantization outputs must name the canonical replacement module. An FP8 weight
and its FP32 scale can coexist. `require_complete()` checks reported dtype
violations, without requiring a uniform component or tensor-kind dtype.
Layout digests sort entries by canonical name and use the qualified PyTorch
dtype spelling, such as `torch.float8_e4m3fn`.

`expected_manifest()` describes the layout before allocation. A strided
tensor's storage span includes gaps and is zero for an empty dimension.
Write groups describe which tensors must be written together. Digests compare
metadata without reading tensor payloads. A `FinalManifest` also carries live
tensor references and cannot be serialized.

See `tests/diffusion/weight_management/loader/test_catalog.py`,
`test_query_api.py` and `test_manifest.py` for ownership, lookup and layout cases.

## Candidate invariants

### WM-INV-001: Explicit ownership chain

**Rule:** Host storage and runtime resources have a single owner at every
startup phase (`Election -> HostStorage -> LoadTransaction -> OffloadRuntime`)
and are released locally without collectives on failure or shutdown.

### WM-INV-002: Coordinated replica failure

**Rule:** Any rank failing before a confirmation point reports its error summary
at the next round so all replica ranks fail together within bounded timeout.

### WM-INV-003: Coexistence isolation

**Rule:** Legacy mode remains unchanged until release gates pass; new unified
branches must be registered under
`tests/diffusion/weight_management/coexistence/sites/` without expanding frozen
allowlists.

## Offload policy and legacy translation

`weight_management/policy.py` parses a preset or a policy document into
immutable selectors. This API operates on explicit inputs. It does not
activate a backend, allocate weights or change the CLI defaults.

Across sources, a non-null preset or document replaces the lower choice.
A null policy key leaves that choice in place. Use the preset `none` to
disable offload explicitly. This differs from a null component in a document.

For example, the following document selects module offload for DiT components
and excludes the component named `auxiliary`.

```json
{"components": {"dit": {"mode": "module"}, "auxiliary": null}}
```

`resolve_selection()` applies name overrides before role defaults and preserves
declaration order. A named setting replaces the entire role setting. Local
unmatched keys are returned to the caller for replica-wide validation.
Malformed documents raise `ConfigError`. Incompatible component selections,
including HSDP-managed components, raise `PlanningError`.

The legacy offloader and policy translator share the structured config parser
in `diffusion/offload_config.py`. Legacy imports remain available from
`offloader.config`. Legacy distributed resident counts are resolved once the
pipeline class is known, including inherited resident paths. See `tests/diffusion/weight_management/policy/` for
precedence, translation and schema checks.

The [JSON schema](../../../user_guide/diffusion/diffusion-offload-policy.schema.json)
describes policy documents. The runtime parser also enforces Python integer
types for counts, where JSON Schema accepts integral floats.
