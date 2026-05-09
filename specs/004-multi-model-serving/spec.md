# Feature Specification: Multi-Model Serving

**Feature Branch**: `004-multi-model-serving`  
**Created**: 2026-05-09  
**Status**: Draft  
**Input**: Enable deterministic multi-model serving on a single RTX 5090 (32 GB VRAM) by replacing fraction-based KV cache allocation with absolute token budgets, adding per-model KV cache configuration to the registry, and building tooling to load/eval multiple models simultaneously.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Per-Model KV Cache Token Budget Configuration (Priority: P1)

As a developer managing GPU memory across multiple models, I want to configure
an absolute KV cache token budget per model in the registry so that memory
allocation is deterministic and reproducible regardless of available VRAM.

**Why this priority**: This is the foundational change that enables everything else.
Without deterministic KV cache sizing, loading multiple models simultaneously is
unpredictable — fraction-based allocation lets one model claim whatever VRAM is
free, starving models loaded afterward.

**Independent Test**: Can be fully tested by adding `kv_cache_tokens` to a
model entry in models.toml, running `just setup <key>`, and verifying the
generated config.pbtxt contains `max_tokens_in_paged_kv_cache` with the
configured value instead of a fraction-based allocation.

**Acceptance Scenarios**:

1. **Given** a model entry in models.toml with `kv_cache_tokens = 2048`, **When** I run `just setup <model-key>`, **Then** the generated tensorrt_llm config.pbtxt contains `max_tokens_in_paged_kv_cache: "2048"` and does not contain a non-empty `kv_cache_free_gpu_mem_fraction` value.
2. **Given** a model entry in models.toml without a `kv_cache_tokens` field, **When** I run `just setup <model-key>`, **Then** the system falls back to the existing fraction-based allocation behavior (backward compatible).
3. **Given** an already-built engine, **When** I change `kv_cache_tokens` in models.toml and re-run `just setup <model-key>`, **Then** the config.pbtxt is updated without needing an engine rebuild.
4. **Given** a `kv_cache_tokens` value, **When** the setup generates config.pbtxt, **Then** the `kv_cache_free_gpu_mem_fraction` parameter is set to empty or zero to prevent conflicts between the two allocation strategies.

---

### User Story 2 - Load Multiple Models Simultaneously (Priority: P2)

As a developer building multi-model pipelines (e.g., NSFW checker + categorizer),
I want to load multiple models into Triton at the same time so they can serve
requests concurrently without load/unload cycling.

**Why this priority**: Multi-model serving is the core use case this sprint
enables. It depends on deterministic KV cache sizing (P1) to ensure models
fit within the VRAM budget when co-resident.

**Independent Test**: Can be tested by loading two 7B-class FP8 models (or one
FP8 + one small FP16) with appropriate token budgets, then sending requests
to each model independently and confirming both respond correctly.

**Acceptance Scenarios**:

1. **Given** two models configured with token budgets that fit within 32 GB VRAM, **When** I run `just load model-a` then `just load model-b`, **Then** both models are loaded and serving in Triton simultaneously.
2. **Given** two models loaded simultaneously, **When** I send a chat request to either model, **Then** each model responds correctly without interfering with the other.
3. **Given** two models loaded, **When** I run `just unload model-a`, **Then** only model-a is unloaded and model-b continues serving normally.
4. **Given** a model's token budget is too large to fit alongside already-loaded models, **When** I attempt to load it, **Then** the system reports a clear error indicating insufficient VRAM rather than crashing or silently failing.

---

### User Story 3 - Registry Status Dashboard (Priority: P3)

As a developer managing multiple models, I want a single command that shows the
lifecycle state of every registered model so I can quickly see what's built,
set up, loaded, and responsive without checking each model individually.

**Why this priority**: With multiple models potentially loaded, visibility into
model state is essential. This is a quality-of-life tool that becomes critical
when managing multi-model scenarios but can be developed independently.

**Independent Test**: Can be tested by running `just registry-status` at any
point and observing a table showing each model's built/setup/loaded/responsive
state, verified against manual checks.

**Acceptance Scenarios**:

1. **Given** a mix of models in various states (some built, some set up, some loaded), **When** I run `just registry-status`, **Then** I see a table with columns for model key, built, setup, loaded, and responsive status.
2. **Given** a model that is loaded but not responding to health checks, **When** I run `just registry-status`, **Then** the model shows as loaded but not responsive.
3. **Given** no models are built or loaded, **When** I run `just registry-status`, **Then** all models show as not-built, not-setup, not-loaded.
4. **Given** the Triton container is not running, **When** I run `just registry-status`, **Then** built and setup states are still shown (from filesystem) but loaded/responsive columns indicate the server is unavailable.

---

### User Story 4 - Evaluate Specific Model in Multi-Model Environment (Priority: P4)

As a developer with multiple models loaded, I want to run evaluations against a
specific model without needing to unload others so I can benchmark models under
realistic multi-tenant conditions.

**Why this priority**: Extends existing eval commands to work correctly when
multiple models are co-resident. Builds on P2 (multi-load) and provides the
testing capability for the target scenarios.

**Independent Test**: Can be tested by loading two models, running
`just eval-latency <model-key>` against one of them, and confirming the eval
targets only that model while the other remains loaded and unaffected.

**Acceptance Scenarios**:

1. **Given** two models loaded simultaneously, **When** I run `just eval-latency model-a`, **Then** the evaluation runs against model-a only and produces valid results.
2. **Given** two models loaded simultaneously, **When** I run `just eval-throughput model-b`, **Then** the throughput test sends requests to model-b only.
3. **Given** eval results from a multi-model environment, **When** I view the result JSON, **Then** it includes metadata indicating which other models were co-resident during the evaluation.

---

### User Story 5 - KV Cache Token Budget Research (Priority: P5)

As a developer, I want to understand what KV cache token budgets are appropriate
for various model sizes and how token count affects throughput so I can make
informed configuration decisions.

**Why this priority**: Research enables good defaults and documentation. It
informs the token budget values used in all other stories but is not a blocker
for implementation — the mechanism works regardless of specific values chosen.

**Independent Test**: Can be tested by running a series of benchmarks at
different `kv_cache_tokens` values for one model, recording throughput/latency
at each level, and producing a summary of findings.

**Acceptance Scenarios**:

1. **Given** a loaded model, **When** I run evaluations at multiple token budget levels (e.g., 1024, 2048, 4096, 8192), **Then** I can observe and document how token budget affects throughput and latency.
2. **Given** research results, **When** they are documented, **Then** the documentation includes recommended token budgets for 7B-class models at batch_size=1 and trade-off guidance for memory vs. throughput.

---

### Edge Cases

- What happens when two models are loaded and the combined KV cache token budgets exceed available VRAM? The system should report a clear out-of-memory error at load time.
- What happens when a model with `kv_cache_tokens` set is loaded after a model using fraction-based allocation? The fraction-based model may have claimed unpredictable VRAM, making the outcome non-deterministic — this should be documented as an unsupported configuration.
- What happens if the user runs `just setup` on a model that is currently loaded in Triton? The setup should succeed (it writes files to disk) but the user should be warned that a reload is needed for changes to take effect.
- How does the system behave when Triton reports a model as loaded but it fails health checks? The registry-status command should distinguish between "loaded" (Triton API says loaded) and "responsive" (model actually answers inference requests).
- What happens if `kv_cache_tokens = 0` is set? The system should reject this as invalid configuration during setup.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The registry MUST support an optional `kv_cache_tokens` integer field per model entry in models.toml, specifying the absolute KV cache token budget.
- **FR-002**: The setup command MUST emit `max_tokens_in_paged_kv_cache` in the tensorrt_llm config.pbtxt when `kv_cache_tokens` is configured for a model.
- **FR-003**: When `kv_cache_tokens` is configured, the setup command MUST set `kv_cache_free_gpu_mem_fraction` to empty (disabled) to prevent conflicting allocation strategies.
- **FR-004**: When `kv_cache_tokens` is not configured, the setup command MUST fall back to existing fraction-based allocation behavior for backward compatibility.
- **FR-005**: The harness MUST support loading multiple models into Triton simultaneously, each with its own KV cache token budget.
- **FR-006**: The harness MUST support unloading individual models without affecting other loaded models.
- **FR-007**: The `just registry-status` command MUST display a table showing each registered model's lifecycle state: built, setup, loaded, and responsive.
- **FR-008**: The registry-status command MUST determine built/setup states from the filesystem and loaded/responsive states from the Triton server API.
- **FR-009**: Evaluation commands (eval-latency, eval-throughput, eval-vision) MUST continue to work correctly when multiple models are loaded, targeting only the specified model.
- **FR-010**: Eval result JSON MUST include metadata about co-resident models when running in a multi-model environment.
- **FR-011**: The setup command MUST validate that `kv_cache_tokens` is a positive integer when provided.
- **FR-012**: Changing `kv_cache_tokens` in models.toml and re-running setup MUST update the config.pbtxt without requiring an engine rebuild.

### Key Entities

- **Model Entry**: A registry entry in models.toml defining a model variant. Extended with optional `kv_cache_tokens` field specifying the absolute KV cache token budget for deterministic memory allocation.
- **KV Cache Token Budget**: An integer value representing the maximum number of tokens stored in the paged KV cache for a model. Controls GPU memory consumption independently of available free VRAM.
- **Model Lifecycle State**: The progression of a model through stages: registered → built → setup → loaded → responsive. Each state is independently checkable.
- **Config.pbtxt**: The Triton Inference Server model configuration file generated by the setup command. Contains runtime parameters including KV cache allocation settings.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Two 7B-class models can be loaded simultaneously on the RTX 5090 (32 GB VRAM) and both respond to inference requests without errors.
- **SC-002**: KV cache memory consumption is deterministic — loading the same model with the same `kv_cache_tokens` value always allocates the same amount of VRAM, regardless of what else is running.
- **SC-003**: `just registry-status` displays accurate lifecycle state for all registered models within 5 seconds.
- **SC-004**: Changing `kv_cache_tokens` and re-running setup updates the serving configuration without rebuilding the engine (under 30 seconds).
- **SC-005**: Eval commands produce valid results when targeting a specific model while other models are co-resident.
- **SC-006**: Recommended KV cache token budgets for 7B-class models at batch_size=1 are documented with supporting benchmark data.

## Assumptions

- The RTX 5090 has 32 GB VRAM, and the target workload is 7B-class models at batch_size=1. Larger models or higher batch sizes may not fit in multi-model configurations.
- Triton Inference Server supports loading multiple TRT-LLM models simultaneously within a single server instance (each with independent KV cache allocations).
- The `max_tokens_in_paged_kv_cache` parameter in TRT-LLM's Triton backend overrides fraction-based allocation when set — no additional configuration is needed to disable fraction-based mode beyond clearing the fraction value.
- Engine rebuilds are not required when changing KV cache token budgets; the parameter is a runtime configuration in config.pbtxt.
- The existing load/unload mechanism via the Triton model control API already supports multiple models; the harness just needs to stop assuming single-model operation.
- FP8/INT4 quantized models use less VRAM per token in the KV cache than FP16 models, allowing larger token budgets or more co-resident models within the same VRAM envelope.
