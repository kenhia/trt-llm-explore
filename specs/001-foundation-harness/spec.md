# Feature Specification: Foundation Harness

**Feature Branch**: `001-foundation-harness`  
**Created**: 2026-05-05  
**Status**: Draft  
**Input**: Sprint 1 scope from `specs/feature-prep.md` — project structure, model registry, build pipeline, model repo auto-setup, CLI chat, and basic eval timing.

## User Scenarios & Testing *(mandatory)*

### User Story 1 — Define and Query Model Variants (Priority: P1)

A developer adds a new model variant to a TOML registry file and can immediately query its configuration — HuggingFace source, quantization settings, VRAM budget, and capabilities — without modifying any scripts.

**Why this priority**: The model registry is the single source of truth for every downstream operation (build, setup, chat, eval). Nothing else works without it.

**Independent Test**: Add a `llama-3.1-8b-fp16` entry to the registry, run a registry query command, and confirm all fields are returned correctly. No Docker, no GPU, no Triton required.

**Acceptance Scenarios**:

1. **Given** a TOML registry file with two model entries (e.g., `llama-3.1-8b-fp16` and `qwen2.5-coder-7b-fp16`), **When** the user runs `just registry-list`, **Then** both model keys are listed with their architecture, quant level, expected VRAM, and capabilities.
2. **Given** a registry entry with `expected_vram_gb = 16`, **When** the user runs `just registry-show llama-3.1-8b-fp16`, **Then** all fields from the entry are displayed including `hf_repo`, `architecture`, `dtype`, `quant`, `max_batch_size`, `max_input_len`, `max_seq_len`, `expected_vram_gb`, and `capabilities`.
3. **Given** a registry entry with `gated = true`, **When** the user runs `just registry-show` for that model, **Then** the output indicates that an `HF_TOKEN` is required for download.
4. **Given** a registry entry with an invalid or missing required field, **When** the registry is loaded, **Then** a clear validation error identifies the problematic entry and field.

---

### User Story 2 — Build a TRT-LLM Engine from Registry (Priority: P2)

A developer runs a single command to build a TRT-LLM engine for a model defined in the registry. The build runs inside the correct Docker container, uses registry-specified parameters, and records build metadata alongside the engine.

**Why this priority**: Engine building is the core capability that transforms HuggingFace weights into servable TRT-LLM engines. The registry (P1) feeds directly into this.

**Independent Test**: Run `just build llama-3.1-8b-fp16` against the already-downloaded Llama 3.1 8B weights and verify a working engine is produced at `$TRTLLM_HOME/engines/llama-3.1-8b-fp16/`.

**Acceptance Scenarios**:

1. **Given** a registry entry for `llama-3.1-8b-fp16` and HuggingFace weights already present at the expected path, **When** the user runs `just build llama-3.1-8b-fp16`, **Then** the build runs inside the Triton 25.05 container, produces `rank0.engine` and `config.json` in the engine output directory, and records build metadata (container image tag, build timestamp, flags used).
2. **Given** HuggingFace weights are NOT present for the specified model, **When** the user runs `just build <model-key>`, **Then** the weights are downloaded first (using `HF_TOKEN` if the model is gated) before proceeding with the build.
3. **Given** the Triton serving container is currently running, **When** the user runs `just build <model-key>`, **Then** the command warns that the serving container must be stopped first and does not proceed.
4. **Given** a completed engine build, **When** the user inspects the engine directory, **Then** a metadata file records the container image tag, build timestamp, trtllm-build flags, converter script used, and source checkpoint path.

---

### User Story 3 — Auto-Setup Triton Model Repository (Priority: P3)

A developer runs a single command to create the complete Triton model_repo pipeline directories for a built engine, with all template variables resolved and cross-references updated. The setup is idempotent and validated.

**Why this priority**: Without model_repo directories, a built engine cannot be loaded into Triton. This bridges the gap between "engine exists" and "model is servable."

**Independent Test**: Run `just setup llama-3.1-8b-fp16` and verify all five pipeline directories are created with fully resolved `config.pbtxt` files. Confirm no `${...}` tokens remain.

**Acceptance Scenarios**:

1. **Given** a built engine at `$TRTLLM_HOME/engines/llama-3.1-8b-fp16/`, **When** the user runs `just setup llama-3.1-8b-fp16`, **Then** five pipeline directories are created under `$TRTLLM_HOME/model_repo/` (preprocessing, tensorrt_llm, postprocessing, tensorrt_llm_bls, ensemble — each suffixed with the model key) with all template variables resolved.
2. **Given** model_repo directories already exist for the model, **When** the user runs `just setup llama-3.1-8b-fp16` again, **Then** existing directories are overwritten cleanly (idempotent) and no duplicate or stale files remain.
3. **Given** a completed setup, **When** validation runs, **Then** zero unresolved `${...}` tokens are found across all generated `config.pbtxt` files and all cross-references (directory names, model_name fields, hardcoded model names in Python files) are consistent.
4. **Given** the engine directory does not exist for the specified model, **When** the user runs `just setup <model-key>`, **Then** a clear error states that the engine must be built first.

---

### User Story 4 — Interactive CLI Chat (Priority: P4)

A developer starts an interactive terminal chat session against a loaded Triton model to perform ad-hoc quality testing. The chat provides a clean prompt-response loop with conversation history, response timing, and session management commands.

**Why this priority**: Chat is the primary way to subjectively evaluate model quality. It depends on a running Triton instance with a loaded model (P2 + P3), but delivers immediate interactive value.

**Independent Test**: With Triton running and a model loaded, run `just chat` and verify a multi-turn conversation works with timing displayed per response.

**Acceptance Scenarios**:

1. **Given** Triton is running with a model loaded, **When** the user runs `just chat`, **Then** a prompt-response loop starts, the user can type messages, and the model's responses are displayed cleanly (no JSON wrapping, no template artifacts) with response time shown per turn.
2. **Given** an active chat session, **When** the user types `/exit`, **Then** the session ends cleanly.
3. **Given** an active chat session with conversation history, **When** the user types `/clear`, **Then** the conversation history is reset and subsequent prompts start fresh.
4. **Given** an active chat session, **When** the user types `/model`, **Then** the currently loaded model name is displayed.
5. **Given** Triton is running but no model is loaded, **When** the user runs `just chat llama-3.1-8b-fp16`, **Then** the specified model is loaded first (via KServe v2 API) and the chat session begins once the model is ready.
6. **Given** the user pastes a multi-line input (e.g., a code block), **When** the input is submitted, **Then** the full multi-line text is sent as a single prompt.

---

### User Story 5 — Basic Latency Measurement (Priority: P5)

A developer runs a basic evaluation against a loaded model that measures response latency per prompt and outputs structured timing results. This provides the foundation for the full evaluation framework in Sprint 2.

**Why this priority**: Latency measurement is the simplest quantitative eval dimension and provides immediate value for model comparison even before the full eval framework exists.

**Independent Test**: With a model loaded, run `just eval-latency llama-3.1-8b-fp16` with a small prompt set and verify JSON output with per-prompt and aggregate timing.

**Acceptance Scenarios**:

1. **Given** Triton is running with a model loaded, **When** the user runs `just eval-latency llama-3.1-8b-fp16`, **Then** a set of prompts is sent to the model and a JSON results file is written containing per-prompt response time, token count, and tokens-per-second.
2. **Given** a completed latency evaluation, **When** the user inspects the results file, **Then** aggregate statistics are included: mean, p50, p95, and p99 response times, plus overall tokens-per-second.
3. **Given** a completed evaluation, **When** the results file is inspected, **Then** it includes the model key, timestamp, and engine configuration metadata for traceability.

---

### Edge Cases

- What happens when `$TRTLLM_HOME` is not set or points to a nonexistent directory? Clear error with the expected path.
- What happens when a build is interrupted mid-way (e.g., OOM during checkpoint conversion)? Partial artifacts should not prevent a clean re-run.
- What happens when the user attempts to load a model whose engine was built with a different Triton container version? The engine will fail to deserialize — the error message should reference this known gotcha.
- What happens when `HF_TOKEN` is not set but a gated model is requested? Clear error before attempting download.
- What happens when the chat endpoint returns an error (model not loaded, Triton down)? The chat CLI displays a user-friendly error and does not crash.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST read model variant definitions from a TOML registry file with fields: `hf_repo`, `gated`, `architecture`, `dtype`, `quant`, `max_batch_size`, `max_input_len`, `max_seq_len`, `expected_vram_gb`, and `capabilities`.
- **FR-002**: System MUST validate registry entries on load and report clear errors for missing or invalid fields.
- **FR-003**: System MUST support listing all registered models and showing detail for a specific model via `just` recipes.
- **FR-004**: System MUST execute engine builds inside the Triton serving container (`nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`), never the dev container.
- **FR-005**: System MUST download HuggingFace weights automatically if not present, using `HF_TOKEN` for gated models.
- **FR-006**: System MUST run the architecture-appropriate converter script and `trtllm-build` with registry-specified parameters.
- **FR-007**: System MUST record build metadata (container image tag, timestamp, build flags, converter, source checkpoint) alongside each built engine.
- **FR-008**: System MUST detect a running serving container and refuse to start a build, displaying a clear warning.
- **FR-009**: System MUST create Triton model_repo pipeline directories from container templates with all variables resolved from registry and engine configuration.
- **FR-010**: System MUST validate that zero `${...}` tokens remain in generated config files and that all cross-references are consistent.
- **FR-011**: Model repo setup MUST be idempotent — safe to re-run without manual cleanup.
- **FR-012**: System MUST provide an interactive CLI chat with prompt-response loop, conversation history, and per-turn response timing via the OpenAI-compatible endpoint (port 9000).
- **FR-013**: CLI chat MUST support `/exit`, `/clear`, `/model` commands and multi-line input.
- **FR-014**: System MUST support loading/unloading models at runtime via KServe v2 API in the correct dependency order (preprocessing → tensorrt_llm → postprocessing → tensorrt_llm_bls → ensemble).
- **FR-015**: System MUST measure per-prompt latency (total response time, token count, tokens-per-second) and output structured JSON results with aggregate statistics (mean, p50, p95, p99).
- **FR-016**: All `just` recipes MUST resolve parameters from the registry — no hardcoded model-specific values in scripts.
- **FR-017**: System MUST share `$TRTLLM_HOME` with the existing POC (engines, models, model_repo) to avoid re-downloading weights and re-building existing engines.

### Key Entities

- **Model Variant**: A specific configuration of a model (e.g., Llama 3.1 8B at FP16). Defined by its registry key, source HF repo, quantization settings, and serving parameters. The same HuggingFace model can have multiple variants with different quantization.
- **Engine**: A compiled TRT-LLM engine binary (`rank0.engine` + `config.json`) built from a model variant's checkpoint. Stored at `$TRTLLM_HOME/engines/<model-key>/`.
- **Model Repository (model_repo)**: A set of five Triton pipeline directories (preprocessing, tensorrt_llm, postprocessing, tensorrt_llm_bls, ensemble) that define how Triton serves a specific engine. Stored at `$TRTLLM_HOME/model_repo/`.
- **Evaluation Result**: A JSON file recording per-prompt and aggregate performance metrics for a specific model variant run at a specific time. Stored at `results/<model-key>/<timestamp>.json`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A new model variant can be added to the harness (registry entry → built engine → servable model → chat-ready) by editing one TOML file and running three commands (`just build`, `just setup`, `just chat`).
- **SC-002**: Model repo setup produces zero unresolved template variables across all generated config files, verified by automated validation.
- **SC-003**: The CLI chat displays clean, unwrapped model responses with per-turn response time visible to the user.
- **SC-004**: Basic latency evaluation produces reproducible per-prompt timing with less than 10% variance across consecutive runs on the same model under idle conditions.
- **SC-005**: The harness reuses existing POC engines and HuggingFace weights from `$TRTLLM_HOME` without re-downloading or re-building.
- **SC-006**: Build pipeline refuses to run when the serving container is active, preventing GPU contention and cryptic OOM errors.

## Assumptions

- **Shared $TRTLLM_HOME**: The harness shares `$TRTLLM_HOME` (currently `/ai/trtllm-poc`) with the existing POC. Engines and HuggingFace weights already downloaded by the POC are reused directly.
- **Single GPU**: The RTX 5090 (32 GB VRAM) is the only GPU. All operations (build, serve, eval) target this single device.
- **FP16 only for Sprint 1**: Quantization (FP8, INT4 AWQ) is deferred to Sprint 2. This sprint builds and serves FP16 engines only.
- **Llama 3.1 8B as primary test model**: The Llama 3.1 8B Instruct FP16 engine already exists from the POC and serves as the primary model for validating the harness end-to-end.
- **Text models only**: Vision model support (LLaVA) is deferred to Sprint 3.
- **OpenAI-compatible endpoint for chat**: The CLI chat uses the OpenAI-compatible endpoint on port 9000 rather than the native Triton protocol, matching the POC approach.
- **Manual model quality assessment for Sprint 1**: Output quality scoring (LLM-as-judge, reference matching) is deferred to Sprint 2. Sprint 1 provides interactive chat for subjective evaluation and latency metrics for quantitative comparison.
- **Docker Compose for container lifecycle**: The Triton container is managed via Docker Compose, consistent with the POC pattern.
- **`just` as task runner**: All user-facing operations are exposed as `just` recipes. No scripts are invoked directly by the user.
