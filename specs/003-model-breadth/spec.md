# Feature Specification: Model Breadth

**Feature Branch**: `003-model-breadth`  
**Created**: 2026-05-08  
**Status**: Draft  
**Input**: Expand model coverage with additional architectures (Qwen, Mistral, Phi), vision model support, throughput testing with concurrent requests, and integrated VRAM profiling.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Evaluate Additional Model Architectures (Priority: P1)

As a developer evaluating models for production, I want to build and benchmark
Qwen, Mistral, and Phi models through the same harness so I can compare them
against the existing Llama baseline on latency, quality, and VRAM usage.

**Why this priority**: The core value proposition is breadth of comparison. Without
additional architectures, the harness only benchmarks variants of one model family.

**Independent Test**: Can be fully tested by adding a new model entry to models.toml,
running `just build <key>`, loading it, and running `just eval-latency <key>` — 
delivers comparison data across architectures immediately.

**Acceptance Scenarios**:

1. **Given** a Qwen2.5-Coder-7B FP8 entry in models.toml, **When** I run `just build qwen2_5-coder-7b-fp8`, **Then** the engine builds successfully with FP8 quantization and metadata is recorded.
2. **Given** a Mistral-7B entry in models.toml, **When** I run `just build mistral-7b-fp16`, **Then** the engine builds using the llama converter (Mistral uses llama architecture in TRT-LLM).
3. **Given** a Phi-3.5-mini entry in models.toml, **When** I run `just build phi-3_5-mini-fp16`, **Then** the engine builds using the appropriate phi converter.
4. **Given** built engines for multiple architectures, **When** I run `just compare qwen2_5-coder-7b-fp16 llama-3_1-8b-fp16 mistral-7b-fp16`, **Then** a comparison report is generated with latency and VRAM metrics side-by-side.

---

### User Story 2 - Throughput Testing with Concurrent Requests (Priority: P2)

As a developer sizing infrastructure, I want to measure how many requests per
second a model can handle under concurrent load so I can estimate serving
capacity for production scenarios.

**Why this priority**: Latency testing (sprint 2) measures single-request performance.
Throughput testing reveals how models behave under load — critical for production
planning but builds on the existing eval framework.

**Independent Test**: Can be tested by running `just eval-throughput <model-key>`
against any loaded model and observing requests/second and latency degradation
metrics in the output JSON.

**Acceptance Scenarios**:

1. **Given** a loaded model, **When** I run `just eval-throughput llama-3_1-8b-fp16`, **Then** the system sends concurrent requests at increasing concurrency levels (1, 2, 4) and records throughput (req/s) and latency percentiles at each level.
2. **Given** a throughput eval result, **When** I view the output JSON, **Then** it contains per-concurrency-level metrics: requests/second, mean latency, p50/p95/p99 latency, and error count.
3. **Given** multiple throughput results, **When** I run `just compare` with throughput data, **Then** the comparison report includes a throughput section alongside latency metrics.

---

### User Story 3 - VRAM Profiling Integration (Priority: P3)

As a developer planning GPU memory budgets, I want automated VRAM measurement
during model loading and inference so I can track actual memory usage without
manually running nvidia-smi.

**Why this priority**: Sprint 2 added basic VRAM snapshots. This story enriches
VRAM data with load-time vs inference-time measurements and idle-vs-peak tracking,
building on existing infrastructure.

**Independent Test**: Can be tested by running any eval command and observing
VRAM profile data (baseline, loaded, peak) in the result JSON.

**Acceptance Scenarios**:

1. **Given** a model is not loaded, **When** an eval command starts, **Then** the system records baseline VRAM before loading the model.
2. **Given** a model has just been loaded, **When** the system begins inference, **Then** VRAM is measured post-load (before first request) and peak (during inference).
3. **Given** a completed eval run, **When** I view the result JSON, **Then** it contains `vram_baseline_mb`, `vram_loaded_mb`, and `vram_peak_mb` fields.
4. **Given** two models' eval results, **When** I compare them, **Then** the comparison report shows VRAM delta between baseline→loaded and loaded→peak for each.

---

### User Story 4 - Vision Model Support (Priority: P4)

As a developer exploring multimodal capabilities, I want to build and evaluate
a vision-language model (e.g., LLaVA) through the harness so I can assess
image understanding latency and quality alongside text models.

**Why this priority**: Vision models require different build pipelines, serving
configurations, and evaluation approaches. This is the highest-complexity story
and has the most unknowns (TRT-LLM vision support maturity, native protocol
requirement per POC reference).

**Independent Test**: Can be tested by building a vision engine, loading it, and
running a vision-specific eval suite with reference images and expected descriptions.

**Acceptance Scenarios**:

1. **Given** a LLaVA or Qwen2-VL entry in models.toml with `capabilities = ["vision"]`, **When** I run `just build <vision-model-key>`, **Then** both the vision encoder and LLM engine are built.
2. **Given** a loaded vision model, **When** I run `just eval-vision <key>`, **Then** the system sends image+prompt pairs and measures response latency and records model output.
3. **Given** a vision eval suite, **When** evaluation completes, **Then** results include per-image latency, total tokens generated, and the model's text response for qualitative review.

---

### Edge Cases

- What happens when a model's converter script doesn't exist in the container? System reports a clear error with the expected path.
- How does the system handle throughput tests that exceed VRAM during concurrent requests? The system detects OOM/timeout errors per request and records them as failures without crashing the eval run.
- What happens if nvidia-smi is unavailable inside the container? VRAM fields are set to null with a warning, eval continues without VRAM data.
- How does vision model build handle missing vision encoder weights? Build fails early with a clear message indicating which component is missing.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST support building engines for Qwen, Mistral, and Phi architectures via their respective converter scripts in the Triton container.
- **FR-002**: System MUST allow new model variants to be added by only editing models.toml for architectures whose converters are already mapped. Adding a new architecture requires a one-time addition to CONVERTER_PATHS.
- **FR-003**: System MUST provide a throughput evaluation mode that sends concurrent requests at fixed concurrency levels (1, 2, and 4).
- **FR-004**: System MUST record per-concurrency-level metrics: requests/second, mean/p50/p95/p99 latency, and error count.
- **FR-005**: System MUST measure VRAM at three points: baseline (before load), post-load, and peak (during inference).
- **FR-006**: System MUST include VRAM profile data in eval result JSON files.
- **FR-007**: System MUST support vision model builds that produce both a vision encoder engine and an LLM engine.
- **FR-008**: System MUST provide a vision-specific evaluation command that sends image+prompt pairs to loaded vision models.
- **FR-009**: Throughput test MUST gracefully handle request failures (timeout, OOM) by recording errors without aborting the run.
- **FR-010**: Comparison reports MUST include throughput and VRAM profile sections when that data is available in the results being compared.

### Key Entities

- **Model Entry**: A registry entry in models.toml defining an architecture, quantization, and build parameters. Now includes additional architectures (qwen, mistral, phi) and vision capability.
- **Throughput Result**: Per-concurrency-level measurement containing req/s, latency distribution, and error count.
- **VRAM Profile**: Three-point memory measurement (baseline, loaded, peak) captured during an eval run.
- **Vision Eval Suite**: A prompt suite containing image file paths paired with text prompts and optional reference descriptions.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: At least 3 additional model architectures (beyond Llama) can be built and evaluated through the harness without code changes — only models.toml edits.
- **SC-002**: Throughput evaluation produces stable, reproducible results (less than 10% variance across repeated runs on the same model).
- **SC-003**: VRAM measurements are accurate within 100 MB of nvidia-smi manual readings.
- **SC-004**: A full cross-architecture comparison (4+ models) can be generated in a single command.
- **SC-005**: Vision model build and basic evaluation completes end-to-end on at least one supported vision model.
- **SC-006**: Throughput tests complete without crashes even when individual requests fail under load.

## Assumptions

- Qwen and Phi have converter scripts available in the Triton 25.05 container (confirmed for Qwen via POC reference; Phi support to be verified).
- Mistral uses the same llama converter in TRT-LLM (Mistral architecture is llama-compatible).
- The RTX 5090's 32 GB VRAM limits concurrent request testing to low concurrency levels (1–4) for 7B+ parameter models.
- Vision model support depends on TRT-LLM 0.19.0's multimodal pipeline maturity — may be limited to LLaVA 1.5 7B per POC findings.
- The OpenAI-compatible endpoint (port 9000) does NOT support vision — native Triton protocol on port 8000 is required for image inputs (per POC reference).
- nvidia-smi is available on the host where the harness Python code runs. Host nvidia-smi sees container GPU usage correctly.
- HuggingFace models for Mistral and Phi are not gated (no HF_TOKEN required).
