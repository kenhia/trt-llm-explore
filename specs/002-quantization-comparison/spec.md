# Feature Specification: Quantization & Comparison

**Feature Branch**: `002-quantization-comparison`  
**Created**: 2026-05-06  
**Status**: Draft  
**Input**: Sprint 2 scope from feature-prep.md — FP8 quantization support, INT4 AWQ support, eval framework with prompt suites, result storage, comparison report generation

## User Scenarios & Testing

### User Story 1 — Build FP8-Quantized Engine (Priority: P1)

A developer wants to build an FP8-quantized engine for a model already in the
registry to reduce VRAM usage from ~16 GB to ~9 GB, enabling faster iteration
and potentially fitting two models concurrently.

**Why this priority**: FP8 quantization is the primary value of this sprint —
it unlocks meaningful comparison between precision levels and reduces VRAM
per model by ~40%.

**Independent Test**: Can be fully tested by adding an FP8 model entry to
`models.toml`, running `just build <model-key>`, and verifying the engine
loads and responds correctly via `just chat`.

**Acceptance Scenarios**:

1. **Given** a model registry entry with `quant = "fp8"` and valid
   `quantize_args`, **When** `just build <model-fp8-key>` is run, **Then** a
   working TRT-LLM engine is produced in `$TRTLLM_HOME/engines/<key>/` and
   the build completes without error.
2. **Given** an FP8 engine has been built, **When** the model is loaded via
   `just load <model-fp8-key>`, **Then** the model responds to chat prompts
   with coherent output.
3. **Given** the FP8 build requires calibration data, **When** the build runs,
   **Then** the pipeline uses a default calibration dataset (CCDV/cnn_dailymail
   or equivalent) without manual user intervention.

---

### User Story 2 — Run Eval Suite Against a Model (Priority: P1)

A developer wants to run a structured evaluation (prompt suite) against any
loaded model and get per-prompt and aggregate results stored as JSON for later
comparison.

**Why this priority**: Evaluation is the core purpose of the harness — without
structured eval, quantization is untestable. Tied P1 with Story 1 because
both are required for the sprint's core value.

**Independent Test**: Can be tested by loading any existing FP16 model, running
`just eval <model-key>`, and verifying a JSON result file is written with
per-prompt latency, token counts, and aggregate statistics.

**Acceptance Scenarios**:

1. **Given** a prompt suite file exists and a model is loaded, **When**
   `just eval <model-key>` is run, **Then** results are stored as a
   timestamped JSON file under `results/<model-key>/`.
2. **Given** an eval run completes, **When** the result file is examined,
   **Then** it contains per-prompt response text, total response time, token
   count, and aggregate statistics (mean, p50, p95, p99).
3. **Given** multiple prompt suites exist, **When** a specific suite is
   selected via `just eval <model-key> <suite>`, **Then** only that suite's
   prompts are evaluated.

---

### User Story 3 — Compare Models Side-by-Side (Priority: P2)

A developer wants to compare eval results between two or more model variants
(e.g., FP16 vs FP8 of the same model) to make informed decisions about which
quantization level to use.

**Why this priority**: Comparison is the ultimate output of the harness but
depends on having eval results for multiple variants first.

**Independent Test**: Can be tested by running evals against two model variants
and then running `just compare <key1> <key2>` to produce a readable report.

**Acceptance Scenarios**:

1. **Given** eval results exist for two or more models, **When**
   `just compare <key1> <key2>` is run, **Then** a Markdown comparison report
   is generated showing side-by-side metrics.
2. **Given** a comparison report is generated, **When** the report is reviewed,
   **Then** it includes latency (mean, p50, p95), token throughput, VRAM usage,
   and percentage differences between variants.
3. **Given** models have different capabilities (chat vs code), **When**
   comparison is run, **Then** only prompts from shared capability suites
   are compared.

---

### User Story 4 — Build INT4 AWQ Engine (Priority: P3)

A developer wants to build an INT4 AWQ-quantized engine for maximum VRAM
reduction (~5-6 GB per model), enabling exploration of aggressive quantization
tradeoffs.

**Why this priority**: INT4 AWQ provides the most extreme quantization option
but depends on TRT-LLM 0.19.0 support. It's lower priority than FP8 which is
known to work well.

**Independent Test**: Can be tested by adding an INT4 AWQ registry entry,
running `just build <model-awq-key>`, and verifying the engine loads.

**Acceptance Scenarios**:

1. **Given** a model registry entry with `quant = "int4_awq"` and appropriate
   `quantize_args`, **When** `just build <model-awq-key>` is run, **Then**
   a working engine is produced or a clear error message indicates AWQ is
   not supported for the architecture.
2. **Given** INT4 AWQ uses a smaller calibration dataset (32 samples vs 512
   for FP8), **When** the build runs, **Then** the pipeline passes the
   correct `--qformat int4_awq` and `--calib_size` to `quantize.py`.

---

### Edge Cases

- What happens when calibration data download fails during FP8 build?
  The build reports a clear error and does not leave partial artifacts.
- What happens when an eval run is interrupted mid-suite?
  Partial results are not written; the run is retried from scratch.
- What happens when comparing models with no overlapping prompt suites?
  The comparison tool reports that no common prompts exist and exits cleanly.
- What happens when VRAM is insufficient for the quantized engine?
  The load step reports available vs required VRAM and suggests unloading.

## Requirements

### Functional Requirements

- **FR-001**: System MUST support FP8 quantization in the build pipeline,
  including automatic calibration data acquisition and `quantize.py` execution
  prior to `trtllm-build`.
- **FR-002**: System MUST support INT4 AWQ quantization in the build pipeline,
  using `quantize.py` with a small calibration dataset (default 32 samples).
- **FR-003**: Model registry entries MUST support `quantize_args` field
  specifying extra flags passed to the quantization step.
- **FR-004**: Eval framework MUST execute a prompt suite against a loaded
  model and record per-prompt results (response text, latency, token count).
- **FR-005**: Eval framework MUST calculate and store aggregate statistics:
  mean, median (p50), p95, p99 latency and tokens-per-second throughput.
- **FR-006**: Eval results MUST be stored as timestamped JSON files under
  `results/<model-key>/` with a documented schema.
- **FR-007**: System MUST generate a Markdown comparison report from two or
  more eval result files, showing side-by-side metrics with percentage
  differences.
- **FR-008**: Prompt suites MUST be versioned JSON files stored in `prompts/`
  with metadata (name, capability tag, version).
- **FR-009**: Build pipeline MUST detect `quant` value and route to
  `convert_checkpoint.py` (none) or `quantize.py` (fp8, int4_awq) with
  appropriate default calibration sizes (512 for FP8, 32 for AWQ).
- **FR-010**: Comparison report MUST include VRAM usage per model variant,
  sourced from `nvidia-smi` or engine metadata.

### Key Entities

- **Prompt Suite**: A versioned collection of prompts tagged by capability
  (chat, code), stored as JSON. Used as input to eval runs.
- **Eval Result**: Per-model timestamped JSON containing prompt-level and
  aggregate metrics from a single eval run.
- **Comparison Report**: Generated Markdown showing side-by-side metrics
  across two or more model variants.
- **Calibration Dataset**: Reference text corpus used during FP8 quantization
  calibration (downloaded automatically, cached locally).

## Success Criteria

### Measurable Outcomes

- **SC-001**: Users can build an FP8-quantized engine from a registry entry
  in a single command with no manual calibration setup.
- **SC-002**: FP8 engines consume at most 60% of the VRAM of their FP16
  equivalents (verified by nvidia-smi comparison).
- **SC-003**: A full eval suite (30+ prompts) completes and produces a result
  file within 5 minutes per model.
- **SC-004**: Comparison reports clearly show which model variant is faster
  and by what percentage for each metric.
- **SC-005**: Users can evaluate and compare two quantization levels of the
  same model in under 15 minutes total (build excluded).
- **SC-006**: All eval results are reproducible — re-running the same suite
  against the same model produces latency values within 10% variance.

## Assumptions

- FP8 quantization is supported for Llama and Qwen architectures in TRT-LLM
  0.19.0 (Triton 25.05 container).
- INT4 AWQ may not be available for all architectures; the system degrades
  gracefully with a clear error message if unsupported.
- The CCDV/cnn_dailymail dataset (or equivalent) is suitable as default
  calibration data for FP8 quantization.
- `quantize.py` exists at `/app/examples/quantization/quantize.py` (unified,
  architecture-agnostic) inside the Triton 25.05 container.
- Sprint 1's eval_latency.py and result storage serve as the starting point;
  this sprint extends rather than replaces them.
- VRAM profiling uses `nvidia-smi` output parsing rather than programmatic
  NVML bindings.
- The existing `models.toml` schema already has `quant` and `quantize_args`
  fields defined (from Sprint 1 feature-prep planning).
