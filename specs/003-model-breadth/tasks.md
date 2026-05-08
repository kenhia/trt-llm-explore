# Tasks: Model Breadth

**Input**: Design documents from `specs/003-model-breadth/`  
**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/cli-contract.md, quickstart.md

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3, US4)
- Include exact file paths in descriptions

---

## Phase 1: Setup

**Purpose**: Extend project infrastructure to support new architectures

- [x] T001 Add `"phi"` converter path to CONVERTER_PATHS in src/common.py
- [x] T002 [P] Add Mistral-7B-Instruct-v0.3 FP16 entry to models.toml (`architecture = "llama"`, `gated = false`, `expected_vram_gb = 14`)
- [x] T003 [P] Add Phi-3.5-mini-instruct FP16 entry to models.toml (`architecture = "phi"`, `gated = false`, `expected_vram_gb = 8`)
- [x] T004 [P] Add Qwen2.5-Coder-7B FP8 entry to models.toml (`architecture = "qwen"`, `quant = "fp8"`, `expected_vram_gb = 5`)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared percentile utility needed by US2 throughput metrics

**CRITICAL**: Must complete before User Story 2 work begins

- [x] T005 Write unit tests for `compute_percentiles()` (p50/p95/p99 from a list of floats) in tests/unit/test_eval_throughput.py
- [x] T006 Implement `compute_percentiles()` in src/common.py — takes a list of float values, returns dict with `mean`, `p50`, `p95`, `p99` keys

**Checkpoint**: Foundation ready — user story implementation can begin

---

## Phase 3: User Story 1 — Evaluate Additional Model Architectures (Priority: P1) MVP

**Goal**: Build and benchmark Qwen, Mistral, and Phi models through the existing harness for cross-architecture comparison.

**Independent Test**: Add a model entry to models.toml, run `just build <key>`, `just setup <key>`, `just load <key>`, `just eval-latency <key>`, then `just compare` across architectures.

### Implementation for User Story 1

- [x] T007 [US1] Write unit tests for Phi architecture validation in registry (validate `architecture = "phi"` resolves to correct converter) in tests/unit/test_registry.py
- [x] T008 [US1] Write unit tests for Mistral build (validate `architecture = "llama"` with Mistral hf_repo) in tests/unit/test_build_quant.py
- [x] T009 [US1] Verify existing `just build` pipeline works for new architectures by testing converter path resolution for phi and llama (Mistral) — no code changes expected if T001-T004 are correct; fix any issues found
- [x] T010 [US1] Verify `just setup` works for new model keys by testing model_repo template generation for Mistral and Phi — fix any architecture-specific issues
- [x] T011 [US1] Run cross-architecture comparison: `just compare llama-3_1-8b-fp16 qwen2_5-coder-7b-fp16 mistral-7b-fp16 phi-3_5-mini-fp16` and verify report generates correctly

**Checkpoint**: US1 complete — at least 3 architectures can be built, loaded, and compared via existing harness commands

---

## Phase 4: User Story 2 — Throughput Testing with Concurrent Requests (Priority: P2)

**Goal**: Measure requests/second and latency under concurrent load at fixed levels 1, 2, and 4.

**Independent Test**: Run `just eval-throughput llama-3_1-8b-fp16` and verify output JSON contains per-concurrency-level metrics.

### Implementation for User Story 2

- [x] T012 [P] [US2] Write unit tests for `run_concurrency_level()` (ThreadPoolExecutor sending concurrent requests, measuring wall time and per-request latency) in tests/unit/test_eval_throughput.py
- [x] T013 [P] [US2] Write unit tests for `aggregate_throughput_results()` (computing req/s, tokens/s, latency percentiles, error count from raw results) in tests/unit/test_eval_throughput.py
- [x] T014 [P] [US2] Write unit tests for `run_throughput_eval()` orchestrator (iterates concurrency levels, writes result JSON with `eval_type: "throughput"`) in tests/unit/test_eval_throughput.py
- [x] T015 [US2] Implement `send_request()` in src/eval_throughput.py — sends a single chat completion request via `requests.post()`, returns dict with `latency_s`, `status`, `completion_tokens`, `error`
- [x] T016 [US2] Implement `run_concurrency_level()` in src/eval_throughput.py — uses `concurrent.futures.ThreadPoolExecutor` to send prompts at a given concurrency, returns list of per-request results and wall_time_s
- [x] T017 [US2] Implement `aggregate_throughput_results()` in src/eval_throughput.py — computes `requests_per_second`, `tokens_per_second`, `latency_mean_ms`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `error_count` using `compute_percentiles()` from common.py
- [x] T018 [US2] Implement `run_throughput_eval()` orchestrator in src/eval_throughput.py — loads prompt suite, iterates fixed concurrency levels [1, 2, 4], captures VRAM via `get_vram_usage()`, writes result JSON to `results/<model_key>/<timestamp>.json` with `eval_type: "throughput"`
- [x] T019 [US2] Add CLI `main()` entry point in src/eval_throughput.py with argparse (`model_key` positional, `--suite` optional)
- [x] T020 [US2] Add `eval-throughput` recipe to justfile: `uv run python -m src.eval_throughput {{model_key}} {{ if suite != "" { "--suite " + suite } else { "" } }}`

**Checkpoint**: US2 complete — `just eval-throughput <model_key>` produces JSON with per-concurrency-level throughput metrics

---

## Phase 5: User Story 3 — VRAM Profiling Integration (Priority: P3)

**Goal**: Enrich eval results with three-point VRAM measurements (baseline, loaded, peak) using existing `get_vram_usage()` called at each measurement point.

**Independent Test**: Run `just eval-latency <model_key>` and verify result JSON contains `vram_profile` with `vram_baseline_mb`, `vram_loaded_mb`, `vram_peak_mb`.

### Implementation for User Story 3

- [x] T021 [US3] Write unit tests for VRAM profile integration in eval_latency (result JSON includes `vram_profile` and `eval_type` fields) in tests/unit/test_eval_latency.py
- [x] T022 [US3] Extend `run_eval()` in src/eval_latency.py to call `get_vram_usage()` at three points: baseline (before warmup), loaded (after warmup, before eval loop), and peak (after eval loop) — construct `vram_profile` dict inline and include in result JSON
- [x] T023 [US3] Add `eval_type: "latency"` field to result JSON output in src/eval_latency.py
- [x] T024 [US3] Write unit tests for VRAM comparison section in eval_compare (report includes VRAM Profile table when data available) in tests/unit/test_eval_compare.py
- [x] T025 [US3] Extend `generate_report()` in src/eval_compare.py to include VRAM Profile section — show baseline, loaded, peak, delta(load), delta(inference) per model; skip section if no model has vram_profile data
- [x] T026 [US3] Write unit tests for throughput comparison section in eval_compare in tests/unit/test_eval_compare.py
- [x] T027 [US3] Extend `generate_report()` in src/eval_compare.py to include Throughput Comparison section — show per-concurrency-level req/s, latency p50/p95, errors; skip section if no model has throughput data

**Checkpoint**: US3 complete — all eval results include VRAM profile; comparison reports show VRAM and throughput sections when data is available

---

## Phase 6: User Story 4 — Vision Model Support (Priority: P4)

**Goal**: Build and evaluate a vision-language model (LLaVA 1.5 7B) through the harness using the two-stage TRT-LLM multimodal pipeline.

**Independent Test**: Run `just build llava-1_5-7b-fp16`, load the model, run `just eval-vision llava-1_5-7b-fp16` with reference images, and verify result JSON contains per-image latency and model responses.

### Implementation for User Story 4

- [x] T028 [US4] Add LLaVA 1.5 7B entry to models.toml (`architecture = "llama"`, `capabilities = ["vision"]`, `vision_type = "llava"`, `expected_vram_gb = 15`)
- [x] T029 [US4] Write unit tests for vision build pipeline (two-stage: LLM engine + vision encoder via `build_multimodal_engine.py`) in tests/unit/test_build_vision.py
- [x] T030 [US4] Extend `run_build()` in src/build.py to detect `capabilities = ["vision"]` and execute the two-stage build: (1) convert + trtllm-build for LLM engine with `--max_multimodal_len`, (2) run `build_multimodal_engine.py --model_type <vision_type>` for vision encoder — output to sibling dirs `llm/` and `vision/`
- [x] T031 [US4] Extend `setup_repo()` in src/setup_repo.py to use `/app/all_models/multimodal/` templates for vision models instead of `/app/all_models/inflight_batcher_llm/`
- [x] T032 [US4] Create a vision eval prompt suite at `prompts/vision.001.json` with image file paths + text prompts (e.g., "Describe this image") and reference images under `prompts/images/`
- [x] T033 [US4] Write unit tests for vision eval (sending image+prompt pairs via native Triton protocol on port 8000, recording per-image latency and model output) in tests/unit/test_eval_vision.py
- [x] T034 [US4] Implement `src/eval_vision.py` — sends image+prompt pairs to Triton native endpoint (port 8000), records per-image latency, total tokens, and model text response; writes result JSON with `eval_type: "vision"`
- [x] T035 [US4] Add CLI `main()` entry point in src/eval_vision.py with argparse (`model_key` positional, `--suite` optional defaulting to `vision.001`)
- [x] T036 [US4] Add `eval-vision` recipe to justfile: `uv run python -m src.eval_vision {{model_key}} {{ if suite != "" { "--suite " + suite } else { "" } }}`

**Checkpoint**: US4 complete — vision model builds end-to-end, eval-vision sends image+prompt pairs and produces result JSON with per-image latency

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, validation, and cleanup

- [x] T037 [P] Update docs/usage.md with new commands: `just eval-throughput`, `just eval-vision`, VRAM profile fields, new model entries, vision model notes
- [x] T038 [P] Update docs/setup.md with Phi converter path, new architecture notes, and vision model build prerequisites
- [x] T039 [P] Update README.md with new model count, throughput eval capability, cross-architecture comparison, vision model support
- [x] T040 Run quickstart.md validation — execute the quickstart steps for one new model (e.g., Mistral) end-to-end
- [x] T041 Run `uv run ruff format . && uv run ruff check --fix . && uv run pytest` — fix any issues

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately
- **Foundational (Phase 2)**: Depends on Phase 1 (T001 for phi path) — BLOCKS US2
- **US1 (Phase 3)**: Depends on Phase 1 only (new registry entries + converter path)
- **US2 (Phase 4)**: Depends on Phase 2 (`compute_percentiles()`)
- **US3 (Phase 5)**: No foundational dependency (uses existing `get_vram_usage()` inline). T026-T027 reference throughput result format from US2.
- **US4 (Phase 6)**: Depends on Phase 1 (registry entry). Independent of US2/US3.
- **Polish (Phase 7)**: Depends on all user stories being complete

### User Story Dependencies

- **US1 (P1)**: Independent — only needs Setup phase. Can start immediately after Phase 1.
- **US2 (P2)**: Depends on Foundational (Phase 2) for `compute_percentiles()`. Independent of US1.
- **US3 (P3)**: Mostly independent. T026-T027 reference throughput result format from US2 but can be written against the data-model spec.
- **US4 (P4)**: Independent of US2/US3. Only needs registry entries from Phase 1.

### Within Each User Story

- Tests before implementation (TDD per constitution)
- Core functions before orchestrator
- Orchestrator before CLI/justfile integration

### Parallel Opportunities

- T002, T003, T004 can all run in parallel (independent models.toml entries)
- T012, T013, T014 can all run in parallel (independent test sections in throughput)
- T037, T038, T039 can all run in parallel (independent documentation files)
- US1 and US2 can proceed in parallel after their respective prerequisites are met
- US4 can proceed in parallel with US2/US3 after Phase 1

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup (T001–T004)
2. Complete Phase 3: US1 (T007–T011) — skip Phase 2 since US1 doesn't need it
3. **STOP and VALIDATE**: Build + eval + compare across 4 architectures
4. This alone delivers the core value: cross-architecture comparison

### Incremental Delivery

1. Phase 1 + US1 → Cross-architecture comparison (MVP)
2. Phase 2 + US2 → Throughput testing added
3. US3 → VRAM profiling enriches all eval results + comparison reports
4. US4 → Vision model build + eval (can overlap with US2/US3)
5. Phase 7 → Documentation and polish
