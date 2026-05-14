# Tasks: Multi-Model Serving

**Input**: Design documents from `/specs/004-multi-model-serving/`  
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/cli-contract.md, quickstart.md

**Tests**: Not explicitly requested in the feature specification. Test tasks are omitted.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup

**Purpose**: Branch initialization and constitution update

- [X] T001 Create feature branch `004-multi-model-serving` from main
- [X] T002 Amend Constitution Principle III in specs/feature-prep.md to replace single-model constraint with deterministic VRAM budget requirement per research.md §6

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Registry and variable map changes that ALL user stories depend on

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T003 Add `kv_cache_tokens` to optional field validation in `validate_model()` in src/registry.py — must be positive integer when present, rejected if zero or negative
- [X] T004 Add unit tests for `kv_cache_tokens` validation (present/absent/zero/negative/non-integer) in tests/unit/test_registry.py
- [X] T005 Modify `build_variable_map()` in src/setup_repo.py to read `kv_cache_tokens` from model config: when present, set `${max_tokens_in_paged_kv_cache}` to its string value and `${kv_cache_free_gpu_mem_fraction}` to empty string; when absent, keep existing fraction-based behavior
- [X] T006 Add unit tests for `build_variable_map()` with/without `kv_cache_tokens` in tests/unit/test_setup_repo.py
- [X] T007 Add `kv_cache_tokens` entries to model definitions in models.toml for FP8/AWQ models that will be used in multi-model serving (start with 2048 as conservative default)

**Checkpoint**: Foundation ready — `kv_cache_tokens` flows from registry through setup to config.pbtxt

---

## Phase 3: User Story 1 — Per-Model KV Cache Token Budget Configuration (Priority: P1) 🎯 MVP

**Goal**: Configure absolute KV cache token budgets per model so memory allocation is deterministic and reproducible

**Independent Test**: Add `kv_cache_tokens` to a model entry in models.toml, run `just setup <key>`, verify generated config.pbtxt contains `max_tokens_in_paged_kv_cache` with the configured value and `kv_cache_free_gpu_mem_fraction` is empty

### Implementation for User Story 1

- [X] T008 [US1] Add setup log message distinguishing token-based vs fraction-based KV cache allocation in src/setup_repo.py (e.g., `KV cache: 2048 tokens (absolute)` vs `KV cache: 90% free GPU memory (fraction)`) per cli-contract.md
- [X] T009 [US1] Add unit test for setup log output with/without `kv_cache_tokens` in tests/unit/test_setup_repo.py
- [X] T010 [US1] Verify backward compatibility: models without `kv_cache_tokens` still get fraction-based allocation (covered by existing tests, confirm no regressions with `just check`)

**Checkpoint**: US1 complete — `just setup <model>` produces correct config.pbtxt for both token-based and fraction-based models

---

## Phase 4: User Story 2 — Load Multiple Models Simultaneously (Priority: P2)

**Goal**: Load multiple models into Triton at the same time so they can serve requests concurrently

**Independent Test**: Load two 7B-class models with token budgets, send requests to each independently, confirm both respond correctly

### Implementation for User Story 2

- [X] T011 [US2] Verify existing `just load` / `just unload` commands work for sequential multi-model loading — load model A, then load model B, confirm both are serving via health checks in src/triton_client.py (likely no code changes needed, just validation)
- [X] T012 [US2] Run manual integration test: load two models with `kv_cache_tokens` set, send chat requests to each, confirm both respond without interference

**Checkpoint**: US2 complete — two models can be loaded and serve simultaneously

---

## Phase 5: User Story 3 — Registry Status Dashboard (Priority: P3)

**Goal**: Single command showing lifecycle state (built/setup/loaded/responsive) of every registered model

**Independent Test**: Run `just registry-status` and observe a table with correct states for each model, verified against manual checks

### Implementation for User Story 3

- [X] T013 [US3] Implement `get_loaded_models()` in src/triton_client.py — query `GET /v2/repository/index`, filter for top-level pipeline names, return list of loaded model keys
- [X] T014 [P] [US3] Add unit tests for `get_loaded_models()` in tests/unit/test_triton_client.py (mock Triton API responses: models loaded, no models, server unavailable)
- [X] T015 [US3] Implement `registry_status()` function in src/triton_client.py — iterate registered models, check built (engine dir exists), setup (model_repo dir exists), loaded (from `get_loaded_models()`), responsive (inference health check); format as aligned table per cli-contract.md
- [X] T016 [US3] Add unit tests for `registry_status()` in tests/unit/test_triton_client.py (mock filesystem and Triton responses for various model states, Triton unavailable case)
- [X] T017 [US3] Wire `registry-status` CLI subcommand in src/triton_client.py `__main__` block to call `registry_status()`
- [X] T018 [US3] Add `registry-status` recipe to justfile: `uv run python -m src.triton_client registry-status`

**Checkpoint**: US3 complete — `just registry-status` displays accurate lifecycle state table

---

## Phase 6: User Story 4 — Evaluate Specific Model in Multi-Model Environment (Priority: P4)

**Goal**: Run evaluations against a specific model while others are co-resident, with metadata tracking

**Independent Test**: Load two models, run `just eval-latency <model-key>`, confirm eval targets only that model and result JSON includes `co_resident_models`

### Implementation for User Story 4

- [X] T019 [US4] Add `get_co_resident_models(target_model_key)` helper in src/triton_client.py — calls `get_loaded_models()` and removes target model key from list
- [X] T020 [P] [US4] Add unit test for `get_co_resident_models()` in tests/unit/test_triton_client.py
- [X] T021 [US4] Modify eval result dict in src/eval_latency.py to include `co_resident_models` field by calling `get_co_resident_models()` — empty list when solo, list of keys when multi-model; omit field if Triton unreachable for query
- [X] T022 [P] [US4] Modify eval result dict in src/eval_throughput.py to include `co_resident_models` field (same pattern as T021)
- [X] T023 [P] [US4] Modify eval result dict in src/eval_vision.py to include `co_resident_models` field (same pattern as T021)
- [X] T024 [P] [US4] Add unit tests for `co_resident_models` in eval result in tests/unit/test_eval_latency.py
- [X] T025 [P] [US4] Add unit tests for `co_resident_models` in eval result in tests/unit/test_eval_throughput.py
- [X] T026 [P] [US4] Add unit tests for `co_resident_models` in eval result in tests/unit/test_eval_vision.py

**Checkpoint**: US4 complete — eval commands produce results with co-resident model metadata

---

## Phase 7: User Story 5 — KV Cache Token Budget Research (Priority: P5)

**Goal**: Determine appropriate KV cache token budgets for 7B-class models and document trade-offs

**Independent Test**: Run benchmarks at multiple token budget levels, produce documented findings with recommended values

### Implementation for User Story 5

- [X] T027 [US5] Run eval-latency at multiple `kv_cache_tokens` values (1024, 2048, 4096, 8192) for one FP16 and one FP8 model — record throughput and latency at each level
- [X] T028 [US5] Run dual-model serving test at chosen token budgets — confirm two models fit in 32 GB VRAM and both respond correctly
- [X] T029 [US5] Document findings and recommended token budgets in docs/usage.md — include per-model-type recommendations and memory-vs-throughput trade-off guidance
- [X] T030 [US5] Update `kv_cache_tokens` values in models.toml based on research findings (replace initial conservative values with empirically validated ones)

**Checkpoint**: US5 complete — documented token budget recommendations with supporting data

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, cleanup, and validation

- [X] T031 [P] Update docs/usage.md with multi-model serving workflow (configure budgets → setup → load multiple → status → eval → unload) per quickstart.md
- [X] T032 [P] Add `registry-status` documentation to docs/usage.md with example output per cli-contract.md
- [X] T033 Run `just check` to confirm all tests pass and no regressions
- [X] T034 Run quickstart.md validation end-to-end: configure budgets → setup two models → load both → registry-status → eval one → unload

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately
- **Foundational (Phase 2)**: Depends on Phase 1 — BLOCKS all user stories
- **US1 (Phase 3)**: Depends on Phase 2 — foundational KV cache changes
- **US2 (Phase 4)**: Depends on Phase 3 — needs token budgets configured to load multiple models
- **US3 (Phase 5)**: Depends on Phase 2 — can start after foundational, independent of US1/US2
- **US4 (Phase 6)**: Depends on Phase 5 (US3) — uses `get_loaded_models()` from US3
- **US5 (Phase 7)**: Depends on US1+US2 — needs working multi-model serving to benchmark
- **Polish (Phase 8)**: Depends on all user stories being complete

### User Story Dependencies

- **US1 (P1)**: Depends on Foundational only — MVP delivery point
- **US2 (P2)**: Depends on US1 — needs token budgets to safely load multiple models
- **US3 (P3)**: Depends on Foundational only — independent of US1/US2
- **US4 (P4)**: Depends on US3 — reuses `get_loaded_models()`
- **US5 (P5)**: Depends on US1+US2 — research requires working multi-model serving

### Within Each User Story

- Unit tests alongside implementation (same phase)
- Core logic before CLI wiring
- Story complete before moving to next priority

### Parallel Opportunities

- T004 and T006 can run in parallel (different test files)
- US3 (registry-status) can be developed in parallel with US1+US2
- T014 can run in parallel with T013 if interfaces are defined first
- T021, T022, T023 can all run in parallel (different eval files)
- T024, T025, T026 can all run in parallel (different test files)
- T031 and T032 can run in parallel (different doc sections)

---

## Parallel Example: User Story 4

```bash
# These can all run in parallel (different files, no dependencies):
Task T022: "Modify eval result dict in src/eval_throughput.py"
Task T023: "Modify eval result dict in src/eval_vision.py"
Task T024: "Add unit tests in tests/unit/test_eval_latency.py"
Task T025: "Add unit tests in tests/unit/test_eval_throughput.py"
Task T026: "Add unit tests in tests/unit/test_eval_vision.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL — blocks all stories)
3. Complete Phase 3: User Story 1
4. **STOP and VALIDATE**: Run `just setup <model>` and verify config.pbtxt
5. Token-based KV cache allocation working — MVP delivered

### Incremental Delivery

1. Setup + Foundational → `kv_cache_tokens` wired through registry and setup
2. US1 → Token-based config.pbtxt generation validated (MVP!)
3. US2 → Two models loaded and serving simultaneously
4. US3 → `just registry-status` shows all model lifecycle states
5. US4 → Eval commands include co-resident metadata
6. US5 → Token budgets empirically validated and documented
7. Polish → Docs updated, full end-to-end validation

---

## Notes

- [P] tasks = different files, no dependencies
- [Story] label maps task to specific user story for traceability
- Each user story should be independently completable and testable
- Commit after each task or logical group
- Stop at any checkpoint to validate story independently
- No engine rebuilds required — `kv_cache_tokens` is a runtime config.pbtxt parameter
