# Tasks: Quantization & Comparison

**Input**: Design documents from `specs/002-quantization-comparison/`  
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3, US4)
- Include exact file paths in descriptions

---

## Phase 1: Setup

**Purpose**: Registry extensions, new prompt suites, and shared constants

- [x] T001 Add QUANTIZE_SCRIPT constant and VALID_QUANT_VALUES to src/common.py
- [x] T002 [P] Add FP8 model entry `llama-3_1-8b-fp8` to models.toml per cli-contract.md
- [x] T003 [P] Add INT4 AWQ model entry `llama-3_1-8b-awq` to models.toml per cli-contract.md
- [x] T004 [P] Create chat prompt suite prompts/chat.001.json with 30+ prompts and metadata fields (name, version, capability, warmup_count) per data-model.md
- [x] T005 [P] Create code prompt suite prompts/code.001.json with 30+ prompts and metadata fields per data-model.md
- [x] T006 Migrate existing prompts/latency.001.json to new schema (add name, version, capability, warmup_count fields)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Registry validation and VRAM measurement used by all user stories

- [x] T007 Extend validate_model() in src/registry.py to validate `quant` field against VALID_QUANT_VALUES and validate optional `quantize_args` and `calib_size` types
- [x] T008 [P] Add unit tests for quant validation in tests/unit/test_registry.py (invalid quant value, valid fp8 entry, valid awq entry, optional fields)
- [x] T009 [P] Add get_vram_usage() function to src/common.py that calls `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits` and returns (used_mb, total_mb)
- [x] T010 [P] Add `vram` recipe to justfile that calls `nvidia-smi` to show current VRAM usage

**Checkpoint**: Registry validates quantized entries; VRAM measurement available

---

## Phase 3: User Story 1 — Build FP8-Quantized Engine (Priority: P1) 🎯

**Goal**: Build an FP8 engine via `just build llama-3_1-8b-fp8` with automatic calibration

**Independent Test**: Add FP8 entry to registry → `just build` → `just load` → `just chat` responds coherently

### Tests for User Story 1

- [x] T011 [P] [US1] Add unit tests for quantization path selection in tests/unit/test_build_quant.py — test that `quant == "none"` uses convert_checkpoint.py, `quant == "fp8"` uses quantize.py, default calib_size selection (512 for fp8, 32 for awq), quantize_args values are correctly appended to Docker command, and quantize.py failure returns nonzero exit

### Implementation for User Story 1

- [x] T012 [US1] Add run_quantize() function to src/build.py that runs `/app/examples/quantization/quantize.py` inside the Triton container with --model_dir, --dtype, --qformat, --output_dir, --calib_size, --tp_size 1, and any extra quantize_args from registry
- [x] T013 [US1] Modify build() function in src/build.py to branch on `config["quant"]`: if "none" call run_converter(), otherwise call run_quantize() — update metadata to record quantize script path instead of converter
- [x] T014 [US1] Update write_build_metadata() in src/build.py to include quant format and calibration size in metadata JSON

**Checkpoint**: `just build llama-3_1-8b-fp8` produces a working engine

---

## Phase 4: User Story 2 — Run Eval Suite Against a Model (Priority: P1) 🎯

**Goal**: `just eval <model-key> [suite]` runs a versioned prompt suite with warmup, VRAM measurement, and enhanced result schema

**Independent Test**: Load any FP16 model → `just eval <key>` → JSON result with suite metadata, VRAM snapshot, warmup handling, and aggregate stats

### Tests for User Story 2

- [x] T015 [P] [US2] Add unit tests for prompt suite loading with new schema in tests/unit/test_eval_latency.py — test warmup_count handling, capability field, version field, backward compatibility with old schema (missing new fields)
- [x] T016 [P] [US2] Add unit test for VRAM measurement integration in tests/unit/test_eval_latency.py — test that get_vram_usage() result is included in eval output

### Implementation for User Story 2

- [x] T017 [US2] Extend load_prompt_suite() in src/eval_latency.py to parse new schema fields (name, version, capability, warmup_count) and return a dict with metadata + prompts list; maintain backward compatibility with old format
- [x] T018 [US2] Add warmup handling to run_eval() in src/eval_latency.py — run first N prompts (from suite warmup_count, default 2) but mark them as is_warmup=true and exclude from aggregate stats
- [x] T019 [US2] Add VRAM measurement to run_eval() in src/eval_latency.py — call get_vram_usage() before eval starts and include vram snapshot in result JSON per data-model.md schema
- [x] T020 [US2] Extend result JSON schema in run_eval() to include suite metadata (name, version, capability, prompt_count) per data-model.md
- [x] T021 [US2] Add suite selection CLI argument to src/eval_latency.py — accept optional suite name, resolve to prompts/<suite>.json; if no suite specified and multiple suites match model capabilities, require explicit selection and exit with available options
- [x] T022 [US2] Update `eval-latency` recipe in justfile to accept optional suite argument: `just eval-latency <model-key> [suite]`

**Checkpoint**: `just eval-latency llama-3_1-8b-fp16 chat.001` produces enhanced JSON result file

---

## Phase 5: User Story 3 — Compare Models Side-by-Side (Priority: P2)

**Goal**: `just compare <key1> <key2>` generates a Markdown comparison report

**Independent Test**: Run evals for two model variants → `just compare` → readable Markdown report with side-by-side metrics

### Tests for User Story 3

- [x] T023 [P] [US3] Create tests/unit/test_eval_compare.py with unit tests for comparison logic — test load_latest_result(), calculate_deltas(), generate_report_table() (including VRAM data in test fixtures), handle missing results, handle mismatched suites

### Implementation for User Story 3

- [x] T024 [US3] Create src/eval_compare.py with load_latest_result() function that finds the most recent JSON result file in results/<model-key>/ directory
- [x] T025 [US3] Add calculate_deltas() function to src/eval_compare.py that computes percentage differences between aggregate stats of two or more result files
- [x] T026 [US3] Add generate_report() function to src/eval_compare.py that produces a Markdown comparison report with header, summary table, VRAM comparison, latency distribution (p50/p95/p99), and per-metric winner per data-model.md
- [x] T027 [US3] Add CLI entry point to src/eval_compare.py (main function with argparse) accepting two or more model keys, loading latest results, generating report, writing to results/comparisons/<timestamp>.md
- [x] T028 [US3] Add `compare` recipe to justfile: `just compare key1 key2 [key3...]`

**Checkpoint**: `just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8` produces a report in results/comparisons/

---

## Phase 6: User Story 4 — Build INT4 AWQ Engine (Priority: P3)

**Goal**: `just build llama-3_1-8b-awq` produces a working INT4 AWQ engine

**Independent Test**: Build AWQ engine → load → chat responds coherently (or clear error if unsupported)

### Tests for User Story 4

- [x] T029 [P] [US4] Add unit tests for AWQ-specific args in tests/unit/test_build_quant.py — test that quant=="int4_awq" passes --qformat int4_awq and --awq_block_size from quantize_args to Docker command

### Implementation for User Story 4

- [x] T030 [US4] Verify run_quantize() in src/build.py correctly handles `int4_awq` qformat — the function should already work since quantize.py is format-agnostic; add integration test note if needed

**Checkpoint**: `just build llama-3_1-8b-awq` produces a working engine (or clear error)

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, cleanup, final validation

- [x] T031 Update docs/usage.md with quantization build workflow, eval suite selection, and comparison report generation
- [x] T032 Update docs/setup.md with FP8/AWQ model registry entry examples
- [x] T033 Update README.md with new recipes (compare, vram) and quantization overview
- [x] T034 Run `just check` — all tests pass, format clean, lint clean
- [x] T035 Create results/comparisons/.gitkeep to ensure directory is tracked

---

## Dependencies

```text
Phase 1 (Setup) ──→ Phase 2 (Foundational) ──→ Phase 3 (US1: FP8 Build)
                                              ├──→ Phase 4 (US2: Eval Suite)
                                              └──→ Phase 6 (US4: AWQ Build)
Phase 4 (US2: Eval Suite) ──→ Phase 5 (US3: Comparison)
All Phases ──→ Phase 7 (Polish)
```

**Parallel opportunities**:
- T002, T003, T004, T005 are all independent file creations
- T008, T009, T010 are independent foundational tasks
- T011, T015, T016, T023 are independent test files
- US1 (FP8 Build) and US2 (Eval Suite) can proceed in parallel after Phase 2
- US4 (AWQ Build) can proceed in parallel with US2 and US3 (reuses run_quantize from US1)

## Implementation Strategy

**MVP**: Phase 1-4 (Setup + Foundational + US1 FP8 Build + US2 Eval Suite)  
delivers the ability to build quantized engines and evaluate them against prompt suites.

**Incremental delivery**:
1. US1 (FP8 Build) — can be verified independently with `just build/load/chat`
2. US2 (Eval Suite) — can be verified independently with existing FP16 models
3. US3 (Comparison) — requires eval results from at least two models
4. US4 (AWQ Build) — reuses US1 infrastructure, minimal new code

**Total tasks**: 35
