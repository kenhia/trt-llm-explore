# Tasks: Foundation Harness

**Input**: Design documents from `/specs/001-foundation-harness/`  
**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/

**Tests**: Included per constitution Principle IV (TDD is NON-NEGOTIABLE). Test tasks precede their corresponding implementation tasks.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- **Source**: `src/` at repository root
- **Tests**: `tests/unit/`, `tests/integration/` at repository root
- **Config**: `models.toml`, `justfile`, `compose.yaml`, `pyproject.toml` at repository root

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and basic structure

- [x] T001 Create pyproject.toml with `requires-python = \">=3.11\"`, dependencies (openai for chat/eval, requests for KServe v2 API), ruff config, and pytest config in pyproject.toml
- [x] T002 [P] Create models.toml with `llama-3.1-8b-fp16` and `qwen2.5-coder-7b-fp16` entries per data-model.md ModelVariant schema in models.toml
- [x] T003 [P] Create justfile skeleton with `up` and `down` recipes (Docker Compose wrappers) and placeholder comments for future recipes in justfile
- [x] T004 [P] Create compose.yaml for Triton serving container with GPU flags, ports (8000, 8001, 8002, 9000), `$TRTLLM_HOME` volume mounts, and EXPLICIT model-control mode in compose.yaml

**Checkpoint**: Project builds with `uv sync`, `just up` / `just down` manage the Triton container

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core utilities that ALL user stories depend on

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [x] T005 Create tests/unit/test_common.py with tests for `$TRTLLM_HOME` resolution (set, unset, nonexistent path) and error formatting in tests/unit/test_common.py
- [x] T006 Create src/common.py with `resolve_trtllm_home()`, error formatting helpers, and architecture-to-converter-path mapping in src/common.py

**Checkpoint**: `uv run pytest tests/unit/test_common.py` passes — foundation ready for user stories

---

## Phase 3: User Story 1 — Model Registry (Priority: P1) 🎯 MVP

**Goal**: Define model variants in TOML and query them via CLI — the single source of truth for all downstream operations

**Independent Test**: Add entries to models.toml, run `just registry-list` and `just registry-show`, confirm all fields displayed. No Docker, GPU, or Triton required.

### Tests for User Story 1

> **Write these tests FIRST, ensure they FAIL before implementation**

- [x] T007 [P] [US1] Create tests/unit/test_registry.py with tests for TOML loading, ModelVariant field validation (required fields, value constraints from data-model.md), list formatting, and show detail output in tests/unit/test_registry.py

### Implementation for User Story 1

- [x] T008 [US1] Create src/registry.py with `load_registry()` (tomllib), `validate_model()` (per data-model.md rules), `list_models()` table output, and `show_model()` detail output in src/registry.py
- [x] T009 [US1] Add `registry-list` and `registry-show` recipes to justfile that invoke src/registry.py via `uv run` in justfile

**Checkpoint**: `just registry-list` shows both models, `just registry-show llama-3.1-8b-fp16` displays all fields, invalid entries produce clear errors

---

## Phase 4: User Story 2 — Build Pipeline (Priority: P2)

**Goal**: Build TRT-LLM engines inside the Triton container using registry-specified parameters, with build metadata recorded

**Independent Test**: Run `just build llama-3.1-8b-fp16` against existing HF weights and verify engine + metadata at `$TRTLLM_HOME/engines/llama-3.1-8b-fp16/`

### Implementation for User Story 2

- [x] T010 [US2] Create src/build.py with serving-container-running check, HF weight download (huggingface-cli via Docker), converter dispatch per architecture, trtllm-build invocation, and build_metadata.json recording per data-model.md BuildMetadata schema in src/build.py
- [x] T011 [US2] Add `build` recipe to justfile that reads registry, validates, and invokes src/build.py via `uv run` in justfile

**Checkpoint**: `just build llama-3.1-8b-fp16` produces engine files and build_metadata.json; refuses to run when serving container is active

---

## Phase 5: User Story 3 — Model Repo Auto-Setup (Priority: P3)

**Goal**: Create Triton model_repo pipeline directories with all template variables resolved and cross-references updated — idempotent and validated

**Independent Test**: Run `just setup llama-3.1-8b-fp16`, verify five pipeline directories with zero unresolved `${...}` tokens

### Tests for User Story 3

> **Write these tests FIRST, ensure they FAIL before implementation**

- [x] T012 [P] [US3] Create tests/unit/test_setup_repo.py with tests for `str.replace()` variable substitution, `${...}` residual detection, cross-reference name generation (`{pipeline}_{model-key}` format), and idempotent overwrite behavior in tests/unit/test_setup_repo.py

### Implementation for User Story 3

- [x] T013 [US3] Create src/setup_repo.py with template extraction (docker run to copy from /app/all_models/), variable substitution loop (str.replace per research.md), cross-reference updates (5 locations per poc-reference.md), and post-substitution `${...}` validation scan in src/setup_repo.py
- [x] T014 [US3] Add `setup` recipe to justfile that reads registry, verifies engine exists, and invokes src/setup_repo.py via `uv run` in justfile

**Checkpoint**: `just setup llama-3.1-8b-fp16` creates five `{pipeline}_llama-3.1-8b-fp16` directories under `$TRTLLM_HOME/model_repo/`, validation confirms zero unresolved tokens

---

## Phase 6: User Story 4 — Interactive CLI Chat (Priority: P4)

**Goal**: Interactive terminal chat session with streaming responses, conversation history, per-turn timing, and session commands (/exit, /clear, /model)

**Independent Test**: With Triton running and model loaded, `just chat` provides multi-turn conversation with timing displayed

### Implementation for User Story 4

- [x] T015 [US4] Create src/triton_client.py with KServe v2 helpers: `load_model()` (5-component dependency-order load per api-contract.md, with VRAM availability check against registry `expected_vram_gb` before loading), `unload_model()` (reverse order), `is_model_ready()`, and `is_server_healthy()` in src/triton_client.py
- [x] T016 [US4] Create src/chat.py with OpenAI SDK streaming chat loop (`base_url="http://localhost:9000/v1"`), conversation history, per-turn timing display, `/exit`, `/clear`, `/model` command handling per cli-contract.md, configurable system prompt, multi-line input support (`Ctrl-Enter` to add newline, `Enter` to send), and optional model-key argument that auto-loads the model via triton_client.py if not already loaded in src/chat.py
- [x] T017 [US4] Add `load`, `unload`, and `chat` recipes to justfile that invoke src/triton_client.py and src/chat.py via `uv run` in justfile

**Checkpoint**: `just load llama-3.1-8b-fp16` loads all 5 pipeline components; `just chat` provides clean streaming responses with timing; `/exit`, `/clear`, `/model` work correctly

---

## Phase 7: User Story 5 — Basic Latency Measurement (Priority: P5)

**Goal**: Per-prompt latency measurement with structured JSON output and aggregate statistics (mean, p50, p95, p99)

**Independent Test**: With model loaded, `just eval-latency llama-3.1-8b-fp16` produces JSON results at `results/<model-key>/<timestamp>.json`

### Tests for User Story 5

> **Write these tests FIRST, ensure they FAIL before implementation**

- [x] T018 [P] [US5] Create tests/unit/test_eval_latency.py with tests for aggregate statistics calculation (mean, p50, p95, p99), result JSON schema (EvalResult/PromptResult/AggregateStats per data-model.md), result file path generation, and prompt suite loading from versioned file in tests/unit/test_eval_latency.py

### Implementation for User Story 5

- [x] T019 [US5] Create src/eval_latency.py with prompt suite loading from versioned file (e.g., `prompts/latency.001.json`), prompt suite execution via OpenAI SDK (non-streaming for accurate timing), per-prompt timing/token counting, aggregate statistics calculation, and JSON result output per data-model.md EvalResult schema in src/eval_latency.py. Create initial `prompts/latency.001.json` with a small set of standard test prompts (per constitution Principle IV: eval prompt suites MUST be versioned)
- [x] T020 [US5] Add `eval-latency` recipe to justfile that invokes src/eval_latency.py via `uv run` in justfile

**Checkpoint**: `just eval-latency llama-3.1-8b-fp16` writes JSON with per-prompt and aggregate stats; consecutive runs show <10% variance

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, integration test structure, end-to-end verification

- [x] T021 Create README.md with project overview, prerequisites, quickstart workflow (from quickstart.md), and development commands (format, lint, test) in README.md. Also create `docs/setup.md` (environment setup, prerequisites, initial configuration) and `docs/usage.md` (adding models, running builds, chat, eval). Review and update `specs/poc-reference.md` with any new lessons learned during implementation per constitution Principle VI
- [x] T022 [P] Create tests/integration/test_triton_pipeline.py with integration test structure for model load/unload cycle and chat response verification (requires running Triton) in tests/integration/test_triton_pipeline.py
- [x] T023 [P] Verify end-to-end workflow: registry-list → build → setup → up → load → chat → eval-latency → unload → down. Test both paths: (a) reuse existing POC engine at `$TRTLLM_HOME` (SC-005) and (b) clean setup from scratch (no POC dependency — clean directories and rebuild). Confirms SC-001 through SC-006

**Checkpoint**: README + docs/setup.md + docs/usage.md document the full workflow; poc-reference.md updated; integration test structure is in place; end-to-end verification (both POC-reuse and clean-build paths) confirms SC-001 through SC-006

---

## Dependencies

```
Phase 1 (Setup) ──→ Phase 2 (Foundational) ──→ Phase 3 (US1: Registry)
                                                       │
                                                       ├──→ Phase 4 (US2: Build)
                                                       │
                                                       ├──→ Phase 5 (US3: Model Repo)
                                                       │         │
                                                       │         ▼
                                                       └──→ Phase 6 (US4: Chat) ──→ Phase 7 (US5: Eval)
                                                                                          │
                                                                                          ▼
                                                                                    Phase 8 (Polish)
```

**Story dependencies**:
- US1 (Registry) blocks US2, US3, US4, US5 — all stories read the registry
- US2 (Build) is independent of US3, US4, US5 after US1 — but a built engine is needed to test US3+
- US3 (Model Repo) requires a built engine to test — but code can be written in parallel with US2
- US4 (Chat) requires triton_client.py which US5 also uses — US4 before US5
- US5 (Eval) depends on US4's triton_client.py for model loading

**Parallel opportunities**:
- T002, T003, T004 can all run in parallel (different files, Phase 1)
- T007 (US1 tests) can start as soon as Phase 2 completes
- T012 (US3 tests) can be written in parallel with US2 implementation (different files)
- T018 (US5 tests) can be written in parallel with US4 implementation (different files)
- T021, T022, T023 can all run in parallel (Phase 8)

## Implementation Strategy

**MVP**: Complete through Phase 3 (US1: Registry). At that point, the harness can parse and validate model configurations without needing Docker, GPU, or Triton. This provides immediate value as a configuration management tool.

**Incremental delivery**:
1. **US1 alone**: Registry queries work offline — validates the config-driven approach
2. **US1 + US2**: Engine builds work — validates Docker orchestration
3. **US1 + US2 + US3**: Model repo setup works — validates template substitution
4. **US1–US4**: Full interactive workflow — chat with any registered model
5. **US1–US5**: Quantitative comparison — latency metrics for model selection

**Risk mitigation**: The existing POC engine (`llama-3.1-8b-fp16`) at `$TRTLLM_HOME` enables testing US3–US5 without running a full engine build during development.
