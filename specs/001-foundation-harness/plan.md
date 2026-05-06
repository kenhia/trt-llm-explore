# Implementation Plan: Foundation Harness

**Branch**: `001-foundation-harness` | **Date**: 2026-05-05 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `/specs/001-foundation-harness/spec.md`

## Summary

Build the foundational TRT-LLM model exploration harness: a TOML-driven model registry, parameterized engine build pipeline (Docker-based), automated Triton model_repo setup with template validation, interactive CLI chat via OpenAI-compatible endpoint, and basic per-prompt latency measurement. All operations are exposed as `just` recipes and share `$TRTLLM_HOME` with the existing POC.

## Technical Context

**Language/Version**: Python 3.x (container-provided, ~3.12 in Triton 25.05)  
**Primary Dependencies**: `tomllib` (stdlib, registry parsing), `openai` (chat + eval endpoints), `requests` (KServe v2 model load/unload), `just` (task runner), Docker Compose (container lifecycle)  
**Storage**: JSON files for eval results and build metadata; TOML for model registry; `$TRTLLM_HOME` for engines/weights/model_repo (external, shared with POC)  
**Testing**: `pytest` (unit tests run on host via `uv`); integration tests require running Triton container  
**Target Platform**: Linux (Ubuntu 24.04), NVIDIA RTX 5090 (32 GB VRAM), Driver 595.58.03  
**Project Type**: CLI harness / developer tool  
**Performance Goals**: Latency measurement reproducibility <10% variance across runs; engine build completes without OOM on 32 GB  
**Constraints**: Single GPU, 32 GB VRAM max; one FP16 engine loaded at a time; engine builds and serving cannot run concurrently  
**Scale/Scope**: Single-user developer tool; ~5–10 model variants in registry initially; one model served at a time

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| # | Principle | Status | Notes |
|---|-----------|--------|-------|
| I | Config-Driven Model Management | ✅ PASS | TOML registry is the core entity (US1); FR-016 requires all recipes resolve from registry |
| II | Reproducible & Isolated Builds | ✅ PASS | FR-004 mandates Triton container for builds; FR-007 records metadata; FR-008 blocks concurrent serve+build |
| III | VRAM Budget Discipline | ✅ PASS | Registry requires `expected_vram_gb` (FR-001); EXPLICIT mode enforces one-at-a-time (FR-014) |
| IV | Test-Driven Development (TDD) | ✅ PASS | Unit tests for registry, config gen, eval, CLI; integration tests for Triton pipeline |
| V | Code Standards Gate | ✅ PASS | Pre-commit: ruff format + ruff check + pytest via uv |
| VI | Documentation from Day One | ✅ PASS | README, usage guide for adding models — part of definition of done |
| VII | Simplicity & Intentional Design | ✅ PASS | No abstractions beyond registry; just recipes call scripts directly; FP16-only for Sprint 1 |

**GATE RESULT: PASS** — all seven principles satisfied. No violations to justify.

## Project Structure

### Documentation (this feature)

```text
specs/[###-feature]/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output (/speckit.plan command)
├── data-model.md        # Phase 1 output (/speckit.plan command)
├── quickstart.md        # Phase 1 output (/speckit.plan command)
├── contracts/           # Phase 1 output (/speckit.plan command)
└── tasks.md             # Phase 2 output (/speckit.tasks command - NOT created by /speckit.plan)
```

### Source Code (repository root)

```text
src/
├── registry.py          # TOML registry loader, validator, query CLI
├── build.py             # Engine build orchestration (Docker exec)
├── setup_repo.py        # Model repo template extraction, variable substitution, validation
├── chat.py              # Interactive CLI chat (prompt-response loop)
├── eval_latency.py      # Basic latency measurement
├── triton_client.py     # KServe v2 model load/unload helpers
└── common.py            # Shared utilities ($TRTLLM_HOME resolution, error formatting)

tests/
├── unit/
│   ├── test_registry.py
│   ├── test_setup_repo.py
│   ├── test_eval_latency.py
│   └── test_common.py
└── integration/
    └── test_triton_pipeline.py    # Requires running Triton container

models.toml              # Model registry (checked in)
justfile                 # Task recipes
compose.yaml             # Docker Compose for Triton serving
pyproject.toml           # Python project config (uv, ruff, pytest)
```

**Structure Decision**: Single project layout. All Python source under `src/`, all tests under `tests/`. No packages or frameworks — standalone scripts invoked via `just` recipes. External shared data lives at `$TRTLLM_HOME` (not in the repo).

## Complexity Tracking

> No Constitution Check violations — this section is intentionally empty.
