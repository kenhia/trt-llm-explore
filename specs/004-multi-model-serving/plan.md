# Implementation Plan: Multi-Model Serving

**Branch**: `004-multi-model-serving` | **Date**: 2026-05-09 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `specs/004-multi-model-serving/spec.md`

## Summary

Enable deterministic multi-model serving on a single RTX 5090 (32 GB VRAM) by
replacing fraction-based KV cache allocation with absolute token budgets. Add
optional `kv_cache_tokens` field to the model registry, wire it through
`build_variable_map()` to emit `max_tokens_in_paged_kv_cache` in config.pbtxt,
add a `just registry-status` dashboard showing per-model lifecycle state, and
extend eval result JSON with co-resident model metadata.

## Technical Context

**Language/Version**: Python 3.13 via uv (>=3.11 per pyproject.toml)  
**Primary Dependencies**: `requests` (runtime); `pytest`, `ruff` (dev)  
**Storage**: JSON files in `results/`, TOML registry in `models.toml`  
**Testing**: `pytest` with unit tests in `tests/unit/`, 137 existing tests  
**Target Platform**: Linux (Ubuntu 24.04), NVIDIA RTX 5090 (32 GB VRAM)  
**Project Type**: CLI test harness  
**Performance Goals**: `registry-status` completes in <5 seconds  
**Constraints**: 32 GB VRAM — multi-model serving requires deterministic KV cache budgets  
**Scale/Scope**: 8 model entries in registry, 4 architectures, 4 eval suites

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | Notes |
|-----------|--------|-------|
| I. Config-Driven Model Management | PASS | `kv_cache_tokens` added as optional field to `models.toml`. `build_variable_map()` reads it from config dict — no hardcoded values. |
| II. Reproducible & Isolated Builds | PASS | No engine rebuild changes. `kv_cache_tokens` is a runtime config.pbtxt parameter, not a build parameter. |
| III. VRAM Budget Discipline | UPDATE NEEDED | Constitution currently says "Only one FP16 engine may be loaded at a time." This sprint explicitly enables multi-model serving. The principle's intent (prevent OOM) is preserved via deterministic token budgets. Constitution Principle III wording will need amendment. |
| IV. Test-Driven Development | PASS | All new code (registry validation, variable map changes, registry-status, co-resident metadata) gets unit tests first. |
| V. Code Standards Gate | PASS | `ruff format` + `ruff check` + `pytest` before all commits. |
| VI. Documentation from Day One | PASS | `usage.md` updated with multi-model workflow. Token budget guidance documented. |
| VII. Simplicity & Intentional Design | PASS | Minimal changes: one new optional field, one new `just` recipe, metadata addition to eval output. No new abstractions. |

## Project Structure

### Documentation (this feature)

```text
specs/004-multi-model-serving/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
│   └── cli-contract.md
└── tasks.md             # Phase 2 output (NOT created by /speckit.plan)
```

### Source Code (repository root)

```text
src/
├── registry.py          # MODIFY: validate optional kv_cache_tokens field
├── setup_repo.py        # MODIFY: build_variable_map() reads kv_cache_tokens
├── triton_client.py     # MODIFY: add get_loaded_models(), co-resident query
├── eval_latency.py      # MODIFY: add co_resident_models to result JSON
├── eval_throughput.py   # MODIFY: add co_resident_models to result JSON
├── eval_vision.py       # MODIFY: add co_resident_models to result JSON
└── common.py            # No changes expected

tests/
└── unit/
    ├── test_registry.py       # MODIFY: test kv_cache_tokens validation
    ├── test_setup_repo.py     # MODIFY: test variable map with kv_cache_tokens
    ├── test_triton_client.py  # NEW: test get_loaded_models, registry-status
    ├── test_eval_latency.py   # MODIFY: test co-resident metadata
    ├── test_eval_throughput.py # MODIFY: test co-resident metadata
    └── test_eval_vision.py    # MODIFY: test co-resident metadata

models.toml              # MODIFY: add kv_cache_tokens to model entries
justfile                 # MODIFY: add registry-status recipe
```

**Structure Decision**: Existing single-project flat structure. All changes are
modifications to existing files plus one new test file. No new source modules.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Constitution III amendment (single-model → multi-model) | Multi-model serving is the explicit goal of this sprint | The single-model constraint was a safety guard, not an architectural requirement. Token budgets provide equivalent safety. |
