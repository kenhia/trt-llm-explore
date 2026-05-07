# Implementation Plan: Quantization & Comparison

**Branch**: `002-quantization-comparison` | **Date**: 2026-05-06 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `specs/002-quantization-comparison/spec.md`

## Summary

Extend the Sprint 1 foundation harness with FP8 and INT4 AWQ quantization
support in the build pipeline, a structured eval framework with versioned
prompt suites, and a comparison report generator for side-by-side model
variant analysis.

## Technical Context

**Language/Version**: Python 3.13 (uv-managed, requires >=3.11)  
**Primary Dependencies**: `requests` (runtime); `pytest`, `ruff` (dev)  
**Storage**: JSON files in `results/<model-key>/` (git-tracked)  
**Testing**: `pytest` via `uv run pytest`  
**Target Platform**: Linux (Ubuntu 24.04), NVIDIA RTX 5090, Docker  
**Project Type**: CLI harness (scripts invoked via `just` recipes)  
**Performance Goals**: Full eval suite (10 prompts) completes in <5 min per model  
**Constraints**: 32 GB VRAM; one FP16 engine at a time; FP8 engines ~9 GB  
**Scale/Scope**: 2-4 model variants (FP16/FP8/AWQ of same base model)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | Notes |
|-----------|--------|-------|
| I. Config-Driven Model Management | ✅ PASS | FP8/AWQ variants added to `models.toml` with all required fields |
| II. Reproducible & Isolated Builds | ✅ PASS | Quantization runs inside Triton container; calibration args recorded in registry |
| III. VRAM Budget Discipline | ✅ PASS | FP8 `expected_vram_gb` declared; eval checks VRAM before load |
| IV. Test-Driven Development | ✅ PASS | Unit tests for quantization path selection, eval scoring, comparison logic |
| V. Code Standards Gate | ✅ PASS | `just check` required before commit |
| VI. Documentation from Day One | ✅ PASS | Usage docs updated with quantization and comparison workflows |
| VII. Simplicity & Intentional Design | ✅ PASS | Extends existing modules; no new abstractions beyond what spec requires |

## Project Structure

### Documentation (this feature)

```text
specs/002-quantization-comparison/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
└── tasks.md             # Phase 2 output (/speckit.tasks)
```

### Source Code (repository root)

```text
src/
├── build.py             # Extended: quantization path (FP8 calibration, AWQ)
├── eval_latency.py      # Extended: prompt suite selection, enhanced result schema
├── eval_compare.py      # NEW: comparison report generator
├── registry.py          # Extended: validate quantize_args field
├── common.py            # Shared utilities
├── chat.py              # Unchanged
├── setup_repo.py        # Unchanged
└── triton_client.py     # Unchanged

tests/
├── unit/
│   ├── test_build_quant.py    # NEW: quantization build path tests
│   ├── test_eval_compare.py   # NEW: comparison report logic tests
│   ├── test_eval_latency.py   # Extended: prompt suite selection tests
│   └── test_registry.py       # Extended: quantize_args validation
└── integration/
    └── test_triton_pipeline.py  # Unchanged

prompts/
├── latency.001.json     # Existing (Sprint 1)
├── chat.001.json        # NEW: multi-turn conversation suite
└── code.001.json        # NEW: code generation suite

results/
├── <model-key>/
│   └── <timestamp>.json   # Extended schema with VRAM, suite metadata
└── comparisons/
    └── <timestamp>.md     # NEW: generated comparison reports
```

**Structure Decision**: Single `src/` project with new `eval_compare.py`
module and extended existing modules. No new abstractions or packages.

## Complexity Tracking

No constitution violations. All changes extend existing modules within the
established single-project structure.
