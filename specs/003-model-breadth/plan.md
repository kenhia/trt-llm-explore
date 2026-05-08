# Implementation Plan: Model Breadth

**Branch**: `003-model-breadth` | **Date**: 2026-05-08 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `specs/003-model-breadth/spec.md`

## Summary

Expand the harness from a single-architecture tool (Llama) to a multi-architecture
comparison platform. Add Qwen, Mistral, and Phi model support via registry entries
and converter mappings. Introduce throughput evaluation (concurrent request testing)
and structured VRAM profiling (baseline/loaded/peak). Add vision model support
(LLaVA 1.5 7B) with two-stage build pipeline and native Triton protocol eval.

## Technical Context

**Language/Version**: Python 3.13 via uv (>=3.11 per pyproject.toml)  
**Primary Dependencies**: `requests` (runtime); `pytest`, `ruff` (dev)  
**Storage**: JSON files in `results/` directory  
**Testing**: `pytest` with unit tests in `tests/unit/`  
**Target Platform**: Linux (Ubuntu 24.04), NVIDIA RTX 5090 (32 GB VRAM)  
**Project Type**: CLI test harness  
**Performance Goals**: Throughput eval must handle 1–4 concurrent requests without framework overhead dominating measurements  
**Constraints**: 32 GB VRAM — one FP16 engine at a time; max concurrency ~4 for 7B+ models  
**Scale/Scope**: 6–10 model entries in registry, 3–4 architectures, 2–3 eval suites

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | Notes |
|-----------|--------|-------|
| I. Config-Driven Model Management | PASS | New models added via models.toml entries only. Converter paths added to CONVERTER_PATHS in common.py. |
| II. Reproducible & Isolated Builds | PASS | Same Docker-based build pipeline. No changes to container or build isolation. |
| III. VRAM Budget Discipline | PASS | All new entries will declare `expected_vram_gb`. Throughput eval respects single-engine constraint. |
| IV. Test-Driven Development | PASS | All new modules (eval_throughput, vram profiling) will have unit tests first. |
| V. Code Standards Gate | PASS | ruff format + ruff check + pytest before all commits. |
| VI. Documentation from Day One | PASS | README, usage.md, setup.md updated as part of definition of done. |
| VII. Simplicity & Intentional Design | PASS | Minimal additions: new converter entries, one new eval module, VRAM helpers. No unnecessary abstractions. |

## Project Structure

### Documentation (this feature)

```text
specs/003-model-breadth/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
└── tasks.md             # Phase 2 output (/speckit.tasks command)
```

### Source Code (repository root)

```text
src/
├── build.py             # Engine build orchestration (existing, extended for vision two-stage builds)
├── chat.py              # Interactive CLI chat (existing, no changes)
├── common.py            # Shared constants — CONVERTER_PATHS extended (existing)
├── eval_compare.py      # Comparison reports (existing, extended for throughput/VRAM)
├── eval_latency.py      # Latency evaluation (existing, VRAM profiling added)
├── eval_throughput.py   # NEW — concurrent request throughput testing
├── eval_vision.py       # NEW — vision model evaluation via native Triton protocol
├── registry.py          # TOML registry loader (existing, no changes)
├── setup_repo.py        # Model repo setup (existing, extended for multimodal templates)
└── triton_client.py     # Triton API client (existing, no changes)

tests/
└── unit/
    ├── test_build_quant.py     # Existing build tests
    ├── test_build_vision.py    # NEW — vision build pipeline tests
    ├── test_eval_compare.py    # Existing compare tests
    ├── test_eval_latency.py    # Existing latency tests (extended for VRAM)
    ├── test_eval_throughput.py # NEW — throughput eval tests
    ├── test_eval_vision.py     # NEW — vision eval tests
    └── test_registry.py        # Existing registry tests

models.toml              # Extended with Qwen, Mistral, Phi, and quantized variants
prompts/                 # Existing suites + any new architecture-specific suites
results/                 # Eval output (existing structure)
```

**Structure Decision**: Continues the existing single-project flat layout under `src/`.
Two new modules (`eval_throughput.py`, `eval_vision.py`) with corresponding test files.
All other changes are extensions to existing files.
