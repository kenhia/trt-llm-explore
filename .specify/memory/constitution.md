<!--
═══════════════════════════════════════════════════════════════════════════
SYNC IMPACT REPORT - Constitution Creation
═══════════════════════════════════════════════════════════════════════════

Version: 1.0.0 → 1.1.0 (added Documentation from Day One principle)
Change Type: MINOR (new principle added)

Project Context:
  - Project Name: trt-llm-explore (TRT-LLM Model Exploration Harness)
  - Hardware: NVIDIA RTX 5090, 32 GB VRAM
  - Technology Stack: Python, just, Docker, TOML, Triton

Established Principles:
  - I. Config-Driven Model Management
  - II. Reproducible & Isolated Builds
  - III. VRAM Budget Discipline
  - IV. Test-Driven Development (TDD)
  - V. Code Standards Gate
  - VI. Documentation from Day One
  - VII. Simplicity & Intentional Design

Added Sections:
  - Technology & Environment Requirements
  - Development Workflow (Pre-Commit, Terminal Reuse, Docker)
  - Governance

Templates requiring updates:
  ✅ plan-template.md - Constitution Check section ready for validation
  ✅ spec-template.md - Requirements section aligns with principles
  ✅ tasks-template.md - Task organization supports phased workflow
  No command templates found — none to update

Follow-up TODOs: none

═══════════════════════════════════════════════════════════════════════════
-->

# trt-llm-explore Constitution

## Core Principles

### I. Config-Driven Model Management

All model variants MUST be defined in the model registry (TOML)
before any build or evaluation is attempted. No ad-hoc engine
builds or undocumented model configurations.

- Every model entry MUST specify: `hf_repo`, `architecture`,
  `dtype`, `quant`, `max_batch_size`, `max_input_len`,
  `max_seq_len`, `expected_vram_gb`, and `capabilities`.
- `just` recipes MUST resolve all build parameters from the
  registry — no hardcoded values in scripts.
- Adding a new model variant means adding a registry entry, not
  modifying build scripts.

**Rationale**: A single source of truth for model configurations
prevents drift between what is documented and what is deployed.
Registry-driven builds are auditable, diffable, and reproducible.

### II. Reproducible & Isolated Builds

Engine builds MUST be deterministic and performed inside the
correct container image. Build metadata MUST be recorded.

- Engines MUST be built inside the Triton serving container
  (`nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`),
  never the dev container.
- The serving container MUST be stopped (`docker compose down`)
  before any engine build — both processes require the full GPU.
- Build metadata (image tag, build timestamp, trtllm-build flags,
  source checkpoint) MUST be recorded alongside the engine.
- Template variable substitution for Triton model_repo configs
  MUST be validated — no unresolved `${...}` tokens may remain.

**Rationale**: The POC proved that container mismatch causes
cryptic deserialization errors. Recording build provenance enables
debugging and ensures engines can be rebuilt identically.

### III. VRAM Budget Discipline

The RTX 5090 has 32 GB VRAM. Every model and operation MUST
respect this fixed constraint.

- Every model registry entry MUST declare `expected_vram_gb`.
- Models with `kv_cache_tokens` configured use deterministic,
  absolute KV cache token budgets via `max_tokens_in_paged_kv_cache`.
  Multiple models MAY be loaded simultaneously provided their
  combined VRAM fits within 32 GB.
- Models without `kv_cache_tokens` fall back to fraction-based
  KV cache allocation and SHOULD be the only loaded model.
- Evaluation scripts MUST check `nvidia-smi` VRAM availability
  before loading a model and report clearly if insufficient.
- All model variants MUST declare their VRAM requirements
  in the registry.

**Rationale**: GPU OOM errors present as misleading
deserialization failures. Explicit VRAM budgeting prevents wasted
build time and cryptic runtime errors. Deterministic token budgets
enable predictable multi-model serving.

### IV. Test-Driven Development (TDD)

Testing is **NON-NEGOTIABLE** for all Python code in this project.

- **Red-Green-Refactor**: Write tests first, watch them fail,
  implement, pass, refactor.
- **Unit tests**: All Python modules (registry parsing, config
  generation, eval scoring, CLI logic) MUST have unit tests.
- **Integration tests**: End-to-end tests that exercise the
  build pipeline and evaluation framework against a running
  Triton instance MUST exist for critical paths.
- **Eval reproducibility**: Evaluation prompt suites MUST be
  versioned. Results MUST be reproducible given the same model,
  prompts, and configuration.
- Test coverage MUST NOT decrease with new changes.

**Rationale**: TDD catches bugs early, provides living
documentation, and enables confident refactoring. For a harness
whose purpose is measurement, test correctness is paramount.

### V. Code Standards Gate

All code MUST pass the following checks before commit:

1. **Formatted** — `ruff format` with zero changes required.
2. **Linted** — `ruff check` with no errors or warnings.
3. **Tests** — `pytest` with all tests passing.

**Pre-commit workflow**:

```bash
uv run ruff format .
uv run ruff check --fix .
uv run pytest
```

All three steps MUST complete successfully with zero errors
before the commit is allowed. If any step fails, fix the
errors and rerun ALL three steps from the beginning.

Use of `--unsafe-fixes` MUST be approved by the user before
execution.

**Exemptions**: Only documentation-only commits (Markdown files
with no code blocks, spec files) are exempt.

**Rationale**: Automated gates prevent broken code from entering
the repository. Rerunning all steps after a fix prevents
cascading issues.

### VI. Documentation from Day One

Each iteration (spec/sprint) MUST update relevant documentation:

- **README.md** — project overview and getting started
- **POC reference** — `specs/poc-reference.md` updated as new
  lessons are learned
- **Usage/setup guides** — as features become user-facing
  (e.g., how to add a model, run an eval, interpret results)

Documentation updates are part of the definition of done for
every iteration, not a follow-up task. If a feature changes how
the harness is built, configured, or used, the docs MUST reflect
that before the iteration is complete.

**Rationale**: Documentation written after the fact is rarely
written at all. Treating docs as a deliverable ensures the
harness remains usable as it grows.

### VII. Simplicity & Intentional Design

Every addition MUST justify its complexity. YAGNI applies.

- This is a **test harness**, not a framework. Do not add
  abstractions for hypothetical future models or pipelines.
- Prefer explicit over implicit behavior. A `just` recipe that
  runs three commands is better than a clever abstraction.
- Start with the simplest approach that meets the spec; refactor
  only when measured need arises.
- Defensive coding at system boundaries only (user input, Docker
  API responses, Triton HTTP responses). Trust internal code.
- Do not add features, configuration options, or error handling
  for scenarios that cannot happen on the target hardware.

**Rationale**: A harness that is easy to read and modify serves
its evaluation purpose better than an over-engineered framework.
Complexity in tooling obscures the results it produces.

## Technology & Environment Requirements

### Runtime Environment

| Component | Choice |
|-----------|--------|
| GPU | NVIDIA RTX 5090, 32 GB VRAM |
| OS | Ubuntu 24.04, Driver 595.58.03 |
| Serving | Triton 25.05 (`nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`) |
| Task runner | `just` |
| Model registry | TOML |
| Python deps | `uv` for dependency and virtualenv management |

### Python Tooling

- **Formatter**: `ruff format`
- **Linter**: `ruff check`
- **Test runner**: `pytest`
- **Configuration**: `pyproject.toml` with explicit ruff rule config

### Directory Conventions

| Directory | Purpose | Git tracked |
|-----------|---------|-------------|
| `specs/` | Feature specs and reference docs | Yes |
| `src/` | Python source (CLI, eval, registry) | Yes |
| `tests/` | Unit and integration tests | Yes |
| `results/` | Evaluation result JSON files | Yes |
| `justfile` | Task recipes | Yes |
| `$TRTLLM_HOME/` | Shared engines, models, model_repo | No (external) |

## Development Workflow

### Pre-Commit Validation (MANDATORY)

Before committing ANY changes that include modifications to
source code (`.py`), dependency files (`pyproject.toml`,
`uv.lock`), build configuration, or `justfile`:

1. Run `uv run ruff format .`
2. Run `uv run ruff check --fix .`
3. Run `uv run pytest`

All three MUST pass. See Principle V for details.

### Docker Workflow

- Stop the serving container before engine builds.
- Always build engines inside the Triton serving container.
- Use `just` recipes for all Docker operations — no ad-hoc
  `docker run` commands that bypass the registry.

### Terminal Usage & Reuse

This project uses **peer programming** — the user watches
terminal output in real time. Terminal proliferation makes
tracking difficult.

- Run all commands in the existing terminal unless a technical
  reason requires a new one.
- Chain related commands with `&&` or run sequentially in the
  same session.
- A new background terminal is justified only for long-running
  processes (dev server, Triton) that must stay alive while
  other work continues.
- Kill background terminals when no longer needed.

### Version Control Discipline

- Commit before starting each new phase or major work block.
- Use conventional commit format: `feat:`, `fix:`, `docs:`,
  `test:`, `chore:`.

## Governance

This constitution supersedes all other development practices
for the trt-llm-explore project. All code changes, reviews,
and architectural decisions MUST verify compliance with these
principles.

**Amendment procedure**:

1. Propose the change with rationale.
2. Document the amendment in this file.
3. Update the version number per semantic versioning:
   - **MAJOR**: Principle removal or backward-incompatible
     redefinition.
   - **MINOR**: New principle or materially expanded guidance.
   - **PATCH**: Clarifications, wording, or typo fixes.
4. Update `LAST_AMENDED_DATE`.
5. Propagate changes to dependent templates and documentation.

**Compliance review**: Every commit MUST pass the Code Standards
Gate (Principle V). Registry and VRAM compliance (Principles I,
III) are verified during spec and plan phases.

**Version**: 1.1.0 | **Ratified**: 2026-05-05 | **Last Amended**: 2026-05-05
