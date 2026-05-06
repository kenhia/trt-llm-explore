# Research: Foundation Harness

**Feature**: 001-foundation-harness  
**Date**: 2026-05-05

## 1. TOML Parsing in Python

**Decision**: Use `tomllib` (stdlib) for all TOML parsing. Target Python ≥3.11 for the host-side `uv`-managed environment.

**Rationale**: The Triton 25.05 container ships Python 3.12. `tomllib` was added to stdlib in 3.11, so it's available both in-container and on-host. The registry is read-only from the harness's perspective, which matches `tomllib`'s read-only API. Zero external dependencies needed.

**Alternatives considered**:
- `tomli` (backport): Only needed for Python <3.11. Unnecessary if `requires-python = ">=3.11"` is set in `pyproject.toml`.
- `tomlkit` / `tomli-w`: Only needed for TOML writing. The harness never writes TOML.

---

## 2. Template Variable Substitution for config.pbtxt

**Decision**: Python `str.replace()` with a dictionary of `${var}` → value mappings. Post-substitution scan for remaining `${` as validation.

**Rationale**: The Triton templates use a simple `${variable_name}` syntax (~20 variables documented in poc-reference.md). `str.replace()` is deterministic, testable, and requires zero dependencies. A loop over a dict handles all substitutions. For cross-reference updates in Python files (5 locations per the POC reference), the same approach works.

The spec requires zero unresolved `${...}` tokens (FR-010). A post-substitution regex scan (`r'\$\{[^}]+\}'`) provides the safety net and is trivial to implement and test.

**Alternatives considered**:
- Jinja2: Adds a dependency and requires converting NVIDIA's `${...}` syntax to `{{ ... }}`. Overkill for key-value replacement.
- `re.sub` with lambda: Slightly more elegant for batch replacement but harder to debug missing variables. `str.replace()` is more explicit.
- sed/envsubst in shell: Loses the Python-side validation step required by FR-010.

---

## 3. OpenAI Chat Completions Client

**Decision**: Use the official `openai` Python SDK with `base_url="http://localhost:9000/v1"`.

**Rationale**: The SDK provides native streaming support (`stream=True`) returning typed chunk objects — exactly what the CLI chat needs for real-time token display. It handles SSE parsing, connection management, and proper error types. The `api_key` parameter is required by the SDK but Triton ignores it — pass any non-empty string. This eliminates ~30 lines of manual SSE plumbing.

**Alternatives considered**:
- Raw `requests`: Requires manual SSE stream parsing (`iter_lines()`, `data:` prefix splitting, JSON decoding, `[DONE]` sentinel handling). No advantage over the SDK.
- `httpx`: Same manual SSE burden. Only useful for async, which a synchronous CLI chat loop doesn't need.

---

## 4. Build Metadata Format

**Decision**: JSON sidecar file (`build_metadata.json`) in the engine output directory alongside `rank0.engine` and `config.json`.

**Rationale**: JSON is human-readable, machine-parseable, and uses stdlib (`json`). Keeping metadata separate from TRT-LLM's own `config.json` avoids any risk of breaking engine deserialization in future TRT-LLM versions. Eval results are also JSON, keeping the tooling consistent: JSON for machine-readable data, TOML for human-authored config.

**Fields recorded**:
- `container_image`: Full image tag used for build
- `build_timestamp`: ISO 8601
- `trtllm_build_flags`: Array of flags passed to `trtllm-build`
- `converter_script`: Path to converter used inside container
- `source_checkpoint`: Path to HF weights
- `model_key`: Registry key this engine was built from
- `registry_snapshot`: Copy of the registry entry at build time

**Alternatives considered**:
- TOML sidecar: Requires a write library (`tomli-w`) since `tomllib` is read-only. Adds a dependency.
- Extend TRT-LLM's `config.json`: Risky — TRT-LLM reads this at engine load. Unknown fields could break future versions.

---

## 5. Model Repo Pipeline Directory Naming

**Decision**: Use full model-key suffixes with hyphens and dots (e.g., `preprocessing_llama-3.1-8b-fp16`).

**Rationale**: Triton's `ModelConfig.name` is a plain string with no character restrictions beyond "no spaces." Linux ext4 supports 255-byte filenames. A name like `preprocessing_llama-3.1-8b-fp16` (36 chars) is well within limits. Hyphens, dots, and underscores are all URL-safe (important for KServe v2 API paths). The `name` field in `config.pbtxt` must match the directory name.

**Naming convention**: `{pipeline}_{model-key}` where `{pipeline}` is one of: `preprocessing`, `tensorrt_llm`, `postprocessing`, `tensorrt_llm_bls`, `ensemble`.

**Alternatives considered**:
- Underscores only (`preprocessing_llama_3_1_8b_fp16`): Loses readability — hyphens and dots match the registry key format.
- Short suffixes (`preprocessing_llama8b`): Loses specificity for multiple variants of the same architecture.

---

## 6. Host vs Container Python Boundary

**Decision**: Registry parsing, model repo setup, CLI chat, and eval run on the **host** (managed by `uv`). Engine builds run **inside** the Triton container via `docker run` / `docker exec`.

**Rationale**: The `just` recipes orchestrate from the host. The host Python code reads the registry, prepares arguments, and invokes Docker commands. The container-side commands (`convert_checkpoint.py`, `trtllm-build`) are invoked via `docker run` with bind mounts to `$TRTLLM_HOME`. The chat and eval tools use HTTP to talk to the running Triton container — no in-container Python needed for those.

Model repo template extraction uses a one-shot `docker run` to copy templates from the container filesystem to a temp directory, then Python performs substitution on the host.

This keeps the host Python environment clean (only `uv`-managed deps) and avoids polluting the container's Python.
