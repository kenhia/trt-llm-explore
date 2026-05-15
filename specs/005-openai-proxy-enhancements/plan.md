# Implementation Plan: OpenAI Proxy Enhancements

**Branch**: `005-openai-proxy-enhancements` | **Date**: 2026-05-14 | **Spec**: [spec.md](spec.md)  
**Input**: Feature specification from `specs/005-openai-proxy-enhancements/spec.md`

## Summary

Enhance the OpenAI-compatible proxy to support array-format content, SSE
streaming, Jinja2 chat template rendering, tool calling, and token usage counts.
Produce a hand-off document for the multae-viae project. This requires enabling
Triton decoupled mode, mounting tokenizer configs into the proxy container,
adding jinja2 as a dependency, and implementing architecture-specific tool call
parsing for Llama 3.1, Qwen 2.5, and Mistral v0.3.

## Technical Context

**Language/Version**: Python 3.13 via uv (>=3.11 per pyproject.toml)  
**Primary Dependencies**: `fastapi`, `uvicorn`, `requests`, `jinja2` (runtime); `httpx`, `pytest`, `ruff` (dev)  
**Storage**: N/A (stateless proxy)  
**Testing**: `pytest` with unit tests in `tests/unit/`, 177 existing tests (173 pass, 4 skipped)  
**Target Platform**: Linux (Ubuntu 24.04), NVIDIA RTX 5090 (32 GB VRAM)  
**Project Type**: Stateless HTTP proxy (FastAPI, containerized)  
**Performance Goals**: First streaming token within 2 seconds of request submission  
**Constraints**: Proxy container must remain lightweight (python:3.12-slim base)  
**Scale/Scope**: 9 registered models, 4 architectures (llama, qwen, phi; mistral uses llama architecture with distinct tool format)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | Notes |
|-----------|--------|-------|
| I. Config-Driven Model Management | PASS | No registry schema changes. Tokenizer config paths derived from existing `hf_repo` entries. |
| II. Reproducible & Isolated Builds | PASS | No engine rebuilds required. `decoupled_mode = true` is a setup-time config change — run `just setup-all` after. |
| III. VRAM Budget Discipline | PASS | No VRAM impact. The proxy runs on CPU in a separate container. |
| IV. Test-Driven Development | PASS | All new proxy code gets unit tests first. Existing 177 tests must continue passing. |
| V. Code Standards Gate | PASS | `ruff format` + `ruff check` + `pytest` before all commits. |
| VI. Documentation from Day One | PASS | Hand-off document (`docs/openai-proxy-handoff.md`) is an explicit deliverable. `docs/usage.md` updated. |
| VII. Simplicity & Intentional Design | PASS | Minimal additions: jinja2 rendering, SSE relay, tool call parsing. No new abstractions beyond what the spec requires. |

## Project Structure

### Documentation (this feature)

```text
specs/005-openai-proxy-enhancements/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
│   └── cli-contract.md  # justfile recipes & proxy endpoint contract
└── tasks.md             # Phase 2 output (created by /speckit.tasks)
```

### Source Code (repository root)

```text
src/
├── openai_proxy.py      # Enhanced proxy (streaming, templates, tools)
├── chat_templates.py    # NEW — Jinja2 template loader + renderer
├── tool_parsers.py      # NEW — Architecture-specific tool call parsers
└── ...                  # Existing unchanged modules

tests/unit/
├── test_openai_proxy.py # Enhanced proxy tests
├── test_chat_templates.py # NEW — Template rendering tests
├── test_tool_parsers.py # NEW — Tool call parsing tests
└── ...

docs/
├── openai-proxy-handoff.md # NEW — Hand-off document for multae-viae
├── usage.md              # Updated with streaming + tool calling sections
└── setup.md              # Updated with decoupled_mode note

Dockerfile.proxy          # Updated: add jinja2, mount tokenizer configs
compose.yaml              # Updated: volume mount for tokenizer configs
```

**Structure Decision**: Single-project layout. New modules `chat_templates.py`
and `tool_parsers.py` keep template rendering and tool parsing separate from
the proxy's HTTP layer, following the existing pattern where `registry.py`,
`triton_client.py`, etc. are focused single-purpose modules.

## Key Design Decisions

### D1: Decoupled Mode for Streaming

Set `${decoupled_mode}` to `"true"` in `setup_repo.py`'s variable map. This
enables Triton's `/v2/models/{model}/generate_stream` SSE endpoint. Requires
re-running `just setup-all` but no engine rebuild. Non-streaming requests
continue to work with `stream: false` in the payload.

### D2: Jinja2 Template Rendering (No HuggingFace Dependency)

Render chat templates using pure `jinja2` — no `transformers` library needed.
Load `chat_template` string from each model's `tokenizer_config.json`, render
with `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`.
The proxy container mounts the host's model directory (read-only) to access
tokenizer configs.

### D3: `accumulate_tokens = false` (Default)

Use Triton's default where each streaming chunk's `text_output` contains only
the newly generated token(s). This maps directly to OpenAI's `delta.content`
without diffing. If tokenizer decoding issues arise (e.g., multi-byte character
splits), this can be changed to `true` per-model.

### D4: Architecture-Specific Tool Call Parsing

Tool call parsing is model-architecture-specific:

| Architecture | Tool Call Format | Tool Result Role |
|---|---|---|
| Llama 3.1 | JSON object `{"name":..., "parameters":...}` + `<\|eot_id\|>` | `ipython` |
| Qwen 2.5 | `<tool_call>{"name":..., "arguments":...}</tool_call>` | `tool` (rendered as user with `<tool_response>` tags) |
| Mistral v0.3 | `[TOOL_CALLS] [{"name":..., "arguments":..., "id":"..."}]` | `tool` |
| Phi 3.5 | **No native tool support** | N/A |

The proxy inspects the model's architecture (from registry) to select the
correct parser. An optional `tool_format` registry field overrides the
architecture-based default — this is needed for Mistral, which uses
`architecture = "llama"` (TRT-LLM treats it as a llama variant) but has a
distinct tool call output format. When `tool_format` is absent, the proxy
falls back to the `architecture` value. Models without tool support (phi,
vision models) return plain text completions when tools are provided.

### D5: Token Counting Strategy

Triton's generate endpoint does not include token counts in the response JSON.
For completion tokens: count streaming chunks (each chunk ≈ one token with
`accumulate_tokens=false`). For prompt tokens: load the model's tokenizer
vocabulary and count input tokens using a fast tokenizer if available, otherwise
fall back to `-1`. When exact counting is unavailable, fall back gracefully.

### D6: Proxy Container Tokenizer Access

Mount `$TRTLLM_HOME/models/` read-only into the proxy container at
`/workspace/models/`. The proxy loads `tokenizer_config.json` from
`/workspace/models/{model_key}/tokenizer_config.json` at request time
(with caching). This avoids copying files and stays in sync with the host.

### D7: Special Token Handling with Chat Templates

When the proxy renders the prompt with the model's Jinja2 chat template, the
resulting text already contains the correct special tokens and structure. The
Triton preprocessing pipeline's `add_special_tokens` must be set appropriately
to avoid double-applying BOS/EOS tokens. This may require per-model tuning
during integration testing.

## Constitution Check — Post-Design Re-Evaluation

All 7 principles remain PASS after Phase 1 design:

- **I. Config-Driven**: No registry schema changes. Architecture field (already
  present) used to select tool parsers.
- **II. Reproducible Builds**: `decoupled_mode = true` is a setup-time config
  change. Engines are untouched.
- **III. VRAM Budget**: Proxy runs on CPU. jinja2 adds ~2 MB to container, no
  GPU impact.
- **IV. TDD**: Two new test modules planned (`test_chat_templates.py`,
  `test_tool_parsers.py`). Existing tests unaffected.
- **V. Code Standards**: No exemptions needed.
- **VI. Documentation**: Hand-off document is an explicit deliverable.
- **VII. Simplicity**: Two focused modules (template rendering, tool parsing)
  rather than a monolithic proxy. No unnecessary abstractions.
