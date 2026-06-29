# Sprint 007 — Tool-calling fixes (non-streaming)

**Branch:** `feat/tool-calling-fix`
**Work item:** korg WI #94 (tool_calls not emitted) — coordinated with trt-llm-langchain WI #95
**Status:** implemented; validated live across the chat registry on the GPU host

## Background

While building `trt-llm-langchain` (`ChatTrtLlm`), `bind_tools(...)` returned empty `tool_calls`.
The research (trt-llm-langchain `docs/tool-call-research/`) suggested either prompt-injection
fallback or a parser/model mismatch. This sprint diagnosed it on hardware and fixed it.

## Diagnosis (what was actually wrong)

The proxy's tool path was **structurally fine** — it injects tools via the model chat template
and parses `tool_calls` on the **non-streaming** path. Two real issues:

1. **We had tested the wrong model.** The original failure was on `qwen2_5-coder-7b-fp16`. On
   **Llama 3.1 8B**, tool calling worked end-to-end immediately (model emitted
   `{"name":...,"parameters":...}`, parser extracted it).
2. **The per-architecture parsers were too strict for what models actually emit**, and the
   request schema rejected object-form `tool_choice`. Raw outputs captured on the GPU host:
   - Llama 3.1 8B fp16: emitted the call **twice** + commentary (no clean stop) → duplicate calls.
   - Qwen2.5-Coder: emitted `<function_call>…</function_call>` (not `<tool_call>`) and, at fp8, a
     code-fenced ```json object — neither matched `_parse_qwen`.
   - Mistral 7B: emitted a **bare** `[{...}]` JSON array without the `[TOOL_CALLS]` prefix.
   - Phi 3.5: no tool syntax at all (no native tool support).

## Fix (shipped)

- **`src/tool_parsers.py`** — made parsers tolerant of real outputs, and dedup duplicates:
  - Qwen: accept `<function_call>` as well as `<tool_call>`; fall back to bare / code-fenced
    JSON objects.
  - Mistral: fall back to a bare leading JSON array when `[TOOL_CALLS]` is absent.
  - Accept `arguments` **or** `parameters`; `parse_tool_calls` now drops exact-duplicate
    (name, arguments) calls (fixes the Llama 3.1 8B repeat).
- **`src/openai_proxy.py` + `src/chat_templates.py`** — `tool_choice` now accepts a string **or**
  an object (`{"type":"function",...}`), so clients forcing a specific tool (e.g. LangChain
  `with_structured_output(method="function_calling")`) no longer 422.
- **`tests/unit/test_tool_parsers.py`** — added cases for `<function_call>`, fenced JSON, bare
  Mistral array, and dedup. (237 unit tests pass.)

## Validation (live, GPU host, non-streaming)

`bind_tools([add]).invoke("What is 2 + 3? Use the add tool.")` via `ChatTrtLlm` → proxy:

| Model | tool_calls | Notes |
|---|---|---|
| llama-3_1-8b-fp16 | ✅ 1 | was 2 (dup) → deduped |
| llama-3_1-8b-fp8 | ✅ 1 | clean |
| llama-3_1-8b-awq | ✅ 1 | clean |
| qwen2_5-coder-7b-fp16 | ✅ 1 | via `<function_call>` |
| qwen2_5-coder-7b-fp8 | ✅ 1 | via fenced-JSON fallback |
| mistral-7b-fp16 | ✅ 1 | via bare-array fallback |
| phi-3_5-mini-fp16 | ❌ 0 | no native tool support (model limitation) |

Also verified `with_structured_output(method="function_calling")` → `Person(name='Ada Lovelace',
age=36)` on Llama after the `tool_choice` object fix.

## Scope / not in this sprint

- **Streaming tool calls remain unsupported** (the streaming path still emits text only; documented
  since sprint 005). Adding streamed `delta.tool_calls` assembly is a separate, larger effort.
- Phi tool support is a model limitation, not fixable in the parser.
