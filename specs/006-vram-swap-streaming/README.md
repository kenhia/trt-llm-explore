# Sprint 006 — VRAM Reclaim on Model Swap & Streaming (decoupled) Fixes

**Branch:** `006-vram-swap-streaming`
**Work items:** korg WI #91 (priority — blocking `trt-llm-langchain`), WI #90
**Status:** implemented; pending validation on the GPU host and in `trt-llm-langchain`

This sprint addresses two bugs found while building the `trt-llm-langchain`
client (`ChatTrtLlm`). #91 was the blocker (single-GPU hot-swap OOMs); #90 was a
streaming regression that turned out to be already fixed in source.

---

## WI #91 — VRAM not reclaimed on unload; single-GPU hot-swap (unload→load) OOMs

### Symptom
After a clean KServe v2 `unload` of a model, `nvidia-smi` still shows the Triton
process holding ~engine-sized VRAM (observed: ~16.6 GB used / ~15.4 GB free after
unloading qwen2_5-coder-7b-fp16). A subsequent `load` of a ~14 GB engine then
fails with `cudaMallocAsync(...): out of memory` in TllmRuntime/BufferManager.
Restarting the Triton container resets the GPU to ~580 MiB used / ~31.5 GB free,
after which `load` succeeds.

### Root cause
TRT-LLM's C++ runtime allocates GPU memory through a **`cudaMallocAsync` memory
pool**. On executor teardown (model unload) the freed pages are returned **to the
pool, not to the OS** — the pool retains them at the *process* level. Triton 25.05
+ tensorrtllm_backend does not trim the pool (`cudaMemPoolTrimTo`) on unload, and
exposes no model/runtime config to force it.

This interacts with KV-cache sizing: `kv_cache_free_gpu_mem_fraction` (default
0.90 here) is computed against **currently free** VRAM at load time. After an
unload that didn't actually release VRAM to the OS, the *engine weights* of the
next model cannot be allocated at all — and no fraction/token-budget tweak fixes
that, because the weights allocation is independent of the KV budget.

Net: **in-place `unload A` → `load B` is unreliable on a single 32 GB card.** The
only reliable reclaim is restarting the backend process.

### What we investigated (and why we didn't ship an in-process trim)
Per the WI investigation directions:
1. **Pool trim / disable async pool on unload** — no env or model-config knob in
   the tensorrtllm_backend / executor for Triton 25.05 reliably trims the pool on
   unload. `cudaMemPoolTrimTo` is not invoked by the backend at unload time. We
   did not find a supported in-process release path, so we did not ship one we
   couldn't validate.
2. **KV-cache sizing (free vs total)** — `free_gpu_mem_fraction` is sized off
   *free* VRAM. The sprint-004 absolute `kv_cache_tokens` budget reduces the KV
   footprint but does **not** rescue the engine-weights allocation, so it does not
   make in-place swap reliable. (It *does* help fit two models co-resident — the
   multi-model path that avoids swapping entirely.)
3. **Full unload of all components + delay vs restart** — restart is the only
   reliable reclaim observed; a process restart drains the pool deterministically.

### Fix (shipped)
Make the **reliable swap path first-class** and surface an actionable error
instead of a raw CUDA OOM:

- **`just restart`** — restarts the Triton container (`docker compose restart
  triton`) and waits for health. Drops all loaded models and reclaims the VRAM
  the TRT-LLM pool was holding.
- **`just swap <model_key>`** — restart, wait healthy, then `load <model_key>`.
  The reliable single-GPU swap; use it instead of `unload` + `load`.
- **Loader preflight message** (`src/triton_client.py::load_model`) — when the
  VRAM check fails, the hint now explains the pool-retention behavior and points
  at `just swap` / `just restart`, instead of only suggesting `unload` (which can
  leave the OOM in place).

### Contract for `trt-llm-langchain`
`TrtLlmManager.ensure_loaded` (the unload-before-load swap behind
`ChatTrtLlm(model=...)`) must treat single-GPU swap as **restart-based**, not
in-place:

- A clean `unload` does **not** guarantee VRAM is free for the next `load`.
- For a single-GPU swap, restart the backend before loading the target (the
  client can shell out to `just swap <key>` / `just restart`, or restart the
  container directly), **or** ensure both models fit co-resident and skip the
  swap.
- Before `load`, check post-unload free VRAM; if it's below the target's
  requirement, raise a clear `ModelLoadError` ("insufficient VRAM after unload;
  backend restart required to swap") rather than surfacing the raw CUDA OOM. The
  harness loader now models exactly this preflight + message.

> Note: the client-side `ModelLoadError` mitigation itself is tracked in
> `trt-llm-langchain` (Sprint 3), not here. This sprint provides the backend-side
> swap mechanism and contract it depends on.

---

## WI #90 — Streaming broken: deployed configs show `decoupled: false`

### Finding: the source bug was already fixed in Sprint 005
The Triton 25.05 template `tensorrt_llm/config.pbtxt` (and `tensorrt_llm_bls`)
contains:

```
model_transaction_policy {
  decoupled: ${decoupled_mode}
}
```

and `src/setup_repo.py::build_variable_map` maps `"${decoupled_mode}": "true"`.
The substitution wiring is correct — a fresh `just setup <key>` renders
`decoupled: true`. This was changed from `"false"` → `"true"` in commit
`fa463b9` (Sprint 005, 2026-05-15).

The `decoupled: false` configs the WI observed on disk are **stale**: they were
generated on 2026-05-14, *before* the Sprint 005 fix. (qwen2_5-coder-7b-fp16 was
additionally hand-patched to `true` as the WI's manual workaround;
llama-3_1-8b-fp8 was re-set-up after the fix and is already `true`.)

So there was **no remaining code bug** in the template/substitution. The
hypothesis in the WI ("placeholder mismatch or the line isn't templated") did not
hold up — the placeholder matches and substitution works.

### Is `decoupled: true` safe for the non-streaming eval path?
Yes. All harness clients call the **ensemble** endpoint:
- non-streaming: `POST /v2/models/{ensemble}/generate` (chat, eval_latency,
  eval_throughput, OpenAI proxy non-stream)
- streaming: `POST /v2/models/{ensemble}/generate_stream` (OpenAI proxy stream)

The `decoupled` flag is on the `tensorrt_llm` compute component, not the
ensemble. A non-decoupled ensemble aggregates a decoupled backend's responses
into a single non-streaming reply — this is NVIDIA's standard inflight-batcher
configuration, where `decoupled: true` is the recommended default that supports
**both** streaming and non-streaming. So enabling it does not break eval.

### Fix (shipped)
- **Regression test** (`tests/unit/test_setup_repo.py::TestDecoupledStreaming`):
  asserts `${decoupled_mode}` resolves to `"true"` (chat and vision), and that a
  template `decoupled: ${decoupled_mode}` line renders to `decoupled: true` with
  no token left behind. Locks the Sprint 005 fix against regression.

### Operational follow-up (run on the GPU host)
The on-disk model_repo still has stale `decoupled: false` configs for most
models. Refresh them so deployments match source intent:

```bash
just setup-all          # re-render every built model's config.pbtxt
# or per model: just setup <model_key>
just restart            # pick up the regenerated configs (also reclaims VRAM)
```

Then validate streaming + that the eval suite still passes (WI #90 scope item 3):

```bash
just swap qwen2_5-coder-7b-fp16
# streaming smoke test (should stream tokens, not HTTP 400):
curl -sN -X POST localhost:8000/v2/models/ensemble_qwen2_5-coder-7b-fp16/generate_stream \
  -d '{"text_input":"hello","max_tokens":16,"stream":true}'
just eval-latency qwen2_5-coder-7b-fp16   # confirm non-streaming path still works
```

---

## Files changed
- `justfile` — new `restart` and `swap <model_key>` recipes.
- `src/triton_client.py` — `load_model` VRAM-preflight hint now explains pool
  retention and points at `just swap` / `just restart`.
- `tests/unit/test_setup_repo.py` — `TestDecoupledStreaming` regression class.
- `specs/006-vram-swap-streaming/README.md` — this document.

## Verification done here
- `just --list` shows the new recipes with clean descriptions.
- `uv run pytest tests/unit` — 232 passed (includes the new regression tests).
- `ruff format` / `ruff check` — clean.
- Template substitution verified by extracting the Triton 25.05 template and
  rendering `${decoupled_mode}` → `decoupled: true`.

> GPU-dependent steps (live swap, streaming smoke test, eval-after-decoupled)
> were **not** run here — no GPU in this environment. They are listed above as the
> validation runbook and will be exercised via `trt-llm-langchain`.
