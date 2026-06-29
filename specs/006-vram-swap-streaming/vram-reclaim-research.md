# VRAM Reclaim on Unload — Deep Research & Proper-Fix Path

**Sprint:** 006-vram-swap-streaming  
**Work item:** korg WI #91  
**Date:** 2026-06-29  
**Status:** research complete; recommendation pending decision

Companion to the sprint [README.md](README.md). That document shipped the
restart-based swap mitigation. This document records the deeper research into
whether a *proper* unload-and-free path exists, and what it would cost to adopt.

---

## Question

The README ships `just swap` (restart-based) because a clean KServe v2 `unload`
does not return VRAM to the OS. The open question: is there genuinely no way to
unload a model *and* free its VRAM, or is that a limitation only of our current
backend?

## Short answer

A proper "unload and free" path **does exist upstream**, but **not in the stack
we run** (Triton 25.05 + `tensorrtllm_backend`, C++ executor + ensemble). It
lives in TensorRT-LLM's newer **PyTorch / LLM-API backend** as the **sleep &
wakeup** feature. On our stack, a backend restart remains the only reliable
reclaim — the README's conclusion holds.

---

## Evidence

### 1. The retention is real and structural, not a config we missed

- TRT-LLM's runtime allocates GPU memory through a `cudaMallocAsync` pool
  (confirmed in [`bufferManager.cpp`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/runtime/bufferManager.cpp)).
- A trim API exists: `BufferManager::memoryPoolTrimTo()` → `cudaMemPoolTrimTo()`.
  But `tensorrtllm_backend` never invokes it on unload, and Triton 25.05 exposes
  no model/runtime knob to force it.
- CUDA's `cudaMemPoolAttrReleaseThreshold` defaults to **0**, meaning the pool
  *should* release pages back to the OS on the next sync. It doesn't here because
  the C++ executor keeps the pool and CUDA context alive at process scope. There
  is no out-of-process trim — a sidecar process cannot touch another process's
  pool — so a restart is the only thing that drains it deterministically.

### 2. The proper fix shipped upstream — in a different backend

- NVIDIA merged **LLM sleep & wakeup** ([PR #5034](https://github.com/NVIDIA/TensorRT-LLM/pull/5034),
  Aug 2025): virtual device memory via the CUDA VA API that can be released and
  re-materialized without changing addresses. The author reports sleep reduces
  usage to **< 1 GB**, i.e. true unload-and-free.
- This is the **PyTorch / LLM-API backend**, not the C++ executor + ensemble path
  we use. Reaching it requires the LLMAPI serving path (tracked in
  `tensorrtllm_backend` issue #854), not config changes to 25.05.

### 3. No retrofit for 25.05

No env var or `config.pbtxt` field trims the async pool on unload for the C++
backend. The investigated knobs (KV-cache fraction/tokens) reduce footprint but
do not rescue the next model's weight allocation. Restart-swap stays the
mitigation until/unless we migrate.

---

## Proper-fix path: migrate to the TRT-LLM PyTorch backend

### Pros

- **True in-place swap.** sleep/wakeup frees VRAM to ~<1 GB without a process
  restart — single-GPU `unload A → load B` becomes reliable, no OOM.
- **Lower swap latency.** Sleep/wakeup avoids full container restart + reload,
  shrinking swap downtime from a restart cycle to a memory release/restore.
- **No engine pre-build.** The PyTorch backend runs HF checkpoints directly,
  removing the per-model TRT engine build/`setup` step in our `build.py` flow.
- **Actively developed path.** sleep/wakeup, quant, and feature work land on the
  PyTorch backend first; the C++/ensemble path is increasingly legacy.
- **Simpler serving graph.** Removes the ensemble + pre/post + `bls` wiring that
  causes our `decoupled`/streaming config drift (WI #90).

### Cons

- **Large rewrite.** Engine build, model repo layout, KServe load/unload, and the
  ensemble routing in `setup_repo.py` / `triton_client.py` are all C++-backend
  specific; serving, eval, and OpenAI-proxy paths need rework.
- **Throughput risk.** The C++ inflight batcher is the throughput baseline; the
  PyTorch backend may differ — re-benchmark before trusting comparisons.
- **Feature maturity.** sleep/wakeup is Part-1 (Aug 2025); multi-model coexistence
  + swap orchestration may still need glue and may be rough on 25.05-era images.
- **Re-validation cost.** Quant variants (fp8/awq/fp16) and vision models must be
  re-verified on the new backend; results in `results/` aren't comparable.
- **Version coupling.** Needs a newer Triton + TRT-LLM than pinned today; touches
  `Dockerfile.proxy`, `compose.yaml`, and `models.toml` assumptions.

### Decision aids

- **Keep restart-swap** if swap is infrequent and seconds of downtime are fine —
  zero migration cost, already shipped.
- **Co-resident** models when two fit in 32 GB — avoids swapping entirely.
- **Migrate** only if frequent low-latency single-GPU hot-swap is a hard
  requirement; budget it as its own sprint, not a patch.

---

## Recommendation

Keep `just swap` as the supported mechanism. Treat the PyTorch-backend migration
as a separate scoped sprint, justified only by a concrete need for fast,
frequent single-GPU hot-swap. No retrofit is possible on the current 25.05 stack.
