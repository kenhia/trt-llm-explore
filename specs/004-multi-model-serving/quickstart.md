# Quickstart: Multi-Model Serving

**Sprint**: 004-multi-model-serving

## Prerequisites

- Completed sprints 001–003 (foundation harness, quantization, model breadth)
- At least two models built and set up (e.g., `llama-3_1-8b-fp8` and `qwen2_5-coder-7b-fp8`)
- Triton container running (`just up`)

## 1. Configure KV Cache Token Budgets

Add `kv_cache_tokens` to model entries in `models.toml`:

```toml
[models.llama-3_1-8b-fp8]
# ... existing fields ...
kv_cache_tokens = 2048

[models.qwen2_5-coder-7b-fp8]
# ... existing fields ...
kv_cache_tokens = 2048
```

## 2. Re-run Setup to Update Config

```bash
just setup llama-3_1-8b-fp8
just setup qwen2_5-coder-7b-fp8
```

This regenerates config.pbtxt with `max_tokens_in_paged_kv_cache` instead of
fraction-based allocation. No engine rebuild needed.

## 3. Load Multiple Models

```bash
just load llama-3_1-8b-fp8
just load qwen2_5-coder-7b-fp8
```

Both models are now serving simultaneously.

## 4. Check Status

```bash
just registry-status
```

Shows which models are built, set up, loaded, and responsive.

## 5. Run Evaluations

```bash
just eval-latency llama-3_1-8b-fp8
```

Results include `co_resident_models` metadata showing other loaded models.

## 6. Unload When Done

```bash
just unload qwen2_5-coder-7b-fp8
# llama-3_1-8b-fp8 continues serving
```

## Key Changes from Previous Sprints

| What | Before (sprints 001–003) | After (sprint 004) |
|------|-------------------------|-------------------|
| KV cache sizing | Fraction of free VRAM | Absolute token count |
| Models loaded | One at a time | Multiple simultaneously |
| Model visibility | Manual checking | `just registry-status` |
| Eval metadata | Model-only | Includes co-resident models |

## Verification

Run the test suite to confirm all changes are backward compatible:

```bash
just check
```
