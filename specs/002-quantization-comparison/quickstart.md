# Quickstart: Quantization & Comparison

**Feature**: 002-quantization-comparison  
**Prerequisite**: Sprint 1 complete (foundation harness working)

## 1. Add Quantized Model to Registry

Add FP8 and/or INT4 AWQ entries to `models.toml`:

```toml
[models.llama-3_1-8b-fp8]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
quantize_args = "--kv_cache_dtype fp8"
calib_size = 512
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 9
capabilities = ["chat"]
```

## 2. Build Quantized Engine

```bash
# Stop serving container (GPU needed for build)
just down

# Build FP8 engine (includes calibration — takes longer than FP16)
just build llama-3_1-8b-fp8

# Setup Triton model repository for the new variant
just setup llama-3_1-8b-fp8
```

The build pipeline will:
1. Download weights (reuses existing if same `hf_repo`)
2. Run `quantize.py` with FP8 calibration (downloads CNN DailyMail dataset)
3. Run `trtllm-build` to produce the engine

## 3. Serve and Load

```bash
just up
just healthy
just load llama-3_1-8b-fp8
```

## 4. Run Evaluation

```bash
# Run eval suite
just eval-latency llama-3_1-8b-fp8

# Check results
cat results/llama-3_1-8b-fp8/<latest>.json | python -m json.tool
```

## 5. Compare Variants

After running eval on both FP16 and FP8:

```bash
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8
```

This generates a Markdown report in `results/comparisons/` showing:
- Latency comparison (mean, p50, p95, p99)
- Token throughput comparison
- VRAM usage comparison
- Percentage differences

## 6. Check VRAM Usage

```bash
just vram
# Output: Used: 9200 MB / 32768 MB (28.1%)
```

## Full Workflow Example

```bash
# Build all three variants
just build llama-3_1-8b-fp16    # already done in Sprint 1
just build llama-3_1-8b-fp8
just build llama-3_1-8b-awq

# Setup Triton model repos (fp16 already done in Sprint 1)
just setup llama-3_1-8b-fp8
just setup llama-3_1-8b-awq

# Eval each
just up && just healthy
just load llama-3_1-8b-fp16 && just eval-latency llama-3_1-8b-fp16
just unload llama-3_1-8b-fp16
just load llama-3_1-8b-fp8 && just eval-latency llama-3_1-8b-fp8
just unload llama-3_1-8b-fp8
just load llama-3_1-8b-awq && just eval-latency llama-3_1-8b-awq
just unload llama-3_1-8b-awq

# Compare all three
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8 llama-3_1-8b-awq
```
