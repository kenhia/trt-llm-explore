# CLI Contract: just Recipes

**Feature**: 001-foundation-harness

All user-facing operations are exposed as `just` recipes. Users never invoke Python scripts directly.

## Registry Commands

### `just registry list`

List all model variants in the registry.

**Output** (stdout): Table with columns: Key, Architecture, Quant, VRAM (GB), Capabilities

```
KEY                      ARCH     QUANT   VRAM  CAPABILITIES
llama-3.1-8b-fp16        llama    none    16    chat
qwen2.5-coder-7b-fp16   qwen     none    14    chat, code
```

**Exit codes**: 0 = success, 1 = registry file not found or invalid

### `just registry show <model-key>`

Show full detail for a specific model variant.

**Output** (stdout): Key-value pairs for all registry fields

```
Key:              llama-3.1-8b-fp16
HF Repo:          meta-llama/Meta-Llama-3.1-8B-Instruct
Gated:            yes (HF_TOKEN required)
Architecture:     llama
Dtype:            float16
Quantization:     none
Max Batch Size:   4
Max Input Len:    2048
Max Seq Len:      4096
Expected VRAM:    16 GB
Capabilities:     chat
```

**Exit codes**: 0 = success, 1 = model key not found, 2 = registry invalid

## Build Commands

### `just build <model-key>`

Build a TRT-LLM engine for the specified model variant.

**Preconditions**:
- Model key exists in registry
- Triton serving container is NOT running (checked before build)
- `$TRTLLM_HOME` is set and exists

**Behavior**:
1. Validate registry entry
2. Check serving container is not running
3. Download HF weights if not present (uses `HF_TOKEN` for gated models)
4. Run converter script inside Triton container
5. Run `trtllm-build` inside Triton container
6. Write `build_metadata.json` to engine directory

**Output** (stdout): Build progress and completion message  
**Output** (file): Engine at `$TRTLLM_HOME/engines/<model-key>/`  
**Exit codes**: 0 = success, 1 = precondition failure, 2 = build failure

## Setup Commands

### `just setup <model-key>`

Create Triton model_repo pipeline directories for a built engine.

**Preconditions**:
- Engine exists at `$TRTLLM_HOME/engines/<model-key>/`
- `$TRTLLM_HOME` is set and exists

**Behavior**:
1. Extract templates from Triton container to temp directory
2. Substitute all `${...}` variables from registry + engine config
3. Update cross-references (directory names, model names in Python files)
4. Copy to `$TRTLLM_HOME/model_repo/` (overwrite if exists)
5. Validate: scan for remaining `${...}` tokens

**Output** (stdout): Setup progress, validation result  
**Output** (dirs): Five pipeline directories under `$TRTLLM_HOME/model_repo/`  
**Exit codes**: 0 = success, 1 = engine not found, 2 = validation failed (unresolved tokens)

## Serving Commands

### `just up`

Start the Triton serving container via Docker Compose.

### `just down`

Stop the Triton serving container.

### `just load <model-key>`

Load a model's pipeline into Triton (EXPLICIT mode). Loads the five pipeline components in dependency order.

### `just unload <model-key>`

Unload a model's pipeline from Triton. Unloads in reverse dependency order.

## Chat Commands

### `just chat [model-key]`

Start interactive CLI chat session. If `model-key` is provided and the model is not loaded, load it first.

**Interactive commands**:
- `/exit` — end session
- `/clear` — reset conversation history
- `/model` — display currently loaded model

**Output** (stdout): Prompt-response loop with per-turn response time

## Eval Commands

### `just eval-latency <model-key>`

Run basic latency evaluation against a loaded model.

**Preconditions**:
- Triton is running with the specified model loaded

**Output** (file): `results/<model-key>/<timestamp>.json` with per-prompt and aggregate stats  
**Output** (stdout): Summary table of aggregate metrics  
**Exit codes**: 0 = success, 1 = model not loaded, 2 = eval failure
