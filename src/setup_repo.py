"""Model repo auto-setup — template extraction, variable substitution, validation."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.common import (
    MULTIMODAL_PIPELINE_NAMES,
    PIPELINE_NAMES,
    TRITON_IMAGE,
    format_error,
    resolve_trtllm_home,
)
from src.registry import load_registry, validate_model


def generate_pipeline_dir_name(pipeline: str, model_key: str) -> str:
    """Generate the pipeline directory name for a model variant."""
    return f"{pipeline}_{model_key}"


def substitute_variables(content: str, variables: dict[str, str]) -> str:
    """Replace all ${var} tokens in content using str.replace()."""
    for token, value in variables.items():
        content = content.replace(token, value)
    return content


def find_unresolved_tokens(content: str) -> list[str]:
    """Find any remaining ${...} tokens in content."""
    return re.findall(r"\$\{[^}]+\}", content)


def build_variable_map(
    model_key: str, config: dict, trtllm_home: Path
) -> dict[str, str]:
    """Build the variable substitution map from registry config and paths."""
    container_engine_dir = f"/workspace/trtllm/engines/{model_key}"
    container_model_dir = f"/workspace/trtllm/models/{model_key}"

    is_vision = "vision" in config.get("capabilities", [])

    # Vision models keep LLM engine in a subdirectory
    engine_dir = f"{container_engine_dir}/llm" if is_vision else container_engine_dir

    # KV cache sizing: absolute token budget overrides fraction-based allocation
    kv_cache_tokens = config.get("kv_cache_tokens")
    if kv_cache_tokens is not None:
        kv_max_tokens = str(kv_cache_tokens)
        kv_fraction = ""
        print(f"  KV cache: {kv_cache_tokens} tokens (absolute)")
    else:
        kv_max_tokens = ""
        kv_fraction = "0.80" if is_vision else "0.90"
        print(
            f"  KV cache: {int(float(kv_fraction) * 100)}% free GPU memory (fraction)"
        )

    return {
        # --- Common (documented) ---
        "${triton_max_batch_size}": str(config["max_batch_size"]),
        "${max_queue_delay_microseconds}": "0",
        "${max_queue_size}": "0",
        "${decoupled_mode}": "false",
        "${triton_backend}": "tensorrtllm",
        "${logits_datatype}": "TYPE_FP32",
        "${encoder_input_features_data_type}": "TYPE_FP16",
        "${skip_special_tokens}": "true",
        "${postprocessing_instance_count}": "1",
        "${preprocessing_instance_count}": "1",
        "${batching_strategy}": "inflight_fused_batching",
        "${bls_instance_count}": "1",
        "${accumulate_tokens}": "false",
        "${tensorrt_llm_draft_model_name}": "",
        "${multimodal_encoders_name}": generate_pipeline_dir_name(
            "multimodal_encoders", model_key
        )
        if is_vision
        else "",
        # --- Per-pipeline ---
        "${engine_dir}": engine_dir,
        "${tokenizer_dir}": container_model_dir,
        "${multimodal_model_path}": f"{container_engine_dir}/vision"
        if is_vision
        else "",
        "${max_num_images}": "1",
        "${add_special_tokens}": "true",
        "${enable_kv_cache_reuse}": "false",
        "${tensorrt_llm_model_name}": generate_pipeline_dir_name(
            "tensorrt_llm", model_key
        ),
        "${vision_engine_dir}": f"{container_engine_dir}/vision" if is_vision else "",
        "${hf_model_path}": container_model_dir if is_vision else "",
        # --- tensorrt_llm backend (25.05 template) ---
        "${max_beam_width}": "1",
        "${encoder_engine_dir}": "",
        "${max_tokens_in_paged_kv_cache}": kv_max_tokens,
        "${max_attention_window_size}": "",
        "${sink_token_length}": "",
        "${batch_scheduler_policy}": "guaranteed_no_evict",
        "${kv_cache_free_gpu_mem_fraction}": kv_fraction,
        "${cross_kv_cache_fraction}": "",
        "${kv_cache_host_memory_bytes}": "",
        "${kv_cache_onboard_blocks}": "true",
        "${enable_trt_overlap}": "false",
        "${exclude_input_in_output}": "true",
        "${cancellation_check_period_ms}": "100",
        "${stats_check_period_ms}": "100",
        "${iter_stats_max_iterations}": "0",
        "${request_stats_max_iterations}": "0",
        "${normalize_log_probs}": "true",
        "${enable_chunked_context}": "false",
        "${gpu_device_ids}": "",
        "${participant_ids}": "",
        "${num_nodes}": "1",
        "${lora_cache_optimal_adapter_size}": "",
        "${lora_cache_max_adapter_size}": "",
        "${lora_cache_gpu_memory_fraction}": "",
        "${lora_cache_host_memory_bytes}": "",
        "${lora_prefetch_dir}": "",
        "${decoding_mode}": "",
        "${lookahead_window_size}": "",
        "${lookahead_ngram_size}": "",
        "${lookahead_verification_set_size}": "",
        "${medusa_choices}": "",
        "${eagle_choices}": "",
        "${gpu_weights_percent}": "1.0",
        "${enable_context_fmha_fp32_acc}": "",
        "${multi_block_mode}": "",
        "${cuda_graph_mode}": "",
        "${cuda_graph_cache_size}": "",
        "${speculative_decoding_fast_logits}": "",
        "${guided_decoding_backend}": "",
        "${xgrammar_tokenizer_info_path}": "",
    }


def extract_templates(tmp_dir: Path) -> None:
    """Extract model repo templates from the Triton container."""
    print("Extracting templates from Triton container...")
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--user",
            uid_gid,
            "-v",
            f"{tmp_dir}:/out",
            TRITON_IMAGE,
            "bash",
            "-c",
            "cp -r /app/all_models/inflight_batcher_llm/. /out/",
        ],
    )
    if result.returncode != 0:
        print(
            format_error("Failed to extract templates from container"),
            file=sys.stderr,
        )
        sys.exit(1)


def extract_multimodal_templates(tmp_dir: Path) -> None:
    """Extract multimodal model repo templates from the Triton container."""
    print("Extracting multimodal templates from Triton container...")
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--user",
            uid_gid,
            "-v",
            f"{tmp_dir}:/out",
            TRITON_IMAGE,
            "bash",
            "-c",
            "cp -r /app/all_models/multimodal/. /out/",
        ],
    )
    if result.returncode != 0:
        print(
            format_error("Failed to extract multimodal templates from container"),
            file=sys.stderr,
        )
        sys.exit(1)


def update_cross_references(pipeline_dir: Path, pipeline: str, model_key: str) -> None:
    """Update cross-references in config files and Python scripts.

    Handles the 5 cross-reference locations from poc-reference.md:
    1. config.pbtxt name: field
    2. ensemble config.pbtxt model_name refs
    3. tensorrt_llm_bls config.pbtxt tensorrt_llm_model_name
    4. tensorrt_llm_bls/1/model.py hardcoded defaults
    5. tensorrt_llm_bls/1/lib/triton_decoder.py hardcoded defaults
    """
    dir_name = generate_pipeline_dir_name(pipeline, model_key)

    # Default (unsuffixed) pipeline names to replace
    default_names = {
        "preprocessing": "preprocessing",
        "tensorrt_llm_bls": "tensorrt_llm_bls",
        "postprocessing": "postprocessing",
        "tensorrt_llm": "tensorrt_llm",
        "ensemble": "ensemble",
        "multimodal_encoders": "multimodal_encoders",
    }

    suffixed_names = {
        p: generate_pipeline_dir_name(p, model_key) for p in default_names
    }

    # Process all text files in the pipeline directory
    for file_path in pipeline_dir.rglob("*"):
        if not file_path.is_file():
            continue

        try:
            content = file_path.read_text()
        except UnicodeDecodeError:
            continue

        original = content

        # Update name: field in config.pbtxt to match directory name
        if file_path.name == "config.pbtxt":
            # Replace the name field — it's the first field, typically
            content = re.sub(
                r'^(name:\s*)"[^"]*"',
                f'\\1"{dir_name}"',
                content,
                count=1,
                flags=re.MULTILINE,
            )

        # For ensemble and BLS configs, update model_name references
        # but NOT the platform: field (must stay "ensemble")
        is_cross_ref_config = (
            pipeline in ("ensemble", "tensorrt_llm_bls")
            and file_path.name == "config.pbtxt"
        )
        if is_cross_ref_config:
            lines = content.split("\n")
            for i, line in enumerate(lines):
                if line.strip().startswith("platform:"):
                    continue
                for default, suffixed in suffixed_names.items():
                    lines[i] = lines[i].replace(f'"{default}"', f'"{suffixed}"')
            content = "\n".join(lines)

        # For BLS Python files, update hardcoded model name defaults
        if pipeline == "tensorrt_llm_bls" and file_path.suffix == ".py":
            for default, suffixed in suffixed_names.items():
                content = content.replace(f'"{default}"', f'"{suffixed}"')

        if content != original:
            file_path.write_text(content)


def setup_model_repo(model_key: str) -> None:
    """Full model repo setup pipeline for a model variant."""
    trtllm_home = resolve_trtllm_home()
    models = load_registry()
    config = models.get(model_key)

    if config is None:
        print(
            format_error(f"Model not found in registry: {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    validate_model(model_key, config)

    # Check engine exists
    engine_dir = trtllm_home / "engines" / model_key
    is_vision = "vision" in config.get("capabilities", [])

    if is_vision:
        # Vision models have LLM engine in a subdirectory
        engine_check = engine_dir / "llm" / "rank0.engine"
    else:
        engine_check = engine_dir / "rank0.engine"

    if not engine_dir.is_dir() or not engine_check.is_file():
        print(
            format_error(
                f"Engine not found at {engine_dir}",
                hint=f"Build the engine first with: just build {model_key}",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    model_repo = trtllm_home / "model_repo"
    variables = build_variable_map(model_key, config, trtllm_home)
    pipeline_names = MULTIMODAL_PIPELINE_NAMES if is_vision else PIPELINE_NAMES

    # Extract templates to a temp dir
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        if is_vision:
            # Vision models need standard pipelines (preprocessing, tensorrt_llm,
            # postprocessing) plus multimodal-specific ones (ensemble,
            # multimodal_encoders). Extract standard first, then overlay multimodal
            # templates (multimodal ensemble replaces the standard one).
            extract_templates(tmp_path)
            extract_multimodal_templates(tmp_path)
        else:
            extract_templates(tmp_path)

        # Process each pipeline
        for pipeline in pipeline_names:
            src_dir = tmp_path / pipeline
            if not src_dir.is_dir():
                print(
                    format_error(f"Template directory not found: {pipeline}"),
                    file=sys.stderr,
                )
                sys.exit(1)

            dest_name = generate_pipeline_dir_name(pipeline, model_key)
            dest_dir = model_repo / dest_name

            # Idempotent: remove existing and recreate
            if dest_dir.exists():
                try:
                    shutil.rmtree(dest_dir)
                except PermissionError:
                    # Triton creates root-owned __pycache__; fix via docker
                    uid_gid = f"{os.getuid()}:{os.getgid()}"
                    subprocess.run(
                        [
                            "docker",
                            "run",
                            "--rm",
                            "-v",
                            f"{model_repo}:/mnt",
                            TRITON_IMAGE,
                            "chown",
                            "-R",
                            uid_gid,
                            f"/mnt/{dest_name}",
                        ],
                        check=False,
                    )
                    shutil.rmtree(dest_dir)

            shutil.copytree(src_dir, dest_dir)

            # Substitute variables in config files only.
            # Python files (.py) use ${...} tokens as sentinel values
            # in assertions — substituting them would break the checks.
            for file_path in dest_dir.rglob("*.pbtxt"):
                if not file_path.is_file():
                    continue
                try:
                    content = file_path.read_text()
                except UnicodeDecodeError:
                    continue

                new_content = substitute_variables(content, variables)
                if new_content != content:
                    file_path.write_text(new_content)

            # Update cross-references
            update_cross_references(dest_dir, pipeline, model_key)

            print(f"  Created {dest_name}")

    # Validation scan — check config files for unresolved tokens
    # Only scan .pbtxt files; .py files contain legitimate ${} patterns
    print("\nValidating model repo...")
    all_unresolved = []
    for pipeline in pipeline_names:
        dir_name = generate_pipeline_dir_name(pipeline, model_key)
        dest_dir = model_repo / dir_name
        for file_path in dest_dir.rglob("*.pbtxt"):
            if not file_path.is_file():
                continue
            try:
                content = file_path.read_text()
            except UnicodeDecodeError:
                continue
            tokens = find_unresolved_tokens(content)
            if tokens:
                rel = file_path.relative_to(model_repo)
                all_unresolved.extend((str(rel), token) for token in tokens)

    if all_unresolved:
        print(
            format_error(f"Found {len(all_unresolved)} unresolved template token(s):"),
            file=sys.stderr,
        )
        for file_ref, token in all_unresolved:
            print(f"  {file_ref}: {token}", file=sys.stderr)
        sys.exit(2)

    print("Validation PASSED: zero unresolved tokens")
    print(f"\nModel repo setup complete for {model_key}")


def main() -> None:
    """CLI entry point for setup command."""
    if len(sys.argv) < 2:
        print("Usage: setup_repo.py <model-key>", file=sys.stderr)
        sys.exit(1)

    setup_model_repo(sys.argv[1])


if __name__ == "__main__":
    main()
