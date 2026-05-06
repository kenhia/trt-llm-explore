"""Interactive CLI chat — streaming responses via Triton KServe v2 generate."""

import sys
import time

import requests

from src.common import format_error
from src.triton_client import TRITON_URL

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def get_model_name(model_key: str) -> str:
    """Get the ensemble model name for chat completions."""
    return f"ensemble_{model_key}"


def _build_prompt(system_prompt: str, history: list[dict], user_input: str) -> str:
    """Build a simple prompt from conversation history."""
    parts = [f"System: {system_prompt}"]
    for msg in history:
        role = msg["role"].capitalize()
        parts.append(f"{role}: {msg['content']}")
    parts.append(f"User: {user_input}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def generate(model_key: str, prompt: str, max_tokens: int = 1024) -> str:
    """Send a generate request to Triton and return the response text."""
    model_name = get_model_name(model_key)
    url = f"{TRITON_URL}/v2/models/{model_name}/generate"
    payload = {
        "text_input": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("text_output", "")


def read_multiline_input() -> str | None:
    """Read user input with multi-line support.

    Enter sends the prompt. Ctrl-D on an empty line also sends.
    For multi-line input, end lines with \\ to continue.
    Returns None on EOF (Ctrl-D).
    """
    lines = []
    try:
        while True:
            if not lines:
                line = input("\n> ")
            else:
                line = input("... ")

            if line.endswith("\\"):
                lines.append(line[:-1])
                continue
            else:
                lines.append(line)
                break
    except EOFError:
        if not lines:
            return None
        pass

    return "\n".join(lines)


def handle_command(
    command: str, model_key: str | None, history: list[dict]
) -> tuple[bool, list[dict]]:
    """Handle slash commands. Returns (should_continue, updated_history)."""
    cmd = command.strip().lower()

    if cmd == "/exit":
        print("Goodbye!")
        return False, history
    elif cmd == "/clear":
        print("Conversation history cleared.")
        return True, []
    elif cmd == "/model":
        if model_key:
            print(f"Current model: {model_key}")
        else:
            print("No model specified")
        return True, history
    else:
        print(f"Unknown command: {command}")
        print("Available: /exit, /clear, /model")
        return True, history


def chat_loop(
    model_key: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> None:
    """Run the interactive chat loop."""
    history: list[dict] = []

    print(f"Chat with {model_key} (type /exit to quit, /clear to reset)")
    print("Multi-line: end a line with \\\\ to continue on next line")

    while True:
        user_input = read_multiline_input()
        if user_input is None:
            print("\nGoodbye!")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        if user_input.startswith("/"):
            should_continue, history = handle_command(user_input, model_key, history)
            if not should_continue:
                break
            continue

        prompt = _build_prompt(system_prompt, history, user_input)
        history.append({"role": "user", "content": user_input})

        start = time.perf_counter()
        try:
            response_text = generate(model_key, prompt)
            elapsed = time.perf_counter() - start
            print(f"\n{response_text}")
            print(f"\n[{elapsed:.2f}s]")

            history.append({"role": "assistant", "content": response_text})

        except KeyboardInterrupt:
            print("\n\nInterrupted.")
            break
        except Exception as e:
            print(
                format_error(
                    f"Chat request failed: {e}",
                    hint="Check that Triton is running and the model is loaded",
                ),
                file=sys.stderr,
            )


def main() -> None:
    """CLI entry point for chat command."""
    import argparse

    parser = argparse.ArgumentParser(description="Interactive CLI chat")
    parser.add_argument(
        "model_key",
        nargs="?",
        help="Model key to chat with (auto-loads if not already loaded)",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt for the conversation",
    )
    args = parser.parse_args()

    model_key = args.model_key

    if not model_key:
        print(
            format_error(
                "No model key specified",
                hint="Usage: just chat <model-key>",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    # Auto-load model if not ready
    from src.registry import load_registry
    from src.triton_client import is_model_ready, is_server_healthy, load_model

    if not is_server_healthy():
        print(
            format_error(
                "Triton server is not healthy",
                hint="Start it with: just up",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    ensemble_name = get_model_name(model_key)
    if not is_model_ready(ensemble_name):
        print(f"Model {model_key} is not loaded. Loading...")
        models = load_registry()
        config = models.get(model_key)
        expected_vram = config.get("expected_vram_gb") if config else None
        load_model(model_key, expected_vram_gb=expected_vram)

    chat_loop(model_key, system_prompt=args.system_prompt)


if __name__ == "__main__":
    main()
