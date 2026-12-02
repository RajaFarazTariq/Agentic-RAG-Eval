"""Demo: ask the model one question and show the answer and its speed.

Run from the repo root, with the model server (Ollama) running:
    python -m scripts.demo_llm
"""

import sys

from scripts.common import use_utf8_output
from src.config import load_config
from src.llm import LLMClient, LLMError

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and briefly."
QUESTION = "What is a credit hour at a university? Answer in 2 sentences."


def main() -> None:
    use_utf8_output()
    config = load_config()
    client = LLMClient.from_config(config["llm"])
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]

    try:
        reply = client.chat(messages)
    except LLMError as err:
        sys.exit(str(err))

    speed = reply.completion_tokens / reply.seconds if reply.seconds > 0 else 0.0
    print(f"Model:    {client.model}")
    print(f"Question: {QUESTION}\n")
    print(f"Answer:   {reply.text}\n")
    print(
        f"Time: {reply.seconds:.1f} s | tokens read: {reply.prompt_tokens} | "
        f"tokens written: {reply.completion_tokens} | overall speed: {speed:.1f} tokens/s"
    )


if __name__ == "__main__":
    main()
