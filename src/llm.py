"""Talk to a language model through the OpenAI-compatible chat API.

Any server that speaks this API works: Ollama on the laptop, vLLM or Ollama on
Kaggle. Moving between them only changes `base_url` and `model` in the config.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests

# Request fields that have their own setting, so `extra_body` may not change them.
RESERVED_FIELDS = ("model", "messages", "temperature")


class LLMError(RuntimeError):
    """The model server could not be reached, timed out or returned an error."""


@dataclass(frozen=True)
class LLMResponse:
    """One reply from the model, with what it cost."""

    text: str
    prompt_tokens: int  # tokens the model read
    completion_tokens: int  # tokens the model wrote
    seconds: float  # wall-clock time of the whole request
    finish_reason: str = ""  # "stop" = finished by itself, "length" = cut off by max_tokens


class LLMClient:
    """Sends chat requests to one model on one server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 300,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        """`extra_body` adds server-specific fields to every request, for example
        {"chat_template_kwargs": {"enable_thinking": False}} to switch off Qwen's
        thinking on vLLM, or {"max_tokens": 512} to cap the answer length.
        """
        extra_body = dict(extra_body or {})
        clashes = [name for name in RESERVED_FIELDS if name in extra_body]
        if clashes:
            raise ValueError(f"extra_body cannot set {clashes}: they have their own settings")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.extra_body = extra_body

    @classmethod
    def from_config(cls, settings: dict[str, Any]) -> LLMClient:
        """Build a client from the `llm` section of the config."""
        return cls(**settings)

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Send a conversation to the model and return its reply.

        `messages` looks like:
            [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]

        Raises LLMError with a clear message if anything goes wrong.
        """
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            **self.extra_body,
        }
        url = f"{self.base_url}/chat/completions"

        start = time.perf_counter()
        # Timeout is caught before ConnectionError: a connection timeout counts as both.
        try:
            response = requests.post(url, json=body, timeout=self.timeout_seconds)
            response.raise_for_status()
        except requests.Timeout as err:
            message = f"The model did not answer within {self.timeout_seconds} seconds."
            raise LLMError(message) from err
        except requests.ConnectionError as err:
            message = f"Could not reach the model server at {self.base_url}. Is it running?"
            raise LLMError(message) from err
        except requests.HTTPError as err:
            status, detail = err.response.status_code, err.response.text
            raise LLMError(f"The model server returned an error: {status} {detail}") from err
        seconds = time.perf_counter() - start

        data = response.json()
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        return LLMResponse(
            text=choice["message"]["content"] or "",  # some servers send null for an empty reply
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=seconds,
            finish_reason=choice.get("finish_reason") or "",
        )
