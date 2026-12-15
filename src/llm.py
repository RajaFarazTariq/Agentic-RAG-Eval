"""Talk to a language model through the OpenAI-compatible chat API.

Any server that speaks this API works: Ollama on the laptop, vLLM or Ollama on
Kaggle, or a hosted service such as Groq. Moving between them only changes the
settings in the config.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import requests

# Request fields that have their own setting, so `extra_body` may not change them.
RESERVED_FIELDS = ("model", "messages", "temperature")
# "Too many requests" and "temporarily unavailable": worth waiting and trying again.
RETRY_STATUSES = (429, 503)
MAX_WAIT_SECONDS = 120  # never wait longer than this between tries


def retry_wait(response: requests.Response, attempt: int) -> float:
    """Seconds to wait before trying again: what the server asks for, else 2, 4, 8, ... s."""
    try:
        asked = float(response.headers.get("retry-after", ""))
    except ValueError:
        asked = 0.0
    wait = asked + 0.5 if asked > 0 else 2.0 * 2**attempt
    return min(wait, MAX_WAIT_SECONDS)


class LLMError(RuntimeError):
    """The model server could not be reached, timed out or returned an error."""


def json_object(text: str) -> dict[str, Any]:
    """Read the JSON object in a model's reply. Raises ValueError if there is none.

    The object may be wrapped in other text, such as a Markdown code block.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start : end + 1])  # a JSONDecodeError is a ValueError
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data


def json_schema_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """A `response_format` that asks the server to make the reply match `schema`
    (structured outputs, supported by vLLM and Ollama). Replies are still checked."""
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}


@dataclass(frozen=True)
class LLMResponse:
    """One reply from the model, with what it cost."""

    text: str
    prompt_tokens: int  # tokens the model read
    completion_tokens: int  # tokens the model wrote
    seconds: float  # wall-clock time of the whole request
    finish_reason: str = ""  # "stop" = finished by itself, "length" = cut off by max_tokens


class CallCounter:
    """Wraps a client and adds up what its replies cost: calls, tokens and seconds.

    Systems call `chat` exactly as on an LLMClient. Reset it before each question to
    measure that question alone (the agentic system makes several calls per question).
    """

    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.reset()

    def reset(self) -> None:
        """Count from zero again, before a new question."""
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0

    def chat(self, messages: list[dict[str, str]],
             response_format: dict[str, Any] | None = None) -> LLMResponse:
        """Send the conversation to the client, as LLMClient.chat does, and add up what the reply cost."""
        extra = {"response_format": response_format} if response_format else {}
        reply = self.client.chat(messages, **extra)  # a failed call raises LLMError, not counted
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.seconds += reply.seconds
        return reply


class LLMClient:
    """Sends chat requests to one model on one server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 300,
        extra_body: dict[str, Any] | None = None,
        api_key_env: str | None = None,
        max_retries: int = 0,
    ) -> None:
        """`extra_body` adds server-specific fields to every request, for example
        {"chat_template_kwargs": {"enable_thinking": False}} to switch off Qwen's
        thinking on vLLM, or {"max_tokens": 512} to cap the answer length.

        `api_key_env` names the environment variable that holds the API key of a
        hosted service. The key is read from there only, never from a file.
        `max_retries` is how many times to wait and try again when the server says
        it is busy or the rate limit is reached (429 or 503).
        """
        extra_body = dict(extra_body or {})
        clashes = [name for name in RESERVED_FIELDS if name in extra_body]
        if clashes:
            raise ValueError(f"extra_body cannot set {clashes}: they have their own settings")
        if max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.extra_body = extra_body
        self.max_retries = max_retries
        self._headers: dict[str, str] = {}
        if api_key_env:
            key = os.environ.get(api_key_env, "").strip()
            if not key:
                raise LLMError(
                    f"No API key: set the {api_key_env} environment variable (see the README)."
                )
            self._headers["Authorization"] = f"Bearer {key}"

    @classmethod
    def from_config(cls, settings: dict[str, Any]) -> LLMClient:
        """Build a client from the `llm` section of the config."""
        return cls(**settings)

    def chat(self, messages: list[dict[str, str]],
             response_format: dict[str, Any] | None = None) -> LLMResponse:
        """Send a conversation to the model and return its reply.

        `messages` looks like:
            [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        `response_format` (for example from json_schema_format) asks for a reply in that form.

        Raises LLMError with a clear message if anything goes wrong.
        """
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            **self.extra_body,
            **({"response_format": response_format} if response_format else {}),
        }
        url = f"{self.base_url}/chat/completions"

        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()  # time only the last try, not the waiting
            # Timeout is caught before ConnectionError: a connection timeout counts as both.
            try:
                response = requests.post(
                    url, json=body, headers=self._headers, timeout=self.timeout_seconds
                )
            except requests.Timeout as err:
                message = f"The model did not answer within {self.timeout_seconds} seconds."
                raise LLMError(message) from err
            except requests.ConnectionError as err:
                message = f"Could not reach the model server at {self.base_url}. Is it running?"
                raise LLMError(message) from err
            if response.status_code in RETRY_STATUSES and attempt < self.max_retries:
                time.sleep(retry_wait(response, attempt))
                continue
            try:
                response.raise_for_status()
            except requests.HTTPError as err:
                status, detail = err.response.status_code, err.response.text
                raise LLMError(f"The model server returned an error: {status} {detail}") from err
            break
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
