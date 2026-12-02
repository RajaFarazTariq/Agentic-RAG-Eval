"""Tests for src/llm.py.

Tests marked `integration` need the model server (Ollama) and are skipped
automatically when it isn't running.
"""

import pytest
import requests

from src.llm import LLMClient, LLMError

MESSAGES = [{"role": "user", "content": "Reply with the single word: hello"}]


def _server_is_running(base_url: str) -> bool:
    try:
        requests.get(f"{base_url}/models", timeout=5)
    except requests.RequestException:
        return False
    return True


@pytest.fixture(scope="module")
def client(config) -> LLMClient:
    client = LLMClient.from_config(config["llm"])
    if not _server_is_running(client.base_url):
        pytest.skip(f"model server not running at {client.base_url}")
    return client


def test_unreachable_server_gives_clear_error():
    client = LLMClient(base_url="http://localhost:9/v1", model="any", timeout_seconds=30)
    with pytest.raises(LLMError, match="Could not reach"):
        client.chat(MESSAGES)


@pytest.mark.integration
def test_chat_returns_text_and_token_counts(client):
    reply = client.chat(MESSAGES)
    assert reply.text.strip()
    assert reply.prompt_tokens > 0
    assert reply.completion_tokens > 0
    assert reply.seconds > 0


@pytest.mark.integration
def test_unknown_model_gives_clear_error(client):
    unknown = LLMClient(base_url=client.base_url, model="no-such-model")
    with pytest.raises(LLMError, match="404"):
        unknown.chat(MESSAGES)


@pytest.mark.integration
def test_slow_answer_gives_clear_timeout_error(client):
    impatient = LLMClient(base_url=client.base_url, model=client.model, timeout_seconds=0.01)
    with pytest.raises(LLMError, match="did not answer"):
        impatient.chat(MESSAGES)
