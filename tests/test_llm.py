"""Tests for src/llm.py.

Tests marked `integration` need the model server (Ollama) and are skipped
automatically when it isn't running. The others replace the server with a fake.
"""

from collections.abc import Iterator

import pytest
import requests

from src.llm import LLMClient, LLMError

MESSAGES = [{"role": "user", "content": "Reply with the single word: hello"}]
REPLY = {
    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 1},
}


class FakeResponse:
    def __init__(self, data: dict) -> None:
        self.data = data

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self.data


@pytest.fixture
def fake_server(monkeypatch) -> dict:
    """Replace the HTTP call: record each request and answer with `fake_server["reply"]`."""
    server: dict = {"reply": REPLY, "requests": []}

    def fake_post(url, json, timeout):
        server["requests"].append({"url": url, "body": json, "timeout": timeout})
        return FakeResponse(server["reply"])

    monkeypatch.setattr(requests, "post", fake_post)
    return server


def test_request_has_model_messages_and_temperature_only(fake_server):
    reply = LLMClient(base_url="http://server/v1/", model="m", timeout_seconds=9).chat(MESSAGES)
    sent = fake_server["requests"][0]
    assert sent["url"] == "http://server/v1/chat/completions"
    assert sent["body"] == {"model": "m", "messages": MESSAGES, "temperature": 0.0}
    assert sent["timeout"] == 9
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == ("hello", 12, 1)
    assert reply.finish_reason == "stop"


def test_extra_body_is_added_to_every_request(fake_server):
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 512}
    client = LLMClient(base_url="http://server/v1", model="m", extra_body=extra)
    client.chat(MESSAGES)
    client.chat(MESSAGES)
    for sent in fake_server["requests"]:
        assert sent["body"] == {"model": "m", "messages": MESSAGES, "temperature": 0.0, **extra}


def test_extra_body_is_copied_so_later_changes_do_not_leak_in(fake_server):
    extra = {"max_tokens": 512}
    client = LLMClient(base_url="http://server/v1", model="m", extra_body=extra)
    extra["max_tokens"] = 1
    client.chat(MESSAGES)
    assert fake_server["requests"][0]["body"]["max_tokens"] == 512


@pytest.mark.parametrize("field", ["model", "messages", "temperature"])
def test_extra_body_cannot_replace_fields_that_have_their_own_setting(field):
    with pytest.raises(ValueError, match=field):
        LLMClient(base_url="http://server/v1", model="m", extra_body={field: "x"})


def test_missing_text_usage_and_finish_reason_have_safe_defaults(fake_server):
    fake_server["reply"] = {"choices": [{"message": {"content": None}}]}
    reply = LLMClient(base_url="http://server/v1", model="m").chat(MESSAGES)
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == ("", 0, 0)
    assert reply.finish_reason == ""


def _server_is_running(base_url: str) -> bool:
    try:
        requests.get(f"{base_url}/models", timeout=5)
    except requests.RequestException:
        return False
    return True


def _unload_model(client: LLMClient) -> None:
    """Ask Ollama to free the model's memory now, so later tests have room for BGE-M3.

    Ollama keeps a model in memory for 5 minutes after use; on a 16 GB laptop that can
    leave too little memory for the next model. Other servers just don't answer this.
    """
    server_root = client.base_url.removesuffix("/v1")
    try:
        requests.post(
            f"{server_root}/api/generate",
            json={"model": client.model, "keep_alive": 0},
            timeout=30,
        )
    except requests.RequestException:
        pass


@pytest.fixture(scope="module")
def client(config) -> Iterator[LLMClient]:
    client = LLMClient.from_config(config["llm"])
    if not _server_is_running(client.base_url):
        pytest.skip(f"model server not running at {client.base_url}")
    yield client
    _unload_model(client)  # runs after the last test in this file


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
