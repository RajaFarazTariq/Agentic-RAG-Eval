"""Tests for src/llm.py.

Tests marked `integration` need the model server (Ollama) and are skipped
automatically when it isn't running. The others replace the server with a fake.
"""

from collections.abc import Iterator

import pytest
import requests

from src.llm import (MAX_WAIT_SECONDS, CallCounter, LLMClient, LLMError, json_object,
                     json_schema_format, retry_wait)

MESSAGES = [{"role": "user", "content": "Reply with the single word: hello"}]
REPLY = {
    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 1},
}


class FakeResponse:
    def __init__(self, data: dict, status_code: int = 200, headers: dict | None = None) -> None:
        self.data = data
        self.status_code = status_code
        self.headers = headers or {}
        self.text = str(data)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def json(self) -> dict:
        return self.data


@pytest.fixture
def fake_server(monkeypatch) -> dict:
    """Replace the HTTP call: record each request and answer with `fake_server["reply"]`.

    Put FakeResponse objects in `fake_server["queue"]` to send those first, in order.
    Waits between retries are recorded in `fake_server["sleeps"]` instead of slept.
    """
    server: dict = {"reply": REPLY, "requests": [], "queue": [], "sleeps": []}

    def fake_post(url, json, headers, timeout):
        server["requests"].append({"url": url, "body": json, "headers": headers,
                                   "timeout": timeout})
        if server["queue"]:
            return server["queue"].pop(0)
        return FakeResponse(server["reply"])

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr("src.llm.time.sleep", server["sleeps"].append)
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


# API keys and retries ---------------------------------------------------------------

def test_api_key_is_read_from_the_environment_and_sent(fake_server, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "  abc123  ")
    LLMClient(base_url="http://server/v1", model="m", api_key_env="TEST_LLM_KEY").chat(MESSAGES)
    assert fake_server["requests"][0]["headers"] == {"Authorization": "Bearer abc123"}


def test_local_servers_get_no_key_header(fake_server):
    LLMClient(base_url="http://server/v1", model="m").chat(MESSAGES)
    assert fake_server["requests"][0]["headers"] == {}


def test_a_missing_api_key_is_reported_by_name(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(LLMError, match="TEST_LLM_KEY"):
        LLMClient(base_url="http://server/v1", model="m", api_key_env="TEST_LLM_KEY")


def test_a_busy_server_is_asked_again_after_the_wait_it_names(fake_server):
    fake_server["queue"] = [FakeResponse({}, 429, {"retry-after": "3"})]
    reply = LLMClient(base_url="http://server/v1", model="m", max_retries=2).chat(MESSAGES)
    assert reply.text == "hello"
    assert fake_server["sleeps"] == [3.5]
    assert len(fake_server["requests"]) == 2


def test_retries_stop_after_max_retries(fake_server):
    fake_server["queue"] = [FakeResponse({}, 503), FakeResponse({}, 503), FakeResponse({}, 429)]
    client = LLMClient(base_url="http://server/v1", model="m", max_retries=2)
    with pytest.raises(LLMError, match="429"):
        client.chat(MESSAGES)
    assert fake_server["sleeps"] == [2.0, 4.0]  # no retry-after header: 2 s, then 4 s


def test_other_errors_are_not_retried(fake_server):
    fake_server["queue"] = [FakeResponse({"error": "bad request"}, 400)]
    with pytest.raises(LLMError, match="400"):
        LLMClient(base_url="http://server/v1", model="m", max_retries=5).chat(MESSAGES)
    assert fake_server["sleeps"] == []


def test_waits_are_capped():
    huge = FakeResponse({}, 429, {"retry-after": "99999"})
    assert retry_wait(huge, attempt=0) == MAX_WAIT_SECONDS
    assert retry_wait(FakeResponse({}, 429), attempt=10) == MAX_WAIT_SECONDS
    assert retry_wait(FakeResponse({}, 429, {"retry-after": "soon"}), attempt=1) == 4.0


def test_call_counter_adds_up_calls_tokens_and_seconds(fake_server):
    counter = CallCounter(LLMClient(base_url="http://server/v1", model="m"))
    counter.chat(MESSAGES)
    reply = counter.chat(MESSAGES)
    assert reply.text == "hello"
    assert (counter.calls, counter.prompt_tokens, counter.completion_tokens) == (2, 24, 2)
    assert counter.seconds >= 0
    counter.reset()
    assert (counter.calls, counter.prompt_tokens, counter.completion_tokens) == (0, 0, 0)


def test_a_response_format_is_sent_only_with_the_call_that_asks_for_it(fake_server):
    form = json_schema_format("grading", {"type": "object"})
    counter = CallCounter(LLMClient(base_url="http://server/v1", model="m"))
    counter.chat(MESSAGES, response_format=form)
    counter.chat(MESSAGES)
    first, second = (sent["body"] for sent in fake_server["requests"])
    assert first["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "grading", "schema": {"type": "object"}, "strict": True}}
    assert "response_format" not in second


def test_the_json_object_is_found_inside_other_text():
    assert json_object('Here:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    for text in ("no json", "[1, 2]", '{"a": 1'):
        with pytest.raises(ValueError):
            json_object(text)


def test_negative_max_retries_is_rejected():
    with pytest.raises(ValueError):
        LLMClient(base_url="http://server/v1", model="m", max_retries=-1)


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
