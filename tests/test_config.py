"""Tests for src/config.py and configs/base.yaml."""

import re

import pytest

from src.config import apply_overrides, load_config
from src.judge import Judge
from src.llm import LLMClient


def test_config_has_every_section(config):
    for section in ("llm", "judge", "embeddings", "retrieval"):
        assert section in config, f"configs/base.yaml is missing the '{section}' section"


def test_llm_settings_build_a_client(config):
    # Fails with a TypeError if a key in the `llm` section is misspelled or missing.
    client = LLMClient.from_config(config["llm"])
    assert client.model
    assert client.temperature == 0.0


def test_thinking_is_switched_off_by_default(config):
    # Ollama's switch. With thinking on, Qwen3-4B wrote 375 tokens (95 s) for a one-number
    # answer; with it off, 3 tokens (4 s).
    assert LLMClient.from_config(config["llm"]).extra_body == {"reasoning_effort": "none"}


def test_extra_body_can_be_set_from_the_command_line():
    override = 'llm.extra_body={"chat_template_kwargs": {"enable_thinking": false}}'
    client = LLMClient.from_config(load_config(overrides=[override])["llm"])
    assert client.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_judge_settings_build_a_judge(config, monkeypatch):
    # Fails with a TypeError if a key in the `judge` section is misspelled or missing.
    monkeypatch.setenv(config["judge"]["api_key_env"], "test-key")
    judge = Judge.from_config(config["judge"])
    assert judge.client.temperature == 0.0 and judge.client.max_retries > 0


def test_judge_is_not_from_the_answering_models_family(config):
    # Models tend to favour answers that sound like their own.
    assert "qwen" in config["llm"]["model"].lower()
    assert "qwen" not in config["judge"]["model"].lower()


def test_embedding_model_is_pinned(config):
    # A full 40-character commit hash means the exact same model files every time.
    assert re.fullmatch(r"[0-9a-f]{40}", config["embeddings"]["revision"])


def test_document_titles_are_on_by_default(config):
    # Chosen on the dev set: right page in the top 3 for 12/16 questions vs 5/16 without.
    assert config["index"]["add_document_title"] is True


def test_overrides_change_nested_settings_with_yaml_types():
    config = {"index": {"path": "data/index", "add_document_title": False}, "top": 3}
    apply_overrides(config, ["index.path=data/index_titles", "index.add_document_title=true",
                             "top=5"])
    assert config == {"index": {"path": "data/index_titles", "add_document_title": True}, "top": 5}


@pytest.mark.parametrize("override, error", [
    ("index.pth=x", KeyError),         # typo in the last part
    ("indx.path=x", KeyError),         # typo in a section
    ("index.path", ValueError),        # no '='
])
def test_bad_overrides_are_rejected(override, error):
    with pytest.raises(error):
        apply_overrides({"index": {"path": "data/index"}}, [override])


def test_load_config_applies_overrides():
    assert load_config(overrides=["retrieval.top_k=7"])["retrieval"]["top_k"] == 7


def test_top_k_is_a_positive_whole_number(config):
    top_k = config["retrieval"]["top_k"]
    assert isinstance(top_k, int) and top_k > 0


def test_the_demo_runs_the_official_models_with_the_official_settings(config):
    from scripts.compare_llms import EXTRA_BODY
    from scripts.official_runs import MODELS
    from scripts.run_system import RETRIEVAL_SYSTEMS

    demo = config["demo"]
    assert {model["name"] for model in demo["models"]} == {candidate.model for candidate in MODELS}
    assert all(re.fullmatch(r"[0-9a-f]{40}", model["revision"]) for model in demo["models"])
    assert demo["dtype"] == "float16"  # vLLM's "--dtype half" on the T4s
    assert demo["chat_template_kwargs"] == EXTRA_BODY["chat_template_kwargs"]
    assert demo["max_new_tokens"] == EXTRA_BODY["max_tokens"]
    assert set(demo["gpu_seconds"]) == RETRIEVAL_SYSTEMS
