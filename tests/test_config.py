"""Tests for src/config.py and configs/base.yaml."""

from src.llm import LLMClient


def test_config_has_every_section(config):
    for section in ("llm", "embeddings", "retrieval"):
        assert section in config, f"configs/base.yaml is missing the '{section}' section"


def test_llm_settings_build_a_client(config):
    # Fails with a TypeError if a key in the `llm` section is misspelled or missing.
    client = LLMClient.from_config(config["llm"])
    assert client.model
    assert client.temperature == 0.0


def test_top_k_is_a_positive_whole_number(config):
    top_k = config["retrieval"]["top_k"]
    assert isinstance(top_k, int) and top_k > 0
