"""Tests for src/config.py and configs/base.yaml."""

import re

from src.llm import LLMClient


def test_config_has_every_section(config):
    for section in ("llm", "embeddings", "retrieval"):
        assert section in config, f"configs/base.yaml is missing the '{section}' section"


def test_llm_settings_build_a_client(config):
    # Fails with a TypeError if a key in the `llm` section is misspelled or missing.
    client = LLMClient.from_config(config["llm"])
    assert client.model
    assert client.temperature == 0.0


def test_embedding_model_is_pinned(config):
    # A full 40-character commit hash means the exact same model files every time.
    assert re.fullmatch(r"[0-9a-f]{40}", config["embeddings"]["revision"])


def test_top_k_is_a_positive_whole_number(config):
    top_k = config["retrieval"]["top_k"]
    assert isinstance(top_k, int) and top_k > 0
