"""Tests for src/local_llm.py, with a fake model and tokenizer instead of downloaded ones."""

from types import SimpleNamespace

import pytest
import torch

from src.local_llm import LocalLLM

STOP = 151645  # Qwen3's end-of-turn token
MESSAGES = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Fee?"}]


class FakeInputs(dict):
    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "<prompt>" + "|".join(message["content"] for message in messages)

    def __call__(self, text, **kwargs):
        self.text, self.kwargs = text, kwargs
        return FakeInputs(input_ids=torch.tensor([[11, 12, 13, 14]]), attention_mask=torch.ones(1, 4))

    def decode(self, ids, skip_special_tokens):
        return " ".join(f"w{i}" for i in ids if not (skip_special_tokens and i == STOP))


class FakeModel:
    device = "cuda:0"

    def __init__(self, new_tokens, eos=(STOP, 151643)):
        self.new_tokens = new_tokens
        self.generation_config = SimpleNamespace(eos_token_id=list(eos) if len(eos) > 1 else eos[0])

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.cat([kwargs["input_ids"], torch.tensor([self.new_tokens])], dim=1)


def local(new_tokens, max_new_tokens=512, **model_args):
    tokenizer, model = FakeTokenizer(), FakeModel(new_tokens, **model_args)
    llm = LocalLLM(model, tokenizer, "Qwen/Qwen3-4B", max_new_tokens,
                   chat_template_kwargs={"enable_thinking": False})
    return llm, model, tokenizer


def test_the_reply_is_written_greedily_from_the_models_own_template_without_thinking():
    llm, model, tokenizer = local([21, 22, STOP])
    reply = llm.chat(MESSAGES)
    assert tokenizer.template_kwargs == {"tokenize": False, "add_generation_prompt": True,
                                         "enable_thinking": False}
    assert tokenizer.text == "<prompt>Answer briefly.|Fee?"
    assert tokenizer.kwargs == {"return_tensors": "pt", "add_special_tokens": False}
    assert model.kwargs["input_ids"].tolist() == [[11, 12, 13, 14]]
    assert {key: model.kwargs[key] for key in ("do_sample", "max_new_tokens", "temperature", "top_p", "top_k")
            } == {"do_sample": False, "max_new_tokens": 512, "temperature": None, "top_p": None, "top_k": None}
    assert reply.text == "w21 w22"  # only the new tokens, without the end-of-turn token
    assert (reply.prompt_tokens, reply.completion_tokens, reply.finish_reason) == (4, 3, "stop")
    assert reply.seconds >= 0


def test_a_reply_cut_off_by_the_token_limit_says_so():
    llm, _, _ = local([21, 22, 23], max_new_tokens=3)
    reply = llm.chat(MESSAGES)
    assert (reply.text, reply.completion_tokens, reply.finish_reason) == ("w21 w22 w23", 3, "length")
    llm, _, _ = local([21, 22, 151643], max_new_tokens=3)  # Qwen3's other stop token, at the limit
    assert llm.chat(MESSAGES).finish_reason == "stop"


def test_a_model_with_a_single_stop_token_is_understood():
    llm, _, _ = local([21, STOP], eos=(STOP,))
    assert llm.stop_tokens == {STOP} and llm.chat(MESSAGES).finish_reason == "stop"


def test_a_json_form_cannot_be_forced_and_is_refused_rather_than_ignored():
    llm, model, _ = local([21, STOP])
    with pytest.raises(ValueError, match="agentic.json_schema"):
        llm.chat(MESSAGES, response_format={"type": "json_schema"})
    assert not hasattr(model, "kwargs")  # nothing was generated


def test_a_token_limit_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        local([STOP], max_new_tokens=0)
