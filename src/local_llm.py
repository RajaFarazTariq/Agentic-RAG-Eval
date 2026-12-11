"""Run a model inside this program with Transformers, instead of asking a model server.

The web demo uses it on a Hugging Face ZeroGPU Space, where no vLLM or Ollama server can
run: the GPU is lent to the app for each question. `LocalLLM.chat` keeps the contract of
`LLMClient.chat`, so every system runs unchanged. It copies the official runs' settings:
the same model files, half precision (vLLM's "--dtype half" on Kaggle's T4s), thinking
switched off, greedy decoding (temperature 0) and at most 512 new tokens per reply.

One difference remains: a server can force a reply into a JSON form (structured outputs),
and Transformers cannot. Systems 4 and 5 must then run with `agentic.json_schema` off,
which leaves the form to the prompts ("Reply with JSON only") and the graph's checks of
each reply. `chat` refuses a `response_format` rather than silently ignore it.
"""

from __future__ import annotations

import time
from typing import Any

from src.llm import LLMResponse


class LocalLLM:
    """A chat model held in this program's memory (on the GPU when there is one)."""

    def __init__(self, model: Any, tokenizer: Any, name: str, max_new_tokens: int = 512,
                 chat_template_kwargs: dict[str, Any] | None = None) -> None:
        """`model` and `tokenizer` are a loaded Transformers model and its tokenizer.

        `chat_template_kwargs` go to the chat template, for example {"enable_thinking": False}
        to switch off Qwen3's thinking, as in the official runs.
        """
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}.")
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        stop = model.generation_config.eos_token_id
        self.stop_tokens = set(stop if isinstance(stop, list) else [stop])

    @classmethod
    def load(cls, name: str, revision: str, dtype: str = "float16", device: str = "cuda",
             max_new_tokens: int = 512, chat_template_kwargs: dict[str, Any] | None = None
             ) -> LocalLLM:
        """Download (once) and load a model at an exact version.

        `device` is "cuda" (one GPU, as on the Space), "cpu", or "auto" to spread a model too big
        for one GPU over several (Qwen3-8B on Kaggle's two T4s; needs the accelerate library).
        """
        import torch  # heavy libraries: only when a model is loaded
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        placement = {"device_map": "auto"} if device == "auto" else {}
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=getattr(torch, dtype),
                                                     **placement)
        if device != "auto":
            model.to(device)
        model.eval()
        return cls(model, tokenizer, name, max_new_tokens, chat_template_kwargs)

    @classmethod
    def from_config(cls, model: dict[str, str], settings: dict[str, Any]) -> LocalLLM:
        """Load one model of the config's `demo.models` with the `demo` section's settings."""
        return cls.load(model["name"], model["revision"], dtype=settings["dtype"], device=settings["device"],
                        max_new_tokens=settings["max_new_tokens"],
                        chat_template_kwargs=settings["chat_template_kwargs"])

    def prompt(self, messages: list[dict[str, str]]) -> str:
        """The conversation as the model reads it, through the model's own chat template."""
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **self.chat_template_kwargs)

    def chat(self, messages: list[dict[str, str]],
             response_format: dict[str, Any] | None = None) -> LLMResponse:
        """Write the model's reply to a conversation, as LLMClient.chat does through a server."""
        if response_format is not None:
            raise ValueError("A model run with Transformers cannot be forced into a JSON form: "
                             "set agentic.json_schema to false.")
        import torch

        start = time.perf_counter()
        # The template already holds the special tokens, so the tokenizer must not add more.
        inputs = self.tokenizer(self.prompt(messages), return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        read = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            # Greedy decoding, as temperature 0 on a server. The None values switch off the
            # sampling settings of the model's generation_config, which greedy decoding ignores.
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
                                         temperature=None, top_p=None, top_k=None)
        written = output[0, read:].tolist()
        ended = bool(written) and written[-1] in self.stop_tokens
        text = self.tokenizer.decode(written, skip_special_tokens=True)
        return LLMResponse(text=text, prompt_tokens=read, completion_tokens=len(written),
                           seconds=time.perf_counter() - start,
                           finish_reason="stop" if ended or len(written) < self.max_new_tokens else "length")
