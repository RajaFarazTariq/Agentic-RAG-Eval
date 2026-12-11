"""The web demo: ask the evaluated systems a question, or read their official test-set answers.

On a Hugging Face ZeroGPU Space the models run inside the app with Transformers, on a GPU
lent to it for each question, and the search index comes from a private dataset. Anywhere
else the app asks the model server of configs/base.yaml (Ollama on the laptop) and searches
data/index:
    python app.py
On Kaggle's GPUs (notebooks/kaggle_live_demo.ipynb) it runs a model itself too, and --share
gives a temporary public link, for showing the live demo to someone:
    python app.py --transformers --model Qwen/Qwen3-8B --share --set demo.device=auto
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

from scripts.run_system import load_reranker, system_function
from src.config import PROJECT_ROOT, apply_overrides, load_config
from src.demo import (SYSTEM_LABELS, Document, baseline_steps, cost_markdown, link_citations,
                      load_official, official_markdown, passages_markdown, question_choice, read_documents,
                      step_line, steps_markdown)
from src.llm import CallCounter, LLMClient, LLMError
from src.questions import Question, load_questions

try:  # on a ZeroGPU Space, each call of a function marked with spaces.GPU borrows the GPU
    import spaces
except ImportError:
    spaces = None

ON_SPACE = bool(os.environ.get("HF_SPACE_ID") or os.environ.get("SPACE_ID"))
LIVE_SYSTEMS = ("agentic_rag", "graded_rag", "rerank_rag", "vanilla_rag")
SYSTEM_KEYS = {SYSTEM_LABELS[system]: system for system in LIVE_SYSTEMS}
EXAMPLE_TYPES = ("factual", "paraphrase", "table", "multi_hop", "unanswerable")
OFF_TOPIC_EXAMPLE = "Can you recommend a good film for the weekend?"
REPO = "https://github.com/RajaFarazTariq/Agentic-RAG-Eval"

INTRO = f"""# Agentic RAG over Pakistani university and HEC rules

Ask about 42 official documents: 19 HEC policies and the regulations of 11 universities. Each answer
cites its pages, and you can follow every step the system took. These are the systems and models
evaluated on a 100-question test set ([results and code]({REPO}))."""

TRANSFORMERS_NOTE = """The models run here with Hugging Face Transformers, with the official runs' settings
(half precision, temperature 0, thinking off, at most 512 tokens per reply). The official runs used vLLM:
on the first 20 test questions, 158 of the 160 answers were the same word for word, and the other 2 had
the same facts and citations. vLLM also forced the graph's routing, grading and check replies into their
JSON form; here the prompts ask for it and each reply is checked."""
SPACE_NOTE = "A free GPU is lent to each question, with a daily limit per visitor (more when logged in to Hugging Face)."
CHECK_NOTE = "Answers come only from the documents: check the linked pages before relying on one."


@dataclass
class Loaded:
    """Everything the page needs, loaded once when the app starts."""

    documents: dict[str, Document]
    llms: dict[str, CallCounter]  # by model name
    systems: dict[tuple[str, str], Any]  # (model name, system) -> question -> Answer
    questions: dict[str, Question]  # the test set, by id
    official: dict[str, dict[str, dict[str, dict[str, Any]]]]  # src.demo.load_official
    examples: list[str]
    settings: dict[str, Any]  # top_k, rerank_candidates, max_question_chars, gpu_seconds
    note: str  # how the answers are made, under the page


STATE: Loaded | None = None  # filled by load() before the page starts


def space_index(config: dict[str, Any]) -> Path:
    """Download the search index from the private dataset named by the Space's settings."""
    from huggingface_hub import snapshot_download

    demo = config["demo"]
    repo = os.environ.get(demo["index_repo_env"], "").strip()
    token = os.environ.get(demo["token_env"], "").strip()
    if not repo or not token:
        raise RuntimeError(f"Set the Space variable {demo['index_repo_env']} (the index dataset) and "
                           f"the secret {demo['token_env']} (a read-only token for it).")
    folder = PROJECT_ROOT / config["index"]["path"]
    snapshot_download(repo, repo_type="dataset", token=token, local_dir=folder)
    return folder


def examples(config: dict[str, Any]) -> list[str]:
    """One dev-set question of each type, and an off-topic message for the router."""
    dev = load_questions(PROJECT_ROOT / config["data"]["dev_set"])
    picked = [next(question.question for question in dev if question.type == kind)
              for kind in EXAMPLE_TYPES if any(question.type == kind for question in dev)]
    return picked + [OFF_TOPIC_EXAMPLE]


def footer(in_app: bool, model: str) -> str:
    """The note under the page: how the answers are made, and a reminder to check them."""
    if in_app:
        notes = [" ".join(TRANSFORMERS_NOTE.split())] + ([SPACE_NOTE] if ON_SPACE else [])
    else:
        notes = [f"Running on this computer with {model} from the model server in configs/base.yaml."]
    return " ".join(notes + [CHECK_NOTE])


def load(config: dict[str, Any], transformers: bool = False, models: list[str] | None = None) -> Loaded:
    """Open the index, load the reranker and the models, and build the systems.

    The models run inside the app with Transformers on a Space, or with `transformers`; then
    `models` (names from demo.models) picks which to load, all of them by default.
    """
    from src.embeddings import Embedder  # heavy libraries: only when the app starts
    from src.vector_store import VectorStore

    in_app = ON_SPACE or transformers
    if in_app:  # Transformers cannot force a JSON form (see src/local_llm.py)
        config = apply_overrides(config, ["agentic.json_schema=false"])
    if ON_SPACE:  # every model goes on the GPU now: ZeroGPU moves them onto the lent GPU for each question
        config = apply_overrides(config, ["embeddings.device=cuda", "reranker.device=cuda"])
        index_dir = space_index(config)
    else:
        index_dir = PROJECT_ROOT / config["index"]["path"]
    if not (index_dir / "manifest.json").exists():
        raise FileNotFoundError("No saved index found. Build it first: python -m scripts.build_index")
    store = VectorStore(Embedder.from_config(config["embeddings"]),
                        collection_name=config["index"]["collection"], path=str(index_dir))
    reranker = load_reranker(config)
    if in_app:
        from src.local_llm import LocalLLM

        llms = {model["name"].split("/")[-1]: CallCounter(LocalLLM.from_config(model, config["demo"]))
                for model in config["demo"]["models"] if not models or model["name"] in models}
    else:
        llms = {config["llm"]["model"]: CallCounter(LLMClient.from_config(config["llm"]))}
    systems = {(model, system): system_function(system, config, llm, store, reranker)
               for model, llm in llms.items() for system in LIVE_SYSTEMS}
    questions = load_questions(PROJECT_ROOT / config["data"]["test_set"])
    settings = {"top_k": config["retrieval"]["top_k"],
                "rerank_candidates": config["retrieval"]["rerank_candidates"],
                **{key: config["demo"][key] for key in ("max_question_chars", "gpu_seconds")}}
    return Loaded(documents=read_documents(), llms=llms, systems=systems,
                  questions={question.id: question for question in questions},
                  official=load_official(PROJECT_ROOT / "results" / "test"),
                  examples=examples(config), settings=settings, note=footer(in_app, next(iter(llms))))


def gpu_seconds(question: str, system_label: str, model: str) -> int:
    """How long one question may hold the Space's GPU (ZeroGPU asks before each call)."""
    return STATE.settings["gpu_seconds"][SYSTEM_KEYS.get(system_label, "agentic_rag")]


def on_gpu(function):
    """Mark a function that needs the GPU; off the Space it runs as it is."""
    return spaces.GPU(duration=gpu_seconds)(function) if spaces is not None else function


@on_gpu
def ask(question: str, system_label: str, model: str) -> tuple[str, str, str, str]:
    """Answer one question. Returns the answer, the steps, the passages and the cost."""
    question = " ".join((question or "").split())
    limit = STATE.settings["max_question_chars"]
    if not question:
        raise gr.Error("Type a question first.")
    if len(question) > limit:
        raise gr.Error(f"Please keep the question under {limit} characters.")
    if system_label not in SYSTEM_KEYS or model not in STATE.llms:
        raise gr.Error("Choose a system and a model.")
    system, llm = SYSTEM_KEYS[system_label], STATE.llms[model]
    llm.reset()
    start = time.perf_counter()
    try:
        answer = STATE.systems[(model, system)](question)
    except LLMError as err:
        raise gr.Error(str(err)) from err
    seconds = time.perf_counter() - start
    documents = STATE.documents
    lines = ([step_line(step, documents) for step in answer.trace] if answer.trace else
             baseline_steps(system, STATE.settings["top_k"], STATE.settings["rerank_candidates"]))
    return ("### Answer\n\n" + link_citations(answer.text, documents), steps_markdown(lines),
            passages_markdown(answer.sources, documents),
            cost_markdown(model, seconds, llm.calls, llm.prompt_tokens, llm.completion_tokens))


def show_official(choice: str, model: str) -> str:
    """One test question with every system's official answer from that model."""
    question_id = (choice or "").split(" ", 1)[0]
    if question_id not in STATE.questions:
        return "Choose a test question."
    answers = STATE.official.get(question_id, {}).get(model, {})
    return official_markdown(STATE.questions[question_id], answers, STATE.documents)


def page() -> gr.Blocks:
    """The page: a tab to ask a question, and a tab with the official test-set answers."""
    models = list(STATE.llms)
    choices = [question_choice(question) for question in STATE.questions.values()]
    official_models = sorted({model for by_model in STATE.official.values() for model in by_model}, reverse=True)
    with gr.Blocks(title="Agentic RAG over university rules") as blocks:
        gr.Markdown(INTRO)
        with gr.Tab("Ask a question"):
            with gr.Row():
                question = gr.Textbox(label="Your question", lines=2, scale=3,
                                      max_length=STATE.settings["max_question_chars"],
                                      placeholder="e.g. What is the minimum CGPA to graduate from an Associate Degree?")
                with gr.Column(scale=2):
                    system = gr.Dropdown(list(SYSTEM_KEYS), value=SYSTEM_LABELS["agentic_rag"], label="System")
                    model = gr.Radio(models, value=models[0], label="Model")
            button = gr.Button("Ask", variant="primary")
            gr.Examples([[example] for example in STATE.examples], inputs=[question],
                        label="Examples (from the dev set, plus an off-topic message)")
            answer = gr.Markdown()
            cost = gr.Markdown()
            with gr.Accordion("Steps the system took", open=True):
                steps = gr.Markdown()
            with gr.Accordion("Passages the answer was written from", open=False):
                passages = gr.Markdown()
            for trigger in (button.click, question.submit):
                trigger(ask, inputs=[question, system, model], outputs=[answer, steps, passages, cost])
        with gr.Tab("Official test-set answers"):
            gr.Markdown("The answers scored in the results, unchanged, with the judge's verdicts. "
                        "The answer key is the reference answer the judge compared against.")
            with gr.Row():
                choice = gr.Dropdown(choices, value=choices[0], label="Test question", scale=3)
                official_model = gr.Radio(official_models, value=official_models[0], label="Model", scale=1)
            official = gr.Markdown(show_official(choices[0], official_models[0]))
            for trigger in (choice.change, official_model.change):
                trigger(show_official, inputs=[choice, official_model], outputs=official)
        gr.Markdown(STATE.note)
    return blocks


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line. On a Space the app starts without any."""
    names = [model["name"] for model in load_config()["demo"]["models"]]
    parser = argparse.ArgumentParser(description="The web demo: ask the evaluated systems a question.")
    parser.add_argument("--transformers", action="store_true",
                        help="run the models inside the app, as on the Space (needs a GPU)")
    parser.add_argument("--model", action="append", choices=names,
                        help="with --transformers: load only this model (repeatable; default: all)")
    parser.add_argument("--share", action="store_true", help="also give a temporary public link")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="change a setting, e.g. --set demo.device=auto (repeatable)")
    return parser.parse_args(argv)


def main() -> None:
    global STATE
    args = arguments()
    # On ZeroGPU the models must be placed before the page starts.
    STATE = load(load_config(overrides=args.set), transformers=args.transformers, models=args.model)
    page().launch(share=args.share)


if __name__ == "__main__":
    main()
