"""Tests for app.py, the web demo, with fake systems instead of models (needs Gradio)."""

import pytest

gr = pytest.importorskip("gradio")

import app  # noqa: E402  (after the check that Gradio is installed)
from src.baselines import Answer  # noqa: E402
from src.demo import SYSTEM_LABELS, Document  # noqa: E402
from src.llm import CallCounter, LLMError, LLMResponse  # noqa: E402
from src.questions import Question, Source  # noqa: E402
from src.search_result import SearchResult  # noqa: E402

DOCS = {"fee_policy": Document("HEC Fee Refund Policy", "https://hec.gov.pk/refund.pdf")}
HIT = SearchResult("fee_policy:p6:c0", "Fees are refunded in full.", 0.9, {"doc_name": "fee_policy", "page": 6})
TRACE = [{"step": "route_question", "route": "documents", "reason": ""},
         {"step": "retrieve", "query": "Fee?", "found": 20},
         {"step": "rerank", "passages": [["fee_policy", 6]], "search_ranks": [1]},
         {"step": "grade_documents", "passages": [["fee_policy", 6]], "relevant": [1], "complete": True,
          "missing": "", "reason": ""},
         {"step": "generate", "passages": 1, "attempt": 1},
         {"step": "check_hallucination", "supported": True, "unsupported": [], "reason": ""}]
QUESTION = Question("test-001", "Fee?", "factual", "Rs 100.", (Source("fee_policy", 6, "x"),))


class FakeClient:
    def chat(self, messages):
        return LLMResponse(text="Rs 100 [1].", prompt_tokens=300, completion_tokens=12, seconds=0.5)


@pytest.fixture
def state(monkeypatch):
    llm = CallCounter(FakeClient())

    def system(name):
        def answer(question):
            if question == "fail":
                raise LLMError("The model server returned an error: 500")
            reply = llm.chat([{"role": "user", "content": question}])
            return Answer(question, "Rs 100 [fee_policy, p. 6].", [("fee_policy", 6)], [HIT], reply,
                          trace=TRACE if name == "agentic_rag" else [])
        return answer

    official = {"test-001": {"Qwen3-8B": {"vanilla_rag": {
        "answer": "Rs 100 [fee_policy, p. 6].", "correctness": "correct", "correctness_by": "judge",
        "faithfulness": "supported", "scores": {"refused": False}, "seconds": 3.0, "llm_calls": 1,
        "retrieved": [["fee_policy", 6]]}}}}
    loaded = app.Loaded(documents=DOCS, llms={"Qwen3-8B": llm},
                        systems={("Qwen3-8B", name): system(name) for name in app.LIVE_SYSTEMS},
                        questions={QUESTION.id: QUESTION}, official=official, examples=["Fee?"],
                        settings={"top_k": 3, "rerank_candidates": 20, "max_question_chars": 50,
                                  "gpu_seconds": {"vanilla_rag": 30, "rerank_rag": 30, "graded_rag": 60,
                                                  "agentic_rag": 90}},
                        note="How the answers are made.")
    monkeypatch.setattr(app, "STATE", loaded)
    return loaded


def test_an_answer_comes_with_its_linked_sources_steps_passages_and_cost(state):
    answer, steps, passages, cost = app.ask("  Fee? ", SYSTEM_LABELS["vanilla_rag"], "Qwen3-8B")
    assert answer == "### Answer\n\nRs 100 [fee\\_policy, p. 6](https://hec.gov.pk/refund.pdf#page=6)."
    assert steps == "1. **Search**: the question finds the 3 closest passages.\n2. **Answer** from them."
    assert passages.startswith("**[1]** [HEC Fee Refund Policy, p. 6]")
    assert cost.startswith("Qwen3-8B · ") and "1 model call · 300 tokens read, 12 written" in cost


def test_the_graphs_own_steps_are_shown_and_costs_are_counted_per_question(state):
    app.ask("Fee?", SYSTEM_LABELS["agentic_rag"], "Qwen3-8B")
    _, steps, _, cost = app.ask("Fee?", SYSTEM_LABELS["agentic_rag"], "Qwen3-8B")
    assert [line.split("**")[1] for line in steps.splitlines()] == [
        "Route", "Search", "Rerank", "Grade", "Answer", "Check"]
    assert "1 model call" in cost  # not 2: the count starts again for each question


@pytest.mark.parametrize("question, system, model, message", [
    ("   ", SYSTEM_LABELS["agentic_rag"], "Qwen3-8B", "Type a question"),
    ("x" * 51, SYSTEM_LABELS["agentic_rag"], "Qwen3-8B", "under 50 characters"),
    ("Fee?", SYSTEM_LABELS["llm_only"], "Qwen3-8B", "Choose a system"),
    ("Fee?", SYSTEM_LABELS["agentic_rag"], "GPT", "Choose a system"),
    ("fail", SYSTEM_LABELS["agentic_rag"], "Qwen3-8B", "returned an error"),
])
def test_problems_are_shown_as_plain_messages(state, question, system, model, message):
    with pytest.raises(gr.Error, match=message):
        app.ask(question, system, model)


def test_the_official_answers_tab(state):
    page = app.show_official(app.question_choice(QUESTION), "Qwen3-8B")
    assert "**Answer key:** Rs 100." in page and "#### System 2: vanilla RAG\n✔️ Correct" in page
    assert app.show_official("", "Qwen3-8B") == "Choose a test question."


def test_each_system_holds_the_gpu_only_as_long_as_it_needs(state):
    assert app.gpu_seconds("Fee?", SYSTEM_LABELS["vanilla_rag"], "Qwen3-8B") == 30
    assert app.gpu_seconds("Fee?", SYSTEM_LABELS["agentic_rag"], "Qwen3-8B") == 90


def test_the_page_is_built(state):
    assert isinstance(app.page(), gr.Blocks)


def test_the_examples_cover_every_question_type_and_the_router(config):
    examples = app.examples(config)
    assert len(examples) == len(app.EXAMPLE_TYPES) + 1 and examples[-1] == app.OFF_TOPIC_EXAMPLE
    assert len(set(examples)) == len(examples)


def test_the_note_under_the_page_says_how_the_answers_are_made(monkeypatch):
    monkeypatch.setattr(app, "ON_SPACE", False)
    on_kaggle = app.footer(True, "Qwen3-8B")
    assert "Transformers" in on_kaggle and "158 of the 160" in on_kaggle and "\n" not in on_kaggle
    assert app.SPACE_NOTE not in on_kaggle and on_kaggle.endswith(app.CHECK_NOTE)
    assert app.footer(False, "qwen3:4b-q4_K_M").startswith("Running on this computer with qwen3:4b-q4_K_M")
    monkeypatch.setattr(app, "ON_SPACE", True)
    assert app.SPACE_NOTE in app.footer(True, "Qwen3-8B")


def test_the_live_link_on_kaggle_is_asked_for_on_the_command_line():
    args = app.arguments(["--transformers", "--model", "Qwen/Qwen3-8B", "--share", "--set", "demo.device=auto"])
    assert (args.transformers, args.model, args.share, args.set) == (True, ["Qwen/Qwen3-8B"], True,
                                                                     ["demo.device=auto"])
    assert app.arguments([]).transformers is False  # a Space starts the app without arguments
    with pytest.raises(SystemExit):
        app.arguments(["--transformers", "--model", "Qwen/Qwen3-14B"])  # not one of demo.models
