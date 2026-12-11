"""Tests for scripts/run_system.py, with fake systems instead of models."""

import json
import subprocess
import sys

import pytest

from scripts.run_system import answer_record, graph_settings, run_questions, system_function, uses_reranker
from src.baselines import Answer
from src.config import PROJECT_ROOT, load_config
from src.llm import CallCounter, LLMError, LLMResponse
from src.questions import Question, Source
from src.search_result import SearchResult

QUESTIONS = [Question(id=f"q{n}", question=f"Question {n}?", type="factual", reference_answer="A.",
                      sources=(Source("policy", n, "x"),)) for n in (1, 2, 3)]
HIT = SearchResult("policy:p1:c0", "Some passage.", 0.71234, {"doc_name": "policy", "page": 1})


class FakeClient:
    """Counts as one model call per question, like a one-call system."""

    def chat(self, messages):
        return LLMResponse(text="Answer [1].", prompt_tokens=300, completion_tokens=12, seconds=0.5)


def fake_rag(llm):
    def answer(question):
        if question == "Question 2?":
            raise LLMError("The model did not answer within 300 seconds.")
        reply = llm.chat([{"role": "user", "content": question}])
        return Answer(question=question, text="Answer [policy, p. 1].", citations=[("policy", 1)],
                      sources=[HIT], llm=reply, retrieval_seconds=0.25)
    return answer


def test_a_record_holds_the_answer_passages_and_costs():
    llm = CallCounter(FakeClient())
    record = answer_record(QUESTIONS[0], fake_rag(llm), llm)
    assert record["answer"] == "Answer [policy, p. 1]." and record["raw_answer"] == "Answer [1]."
    assert record["citations"] == [["policy", 1]]
    assert record["retrieved"] == [{"id": "policy:p1:c0", "doc": "policy", "page": 1,
                                    "score": 0.7123, "text": "Some passage."}]
    assert (record["llm_calls"], record["prompt_tokens"], record["completion_tokens"]) == (1, 300, 12)
    assert record["retrieval_seconds"] == 0.25 and record["error"] == ""


def test_a_reranked_passage_also_records_its_rank_in_the_first_search():
    reranked = SearchResult(HIT.id, HIT.text, 0.98, {**HIT.metadata, "search_rank": 7})
    llm = CallCounter(FakeClient())

    def system(question):
        return Answer(question=question, text="A.", citations=[], sources=[reranked],
                      llm=llm.chat([]))

    record = answer_record(QUESTIONS[0], system, llm)
    assert record["retrieved"][0]["search_rank"] == 7 and record["retrieved"][0]["score"] == 0.98


def test_the_graphs_steps_are_saved_with_its_answer():
    llm = CallCounter(FakeClient())
    trace = [{"step": "retrieve", "query": "Question 1?", "found": 20}, {"step": "refuse"}]

    def system(question):
        return Answer(question=question, text="I couldn't find this in the documents.", citations=[],
                      trace=trace)

    record = answer_record(QUESTIONS[0], system, llm)
    assert record["trace"] == trace and record["retrieved"] == [] and record["raw_answer"] == record["answer"]
    assert "trace" not in answer_record(QUESTIONS[0], fake_rag(llm), llm)  # the baselines have none


def test_system_4_has_no_routing_or_answer_check_and_system_5_has_both():
    config = load_config()
    system_4 = graph_settings("graded_rag", config)
    assert system_4.route_question is False and system_4.check_hallucination is False
    system_5 = graph_settings("agentic_rag", config)
    assert system_5.route_question is True
    assert system_5.check_hallucination is True and system_5.max_generations == 2
    assert system_5.rewrite_query is True  # everything else is as in system 4


class FakeStore:
    def __init__(self):
        self.searches = []

    def search(self, query, top_k):
        self.searches.append((query, top_k))
        return [HIT]


def test_the_official_runs_and_the_demo_build_their_systems_the_same_way(config):
    from src.graph import AgenticRAG

    llm, store = CallCounter(FakeClient()), FakeStore()
    with pytest.raises(ValueError, match="Unknown system"):
        system_function("best_rag", config, llm, store)
    with pytest.raises(ValueError, match="needs the index"):
        system_function("vanilla_rag", config, llm)
    with pytest.raises(ValueError, match="needs the reranker"):
        system_function("agentic_rag", config, llm, store)
    answer = system_function("vanilla_rag", config, llm, store)("Question 1?")
    assert store.searches == [("Question 1?", 3)] and answer.citations == [("policy", 1)]
    system_5 = system_function("agentic_rag", config, llm, store, reranker=object())
    assert isinstance(system_5, AgenticRAG) and system_5.settings == graph_settings("agentic_rag", config)
    assert uses_reranker("rerank_rag", config) and uses_reranker("graded_rag", config)
    assert not uses_reranker("vanilla_rag", config) and not uses_reranker("llm_only", config)


def test_a_model_error_is_recorded_and_the_counter_starts_fresh_each_question():
    llm = CallCounter(FakeClient())
    answer_record(QUESTIONS[0], fake_rag(llm), llm)
    record = answer_record(QUESTIONS[1], fake_rag(llm), llm)
    assert "did not answer" in record["error"] and record["answer"] == ""
    assert record["llm_calls"] == 0


def test_a_system_without_retrieval_records_no_passages():
    llm = CallCounter(FakeClient())
    record = answer_record(QUESTIONS[0], fake_rag(llm), llm, retrieval=False)
    assert record["retrieved"] is None


def test_the_run_is_saved_after_every_question_and_can_resume(tmp_path):
    out, llm = tmp_path / "run.json", CallCounter(FakeClient())
    saved_sizes = []

    def watching(question):  # see how many records the file holds before each new answer
        if out.exists():
            saved_sizes.append(len(json.loads(out.read_text(encoding="utf-8"))["records"]))
        return fake_rag(llm)(question)

    records = run_questions(QUESTIONS, watching, llm, out, {"system": "fake"})
    assert [r["id"] for r in records] == ["q1", "q2", "q3"] and saved_sizes == [1, 2]
    assert json.loads(out.read_text(encoding="utf-8"))["run"] == {"system": "fake"}

    calls = []
    resumed = run_questions(QUESTIONS, lambda q: calls.append(q) or fake_rag(llm)(q), llm, out,
                            {"system": "fake"}, [r for r in records if not r["error"]])
    assert calls == ["Question 2?"]  # only the failed question is asked again
    assert [r["id"] for r in resumed] == ["q1", "q2", "q3"]


def test_an_existing_run_file_is_never_overwritten_without_resume(tmp_path):
    out = tmp_path / "run.json"
    out.write_text("{}", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.run_system", "--system", "llm_only", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 1 and "already exists" in result.stderr
    assert out.read_text(encoding="utf-8") == "{}"
