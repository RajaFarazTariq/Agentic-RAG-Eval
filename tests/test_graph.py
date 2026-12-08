"""Tests for src/graph.py, with fake search, reranker and model (fast, no models)."""

import json

import pytest

from src.graph import AgenticRAG, GraphSettings, clean_query, parse_grading
from src.llm import CallCounter, LLMError, LLMResponse
from src.prompts import GRADE_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT, REFUSAL, REWRITE_SYSTEM_PROMPT
from src.search_result import SearchResult


def passage(id_, text, doc, page):
    return SearchResult(id=id_, text=text, score=0.5, metadata={"doc_name": doc, "page": page})


NUST = passage("nust", "NUST requires a minimum CGPA of 3.00 for a master's degree.", "nust_pg", 15)
LIBRARY = passage("lib", "The library opens at 8 am.", "nust_ug", 40)
MERIT = passage("merit", "Merit is set by the admission test and past academic record.", "fast_ug", 14)
FAST_MS = passage("fastms", "An MS student needs a CGPA of 2.50 to graduate.", "fast_ms", 14)
QUESTION = "What CGPA does a FAST-NUCES MS student need to graduate, and what does NUST require?"


def grading(relevant, complete, missing=""):
    return json.dumps({"reason": "x", "relevant": relevant, "complete": complete, "missing": missing})


class FakeStore:
    """Returns fixed results for each query (the default list for any other) and records searches."""

    def __init__(self, results, by_query=None):
        self.results, self.by_query, self.searches = results, by_query or {}, []

    def search(self, query, top_k):
        self.searches.append((query, top_k))
        return self.by_query.get(query, self.results)[:top_k]


class FakeReranker:
    """Keeps the first top_n results, as if they scored best; records its calls."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, results, top_n):
        self.calls.append((query, [r.id for r in results], top_n))
        return results[:top_n]


class ScriptedModel:
    """Replies to grading, rewriting and answering prompts from separate queues."""

    PROMPTS = {GRADE_SYSTEM_PROMPT: "grade", REWRITE_SYSTEM_PROMPT: "rewrite", RAG_SYSTEM_PROMPT: "answer"}

    def __init__(self, grade=(), rewrite=(), answer=()):
        self.replies = {"grade": list(grade), "rewrite": list(rewrite), "answer": list(answer)}
        self.calls = []  # (kind, messages, response_format)

    def chat(self, messages, response_format=None):
        kind = self.PROMPTS[messages[0]["content"]]
        self.calls.append((kind, messages, response_format))
        reply = self.replies[kind].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, prompt_tokens=100, completion_tokens=10, seconds=0.1)


def run(model, store, reranker=None, question=QUESTION, **settings):
    llm = CallCounter(model)
    answer = AgenticRAG(store, llm, reranker, GraphSettings(**settings))(question)
    return answer, llm


def steps(answer):
    return [step["step"] for step in answer.trace]


# The paths through the graph --------------------------------------------------------------

def test_enough_passages_are_answered_after_one_grading():
    model = ScriptedModel(grade=[grading([1], True)], answer=["NUST requires 3.00 [1]."])
    store, reranker = FakeStore([NUST, LIBRARY, MERIT, FAST_MS]), FakeReranker()
    answer, llm = run(model, store, reranker)

    assert steps(answer) == ["retrieve", "rerank", "grade_documents", "generate"]
    assert store.searches == [(QUESTION, 20)] and reranker.calls[0][2] == 3
    assert answer.sources == [NUST] and answer.text == "NUST requires 3.00 [nust_pg, p. 15]."
    assert answer.citations == [("nust_pg", 15)] and llm.calls == 2
    _, grade_prompt, form = model.calls[0]
    assert form["type"] == "json_schema" and "[3] Source: fast_ug, page 14" in grade_prompt[1]["content"]
    assert "library" not in model.calls[1][1][1]["content"]  # only the relevant passage is shown


def test_a_missing_part_is_searched_for_and_added_to_what_was_kept():
    query = "FAST-NUCES MS minimum CGPA to graduate"
    model = ScriptedModel(
        grade=[grading([1], False, "the FAST-NUCES MS graduation CGPA"), grading([1, 2], True)],
        rewrite=[f'Query: "{query}"'],
        answer=["FAST-NUCES needs 2.50 [2] and NUST 3.00 [1]."])
    store = FakeStore([NUST, LIBRARY, MERIT], by_query={query: [NUST, FAST_MS, LIBRARY]})
    answer, llm = run(model, store, FakeReranker())

    assert steps(answer) == ["retrieve", "rerank", "grade_documents", "rewrite_query", "retrieve",
                             "rerank", "grade_documents", "generate"]
    assert store.searches[1] == (query, 21)  # one extra, because the kept passage is skipped
    assert "MISSING: the FAST-NUCES MS graduation CGPA" in model.calls[1][1][1]["content"]
    second_grading = model.calls[2][1][1]["content"]
    assert "[1] Source: nust_pg" in second_grading and "[2] Source: fast_ms" in second_grading
    assert answer.sources == [NUST, FAST_MS]
    assert answer.text == "FAST-NUCES needs 2.50 [fast_ms, p. 14] and NUST 3.00 [nust_pg, p. 15]."
    assert llm.calls == 4 and answer.trace[3]["query"] == query


def test_nothing_relevant_after_every_search_is_refused_without_writing_an_answer():
    model = ScriptedModel(grade=[grading([], False, "everything"), grading([], False)],
                          rewrite=["NUST bus fee per semester"])
    answer, llm = run(model, FakeStore([LIBRARY, MERIT]), FakeReranker())
    assert steps(answer)[-1] == "refuse" and answer.text == REFUSAL
    assert answer.llm is None and answer.sources == [] and llm.calls == 3


def test_relevant_but_not_enough_after_the_last_search_is_answered_from_what_was_found():
    model = ScriptedModel(grade=[grading([1], False, "the NUST rule"), grading([1], False, "the NUST rule")],
                          rewrite=["NUST master's minimum CGPA"], answer=["FAST-NUCES needs 2.50 [1]."])
    answer, llm = run(model, FakeStore([FAST_MS, LIBRARY]), FakeReranker())
    assert steps(answer)[-2:] == ["grade_documents", "generate"]
    assert answer.sources == [FAST_MS] and llm.calls == 4


def test_the_search_count_is_capped():
    model = ScriptedModel(grade=[grading([], False)] * 3, rewrite=["a", "b"])
    answer, _ = run(model, FakeStore([LIBRARY]), max_retrievals=3)
    assert steps(answer).count("retrieve") == 3 and steps(answer)[-1] == "refuse"


# When a reply is unusable -------------------------------------------------------------------

def test_an_unusable_grading_reply_is_asked_again_then_every_passage_is_kept():
    model = ScriptedModel(grade=["I think passage 1.", '{"relevant": "all"}'], answer=["An answer [1]."])
    answer, llm = run(model, FakeStore([NUST, LIBRARY, MERIT]), FakeReranker())
    assert answer.sources == [NUST, LIBRARY, MERIT] and llm.calls == 3
    assert "unusable grading reply" in answer.trace[2]["fallback"]


def test_a_usable_second_grading_reply_is_used():
    model = ScriptedModel(grade=["no json", grading([2], True)], answer=["A [1]."])
    answer, _ = run(model, FakeStore([NUST, LIBRARY]), FakeReranker())
    assert answer.sources == [LIBRARY] and "fallback" not in answer.trace[2]


def test_an_empty_rewrite_searches_for_the_graders_description():
    model = ScriptedModel(grade=[grading([], False, "NUST bus fee"), grading([], False)], rewrite=["  \n"])
    store = FakeStore([LIBRARY])
    answer, _ = run(model, store)
    assert steps(answer)[2] == "rewrite_query" and "empty rewrite" in answer.trace[2]["fallback"]
    assert store.searches[1][0] == "NUST bus fee"


def test_a_model_error_stops_the_question():
    model = ScriptedModel(grade=[LLMError("The model did not answer within 300 seconds.")])
    with pytest.raises(LLMError, match="300 seconds"):
        run(model, FakeStore([NUST]))


# Switching steps off (for the ablation) ---------------------------------------------------------

def test_without_a_reranker_the_search_returns_top_k_directly():
    model = ScriptedModel(grade=[grading([1], True)], answer=["A [1]."])
    store = FakeStore([NUST, LIBRARY, MERIT, FAST_MS])
    answer, _ = run(model, store)
    assert store.searches == [(QUESTION, 3)] and "rerank" not in steps(answer)


def test_without_grading_the_reranked_passages_are_answered_directly():
    model = ScriptedModel(answer=["A [1]."])
    answer, llm = run(model, FakeStore([NUST, LIBRARY, MERIT, FAST_MS]), FakeReranker(),
                      grade_documents=False, rewrite_query=False)
    assert steps(answer) == ["retrieve", "rerank", "generate"] and llm.calls == 1
    assert answer.sources == [NUST, LIBRARY, MERIT]  # like system 3


def test_without_rewriting_a_partial_answer_is_written_at_once():
    model = ScriptedModel(grade=[grading([1], False, "more")], answer=["A [1]."])
    answer, _ = run(model, FakeStore([NUST, LIBRARY]), rewrite_query=False)
    assert steps(answer) == ["retrieve", "grade_documents", "generate"]


def test_json_schema_can_be_switched_off():
    model = ScriptedModel(grade=[grading([1], True)], answer=["A [1]."])
    run(model, FakeStore([NUST]), json_schema=False)
    assert model.calls[0][2] is None


def test_rewriting_needs_grading_and_limits_are_checked():
    with pytest.raises(ValueError, match="needs grade_documents"):
        GraphSettings(grade_documents=False, rewrite_query=True)
    with pytest.raises(ValueError, match="at least 1"):
        GraphSettings(max_retrievals=0)


def test_settings_come_from_the_config():
    config = {"retrieval": {"top_k": 3, "rerank_candidates": 20},
              "agentic": {"rerank": True, "grade_documents": True, "rewrite_query": False,
                          "max_retrievals": 2, "json_schema": True}}
    settings = GraphSettings.from_config(config)
    assert (settings.top_k, settings.rerank_candidates, settings.rewrite_query) == (3, 20, False)


# Reading the replies -------------------------------------------------------------------------------

def test_a_grading_reply_is_read_defensively():
    text = 'Sure:\n```json\n{"relevant": ["2", 1, 2, 9], "complete": "true", "missing": null}\n```'
    assert parse_grading(text, 3) == parse_grading('{"relevant": [1, 2], "complete": true}', 3)
    result = parse_grading(text, 3)
    assert (result.relevant, result.complete, result.missing) == ([1, 2], True, "")
    assert parse_grading('{"relevant": [], "complete": true}', 3).complete is False  # nothing kept


@pytest.mark.parametrize("text", ["no json", '{"relevant": 1, "complete": true}',
                                  '{"relevant": ["two"], "complete": true}',
                                  '{"relevant": [true], "complete": true}', '{"relevant": [1]}',
                                  '{"relevant": [1], "complete": "maybe"}'])
def test_unusable_grading_replies_are_rejected(text):
    with pytest.raises(ValueError):
        parse_grading(text, 3)


@pytest.mark.parametrize("reply, query", [
    ('"FAST-NUCES MS CGPA"', "FAST-NUCES MS CGPA"),
    ("Search query: NUST bus fee\nThis finds the fee.", "NUST bus fee"),
    ("\n  `UET Lahore refund policy`  ", "UET Lahore refund policy"),
    ("", ""),
])
def test_the_query_is_taken_from_the_rewriters_reply(reply, query):
    assert clean_query(reply) == query
