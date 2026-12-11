"""Tests for src/graph.py, with fake search, reranker and model (fast, no models)."""

import json
import re

import pytest

from src.evaluate import is_refusal
from src.graph import AgenticRAG, GraphSettings, Route, clean_query, parse_check, parse_grading, parse_route
from src.llm import CallCounter, LLMError, LLMResponse
from src.prompts import (CHECK_SCHEMA, CHECK_SYSTEM_PROMPT, DIRECT_NOTE, DIRECT_SYSTEM_PROMPT, GRADE_SCHEMA,
                         GRADE_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT, REFUSAL, REWRITE_SYSTEM_PROMPT,
                         ROUTE_SCHEMA, ROUTE_SYSTEM_PROMPT, regenerate_messages)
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


def checked(*claims, reason="x"):
    return json.dumps({"reason": reason, "unsupported_claims": list(claims), "supported": not claims})


def routed(route):
    return json.dumps({"reason": "x", "route": route})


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
    """Replies to routing, grading, rewriting, answering and checking prompts from separate queues."""

    PROMPTS = {ROUTE_SYSTEM_PROMPT: "route", DIRECT_SYSTEM_PROMPT: "direct", GRADE_SYSTEM_PROMPT: "grade",
               REWRITE_SYSTEM_PROMPT: "rewrite", RAG_SYSTEM_PROMPT: "answer", CHECK_SYSTEM_PROMPT: "check"}

    def __init__(self, route=(), direct=(), grade=(), rewrite=(), answer=(), check=()):
        self.replies = {"route": list(route), "direct": list(direct), "grade": list(grade),
                        "rewrite": list(rewrite), "answer": list(answer), "check": list(check)}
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


# Checking the answer (system 5) -------------------------------------------------------------

def test_a_backed_answer_is_checked_once_and_kept():
    model = ScriptedModel(grade=[grading([1], True)], answer=["NUST requires 3.00 [1]."], check=[checked()])
    answer, llm = run(model, FakeStore([NUST, LIBRARY]), FakeReranker(), check_hallucination=True)

    assert steps(answer) == ["retrieve", "rerank", "grade_documents", "generate", "check_hallucination"]
    assert answer.text == "NUST requires 3.00 [nust_pg, p. 15]." and llm.calls == 3
    _, check_prompt, form = model.calls[2]
    assert form["json_schema"]["name"] == "answer_check"
    assert "[1] Source: nust_pg, page 15" in check_prompt[1]["content"]
    assert "library" not in check_prompt[1]["content"]  # only the passage the answer was written from
    assert check_prompt[1]["content"].endswith("ANSWER: NUST requires 3.00 [1].")  # as the model wrote it
    assert answer.trace[-1] == {"step": "check_hallucination", "supported": True, "unsupported": [],
                                "reason": "x"}


def test_an_unbacked_answer_is_written_again_with_the_claims_to_fix():
    model = ScriptedModel(grade=[grading([1], True)],
                          answer=["NUST requires 2.50 [1].", "NUST requires 3.00 [1]."],
                          check=[checked("NUST requires 2.50", reason="Passage 1 says 3.00."), checked()])
    answer, llm = run(model, FakeStore([NUST]), check_hallucination=True)

    assert steps(answer)[-4:] == ["generate", "check_hallucination", "generate", "check_hallucination"]
    assert answer.text == "NUST requires 3.00 [nust_pg, p. 15]."
    assert answer.llm.text == "NUST requires 3.00 [1]." and answer.sources == [NUST] and llm.calls == 5
    second_try = model.calls[3][1]  # the answer conversation, continued
    assert [m["role"] for m in second_try] == ["system", "user", "assistant", "user"]
    assert second_try[2]["content"] == "NUST requires 2.50 [1]."
    follow_up = second_try[3]["content"]
    assert "- NUST requires 2.50" in follow_up and "The check's reason: Passage 1 says 3.00." in follow_up
    assert REFUSAL not in follow_up  # the answer prompt already has the refusal rule
    assert answer.trace[-2]["attempt"] == 2


def test_the_last_answer_is_kept_even_if_it_fails_the_check_again():
    model = ScriptedModel(grade=[grading([1], True)], answer=["2.50 [1].", "2.75 [1]."],
                          check=[checked("2.50"), checked("2.75")])
    answer, llm = run(model, FakeStore([NUST]), check_hallucination=True)

    assert steps(answer).count("generate") == 2 and steps(answer)[-1] == "check_hallucination"
    assert answer.text == "2.75 [nust_pg, p. 15]." and answer.trace[-1]["supported"] is False
    assert answer.sources == [NUST] and llm.calls == 5


def test_with_one_generation_allowed_a_failed_check_is_only_recorded():
    model = ScriptedModel(grade=[grading([1], True)], answer=["2.50 [1]."], check=[checked("2.50")])
    answer, llm = run(model, FakeStore([NUST]), check_hallucination=True, max_generations=1)
    assert steps(answer)[-2:] == ["generate", "check_hallucination"] and llm.calls == 3


def test_a_refusal_is_not_checked():
    model = ScriptedModel(grade=[grading([1], True)], answer=[REFUSAL])
    answer, llm = run(model, FakeStore([LIBRARY]), check_hallucination=True)
    assert steps(answer)[-1] == "generate" and answer.text == REFUSAL and llm.calls == 2


def test_a_failed_check_that_names_no_claim_passes_on_its_reason():
    failed = json.dumps({"reason": "The 2.50 is not in passage 1.", "unsupported_claims": [],
                         "supported": False})
    model = ScriptedModel(grade=[grading([1], True)], answer=["2.50 [1].", "3.00 [1]."],
                          check=[failed, checked()])
    answer, _ = run(model, FakeStore([NUST]), check_hallucination=True)
    follow_up = model.calls[3][1][3]["content"]
    assert "- a claim that the passages do not state" in follow_up
    assert "The check's reason: The 2.50 is not in passage 1." in follow_up
    assert answer.text == "3.00 [nust_pg, p. 15]."


def test_the_rewrite_request_leaves_out_an_empty_reason():
    follow_up = regenerate_messages(QUESTION, [NUST], "2.50 [1].", ["2.50"], "  ")[-1]["content"]
    assert "reason" not in follow_up and "- 2.50\nAnswer the question again" in follow_up


def test_an_unusable_check_reply_is_asked_again_then_the_answer_is_kept():
    model = ScriptedModel(grade=[grading([1], True)], answer=["3.00 [1]."],
                          check=["It looks fine.", '{"unsupported_claims": [], "supported": "maybe"}'])
    answer, llm = run(model, FakeStore([NUST]), check_hallucination=True)
    assert steps(answer).count("generate") == 1 and llm.calls == 4
    assert answer.trace[-1]["supported"] is True and "unusable check reply" in answer.trace[-1]["fallback"]


def test_the_check_also_works_without_grading():
    model = ScriptedModel(answer=["A [1][2]."], check=[checked()])
    answer, llm = run(model, FakeStore([NUST, LIBRARY, MERIT, FAST_MS]), FakeReranker(),
                      grade_documents=False, rewrite_query=False, check_hallucination=True)
    assert steps(answer) == ["retrieve", "rerank", "generate", "check_hallucination"] and llm.calls == 2
    assert "[3] Source: fast_ug, page 14" in model.calls[1][1][1]["content"]  # the reranked three


def test_without_the_check_the_answer_is_not_checked():
    model = ScriptedModel(grade=[grading([1], True)], answer=["2.50 [1]."])
    answer, llm = run(model, FakeStore([NUST]))  # the default, as in system 4
    assert steps(answer)[-1] == "generate" and llm.calls == 2


# Routing the question (system 5) ------------------------------------------------------------

def test_a_question_about_the_documents_is_routed_to_the_search():
    model = ScriptedModel(route=[routed("documents")], grade=[grading([1], True)],
                          answer=["NUST requires 3.00 [1]."])
    answer, llm = run(model, FakeStore([NUST, LIBRARY]), route_question=True)

    assert steps(answer) == ["route_question", "retrieve", "grade_documents", "generate"]
    assert answer.text == "NUST requires 3.00 [nust_pg, p. 15]." and llm.calls == 3
    _, route_prompt, form = model.calls[0]
    assert form["json_schema"]["name"] == "route" and route_prompt[1]["content"] == f"MESSAGE: {QUESTION}"
    assert answer.trace[0] == {"step": "route_question", "route": "documents", "reason": "x"}


def test_an_off_topic_message_gets_a_direct_reply_without_a_search():
    model = ScriptedModel(route=[routed("direct")], direct=["  Tokyo is the capital of Japan.\n"])
    store = FakeStore([NUST])
    answer, llm = run(model, store, FakeReranker(), question="What is the capital of Japan?",
                      route_question=True, check_hallucination=True)

    assert steps(answer) == ["route_question", "direct_answer"] and store.searches == []  # nor checked
    assert answer.text == f"Tokyo is the capital of Japan.\n\n{DIRECT_NOTE}"
    assert answer.llm.text == "  Tokyo is the capital of Japan.\n"  # the model's reply, as written
    assert (answer.sources, answer.citations, answer.retrieval_seconds) == ([], [], 0)
    _, direct_prompt, form = model.calls[1]
    assert direct_prompt[1]["content"] == "What is the capital of Japan?" and form is None
    assert llm.calls == 2


def test_an_empty_direct_reply_still_says_what_the_assistant_is_for():
    model = ScriptedModel(route=[routed("direct")], direct=[" \n"])
    answer, _ = run(model, FakeStore([NUST]), question="Hi!", route_question=True)
    assert answer.text == DIRECT_NOTE


def test_the_direct_reply_note_is_not_a_refusal():
    # Scoring counts an answer with the refusal sentence as a refusal (src/evaluate.is_refusal).
    assert not is_refusal(DIRECT_NOTE) and not is_refusal(f"Hello!\n\n{DIRECT_NOTE}")


def test_an_unusable_route_reply_is_asked_again_then_the_question_is_searched():
    model = ScriptedModel(route=["It is off-topic.", '{"reason": "x", "route": "web"}'],
                          grade=[grading([1], True)], answer=["A [1]."])
    answer, llm = run(model, FakeStore([NUST]), route_question=True)
    assert steps(answer)[:2] == ["route_question", "retrieve"] and llm.calls == 4
    assert answer.trace[0]["route"] == "documents" and "unusable route reply" in answer.trace[0]["fallback"]


def test_a_usable_second_route_reply_is_used():
    model = ScriptedModel(route=["no json", routed("direct")], direct=["Hello!"])
    answer, _ = run(model, FakeStore([NUST]), question="Hi!", route_question=True)
    assert steps(answer) == ["route_question", "direct_answer"] and "fallback" not in answer.trace[0]


def test_without_routing_every_question_is_searched():
    model = ScriptedModel(grade=[grading([1], True)], answer=["A [1]."])
    answer, _ = run(model, FakeStore([NUST]), question="Hi!")  # the default, as in system 4
    assert steps(answer)[0] == "retrieve" and [kind for kind, _, _ in model.calls] == ["grade", "answer"]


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
    with pytest.raises(ValueError, match="at least 1"):
        GraphSettings(max_generations=0)


def test_settings_come_from_the_config():
    config = {"retrieval": {"top_k": 3, "rerank_candidates": 20},
              "agentic": {"route_question": True, "rerank": True, "grade_documents": True,
                          "rewrite_query": False, "max_retrievals": 2, "check_hallucination": True,
                          "max_generations": 3, "json_schema": True}}
    settings = GraphSettings.from_config(config)
    assert (settings.top_k, settings.rerank_candidates, settings.rewrite_query) == (3, 20, False)
    assert (settings.route_question, settings.check_hallucination, settings.max_generations) == (True, True, 3)
    assert GraphSettings().route_question is False  # off by default, as in system 4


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


def test_the_worked_examples_in_the_prompts_are_valid_replies():
    checks = re.findall(r"Reply: (\{.*\})", CHECK_SYSTEM_PROMPT)
    assert [parse_check(reply).supported for reply in checks] == [True, False]
    assert all(set(json.loads(reply)) == set(CHECK_SCHEMA["required"]) for reply in checks)
    grades = re.findall(r"Reply: (\{.*\})", GRADE_SYSTEM_PROMPT)
    assert [parse_grading(reply, 3).complete for reply in grades] == [True, False]
    assert all(set(json.loads(reply)) == set(GRADE_SCHEMA["required"]) for reply in grades)
    routes = re.findall(r"Reply: (\{.*\})", ROUTE_SYSTEM_PROMPT)
    assert [parse_route(reply).route for reply in routes] == ["documents", "direct"]
    assert all(set(json.loads(reply)) == set(ROUTE_SCHEMA["required"]) for reply in routes)


def test_a_route_reply_is_read_defensively():
    assert parse_route('Sure:\n{"reason": "A greeting.", "route": " Direct "}') == Route("direct", "A greeting.")
    assert parse_route('{"route": "documents"}') == Route("documents", "")


@pytest.mark.parametrize("text", ["no json", '{"reason": "x"}', '{"route": "web"}', '{"route": true}',
                                  '{"route": ["direct"]}'])
def test_unusable_route_replies_are_rejected(text):
    with pytest.raises(ValueError):
        parse_route(text)


def test_a_check_reply_is_read_defensively():
    text = 'Here:\n{"reason": "r", "unsupported_claims": ["  ", "2.50"], "supported": "true"}'
    result = parse_check(text)
    assert (result.supported, result.unsupported) == (False, ["2.50"])  # a listed claim wins
    assert parse_check('{"unsupported_claims": [], "supported": true}').supported is True


@pytest.mark.parametrize("text", ["no json", '{"unsupported_claims": "none", "supported": true}',
                                  '{"unsupported_claims": [1], "supported": false}',
                                  '{"unsupported_claims": []}',
                                  '{"unsupported_claims": [], "supported": "maybe"}'])
def test_unusable_check_replies_are_rejected(text):
    with pytest.raises(ValueError):
        parse_check(text)


@pytest.mark.parametrize("reply, query", [
    ('"FAST-NUCES MS CGPA"', "FAST-NUCES MS CGPA"),
    ("Search query: NUST bus fee\nThis finds the fee.", "NUST bus fee"),
    ("\n  `UET Lahore refund policy`  ", "UET Lahore refund policy"),
    ("", ""),
])
def test_the_query_is_taken_from_the_rewriters_reply(reply, query):
    assert clean_query(reply) == query


def test_the_readmes_diagram_shows_every_step_of_the_graph_and_no_other():
    from xml.etree import ElementTree

    from src.config import PROJECT_ROOT

    labels = {"route_question": "Route", "direct_answer": "Direct reply", "retrieve": "Search",
              "rerank": "Rerank", "grade_documents": "Grade", "rewrite_query": "Rewrite",
              "generate": "Answer", "check_hallucination": "Check", "refuse": "Refuse"}
    system_5 = AgenticRAG(FakeStore([]), CallCounter(ScriptedModel()), FakeReranker(),
                          GraphSettings(route_question=True, check_hallucination=True))
    assert set(system_5.graph.get_graph().nodes) - {"__start__", "__end__"} == set(labels)
    diagram = ElementTree.parse(PROJECT_ROOT / "assets" / "agentic_graph.svg")
    boxes = {text.text for text in diagram.iter("{http://www.w3.org/2000/svg}text") if text.get("class") == "title"}
    assert boxes == set(labels.values()) | {"Question", "Cited answer"}
    assert "](assets/agentic_graph.svg)" in (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
