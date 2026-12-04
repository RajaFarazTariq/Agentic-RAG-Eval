"""Tests for src/judge.py, with a fake model in place of the judge."""

import pytest

from src.judge import CORRECTNESS, ERROR, FAITHFULNESS, Judge, parse_reply
from src.llm import LLMError, LLMResponse
from src.prompts import REFUSAL
from src.search_result import SearchResult

PASSAGES = [SearchResult("a", "Probation applies below a CGPA of 2.00.", 0.0,
                         {"doc_name": "nust_handbook", "page": 23})]


class FakeClient:
    """Replies with the given texts in order and records every conversation it gets."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, prompt_tokens=100, completion_tokens=20, seconds=0.1)


# reading the judge's reply ---------------------------------------------------------------

def test_reply_json_is_read_even_inside_other_text():
    text = 'Here:\n```json\n{"reason": "Matches.", "verdict": " Correct "}\n```'
    assert parse_reply(text, CORRECTNESS) == {"reason": "Matches.", "verdict": "correct"}


@pytest.mark.parametrize("text", ["no json here", '{"verdict": "maybe"}', "[1, 2]",
                                  '{"verdict": "correct"', '{"reason": "x"}'])
def test_unusable_replies_are_rejected(text):
    with pytest.raises(ValueError):
        parse_reply(text, CORRECTNESS)


# rules: no judge needed ------------------------------------------------------------------

def test_refusing_an_unanswerable_question_is_correct_without_asking_the_judge():
    client = FakeClient()
    grades = Judge(client).grade("Q?", "Not in the documents.", False, REFUSAL, PASSAGES)
    assert (grades.correctness.verdict, grades.correctness.by) == ("correct", "rule")
    assert grades.faithfulness is None and client.calls == []


def test_answering_an_unanswerable_question_is_incorrect_and_still_checked_for_support():
    client = FakeClient('{"unsupported_claims": ["IELTS 6.5"], "verdict": "unsupported"}')
    grades = Judge(client).grade("IELTS?", "Not in the documents.", False,
                                 "NUST needs IELTS 6.5 [nust_handbook, p. 23].", PASSAGES)
    assert (grades.correctness.verdict, grades.correctness.by) == ("incorrect", "rule")
    assert grades.faithfulness.verdict == "unsupported"
    assert grades.faithfulness.claims == ("IELTS 6.5",)
    assert len(client.calls) == 1


@pytest.mark.parametrize("answer", [REFUSAL, f"CGPA 2.00 [1]. {REFUSAL}", "   "])
def test_a_refusal_or_no_answer_to_an_answerable_question_is_incorrect(answer):
    client = FakeClient()
    grades = Judge(client).grade("Q?", "Below 2.00.", True, answer, PASSAGES)
    assert (grades.correctness.verdict, grades.correctness.by) == ("incorrect", "rule")
    assert grades.faithfulness is None and client.calls == []


# asking the judge ------------------------------------------------------------------------

def test_an_answer_is_graded_for_correctness_and_support():
    client = FakeClient('{"reason": "Same limit.", "verdict": "correct"}',
                        '{"unsupported_claims": [], "verdict": "supported"}')
    grades = Judge(client).grade("Below what CGPA?", "Below 2.00.", True,
                                 "Below 2.00 [nust_handbook, p. 23].", PASSAGES)

    assert grades.correctness.verdict == "correct" and grades.correctness.by == "judge"
    assert grades.correctness.reason == "Same limit."
    assert grades.faithfulness.verdict == "supported" and grades.faithfulness.claims == ()
    correctness_call, faithfulness_call = client.calls
    assert "REFERENCE: Below 2.00." in correctness_call[1]["content"]
    assert faithfulness_call[1]["content"].startswith("QUESTION: Below what CGPA?")
    assert "[1] Source: nust_handbook, page 23" in faithfulness_call[1]["content"]
    assert "Below 2.00 [nust_handbook, p. 23]." in faithfulness_call[1]["content"]


def test_without_passages_only_correctness_is_judged():
    client = FakeClient('{"reason": "Wrong number.", "verdict": "incorrect"}')
    grades = Judge(client).grade("Q?", "Below 2.00.", True, "Below 2.50.", passages=None)
    assert grades.correctness.verdict == "incorrect" and grades.faithfulness is None


def test_an_unusable_reply_is_asked_again_and_its_tokens_counted():
    client = FakeClient("I think it is fine.", '{"reason": "Ok.", "verdict": "partial"}')
    grade = Judge(client).ask([{"role": "user", "content": "x"}], CORRECTNESS)
    assert grade.verdict == "partial"
    assert (grade.prompt_tokens, grade.completion_tokens) == (200, 40)


def test_two_unusable_replies_give_an_error_grade():
    client = FakeClient("no", '{"verdict": "great"}')
    grade = Judge(client).ask([{"role": "user", "content": "x"}], FAITHFULNESS)
    assert grade.verdict == ERROR and "great" in grade.reason


def test_a_server_error_gives_an_error_grade_instead_of_stopping_the_run():
    client = FakeClient(LLMError("The model server returned an error: 500"))
    grade = Judge(client).ask([{"role": "user", "content": "x"}], CORRECTNESS)
    assert grade.verdict == ERROR and "500" in grade.reason


def test_attempts_must_be_at_least_one():
    with pytest.raises(ValueError):
        Judge(FakeClient(), attempts=0)
