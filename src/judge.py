"""Grade answers with a judge model: is an answer correct, and is it backed by its passages?

Clear-cut cases are decided by rules, without asking the judge:
- unanswerable question: refusing is correct, anything else is incorrect;
- answerable question: a refusal (or no answer at all) is incorrect.
Everything else goes to the judge, a stronger model from another family (see the
`judge` section of the config), which replies in JSON. A refusal makes no claims,
so its faithfulness is not checked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.evaluate import is_refusal
from src.llm import LLMClient, LLMError
from src.prompts import correctness_messages, faithfulness_messages

if TYPE_CHECKING:  # only for type hints
    from src.search_result import SearchResult

CORRECTNESS = ("correct", "partial", "incorrect")
FAITHFULNESS = ("supported", "unsupported")
ERROR = "error"  # the judge could not be reached or gave no usable reply


@dataclass(frozen=True)
class Grade:
    """One verdict, who gave it ("judge" or "rule") and why."""

    verdict: str  # one of CORRECTNESS or FAITHFULNESS, or ERROR
    by: str
    reason: str = ""  # the judge's sentence, the rule applied, or what went wrong
    claims: tuple[str, ...] = ()  # claims the judge found unsupported (faithfulness only)
    prompt_tokens: int = 0  # judge tokens spent, including a retry after an unusable reply
    completion_tokens: int = 0


@dataclass(frozen=True)
class AnswerGrades:
    correctness: Grade
    faithfulness: Grade | None  # None: nothing to check (a refusal, or no passages shown)


def parse_reply(text: str, labels: tuple[str, ...]) -> dict[str, Any]:
    """Read the judge's JSON reply and check its verdict. Raises ValueError if unusable.

    The JSON object may be wrapped in other text, such as a Markdown code block.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start : end + 1])  # a JSONDecodeError is a ValueError
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in labels:
        raise ValueError(f"unknown verdict {data.get('verdict')!r}")
    return {**data, "verdict": verdict}


class Judge:
    """Asks the judge model for verdicts, applying the rules above first."""

    def __init__(self, client: LLMClient, attempts: int = 2) -> None:
        """`attempts`: how often to ask when the reply is not usable JSON."""
        if attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {attempts}.")
        self.client = client
        self.attempts = attempts

    @classmethod
    def from_config(cls, settings: dict[str, Any]) -> Judge:
        """Build a judge from the `judge` section of the config."""
        return cls(LLMClient.from_config(settings))

    def ask(self, messages: list[dict[str, str]], labels: tuple[str, ...]) -> Grade:
        """Ask the judge once (twice if the first reply is unusable) and read its verdict."""
        prompt_tokens = completion_tokens = 0
        problem = ""
        for _ in range(self.attempts):
            try:
                reply = self.client.chat(messages)
            except LLMError as err:
                return Grade(ERROR, "judge", str(err), (), prompt_tokens, completion_tokens)
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            try:
                data = parse_reply(reply.text, labels)
            except ValueError as err:
                problem = f"unusable reply ({err}): {reply.text[:200]}"
                continue
            claims = data.get("unsupported_claims") or []
            if not isinstance(claims, list):
                claims = [claims]
            return Grade(data["verdict"], "judge", str(data.get("reason", "")),
                         tuple(str(claim) for claim in claims), prompt_tokens, completion_tokens)
        return Grade(ERROR, "judge", problem, (), prompt_tokens, completion_tokens)

    def grade(
        self,
        question: str,
        reference: str,
        answerable: bool,
        answer: str,
        passages: list[SearchResult] | None = None,
    ) -> AnswerGrades:
        """Grade one answer. `passages` are the ones the system showed its model, if any."""
        refused = is_refusal(answer)
        if not answerable:
            correctness = (Grade("correct", "rule", "unanswerable, and the system refused")
                           if refused else
                           Grade("incorrect", "rule", "unanswerable, but the system answered"))
        elif not answer.strip():
            correctness = Grade("incorrect", "rule", "no answer")
        elif refused:
            correctness = Grade("incorrect", "rule", "the answer contains the refusal sentence")
        else:
            correctness = self.ask(correctness_messages(question, reference, answer), CORRECTNESS)

        faithfulness = None
        if passages and answer.strip() and not refused:
            faithfulness = self.ask(faithfulness_messages(question, answer, passages), FAITHFULNESS)
        return AnswerGrades(correctness, faithfulness)
