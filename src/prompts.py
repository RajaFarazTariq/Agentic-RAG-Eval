"""All prompts in one place, so every system is tested with the same wording."""

from __future__ import annotations

from src.search_result import SearchResult

REFUSAL = "I couldn't find this in the documents."

RAG_SYSTEM_PROMPT = f"""You answer questions about university and HEC regulations.
Use ONLY the numbered context passages you are given. Rules:
1. Use only facts stated in the passages. Never use outside knowledge.
2. After each fact, cite the number of its passage in square brackets, e.g. [1] or [2][3].
3. If the passages do not contain the answer, reply with exactly: {REFUSAL}
4. Keep the answer short: at most 4 sentences."""

LLM_ONLY_SYSTEM_PROMPT = """You answer questions about university and HEC regulations in Pakistan.
Keep the answer short: at most 4 sentences."""


def format_context(results: list[SearchResult]) -> str:
    """Number the retrieved passages and name the source of each.

    The model cites the numbers; src/citations.py turns them back into sources.
    """
    blocks = [
        f"[{number}] Source: {hit.metadata['doc_name']}, page {hit.metadata['page']}\n{hit.text}"
        for number, hit in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


def rag_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    """Chat messages for answering from retrieved passages."""
    user = f"Context passages:\n\n{format_context(results)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def llm_only_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for answering without any documents (the no-retrieval baseline)."""
    return [
        {"role": "system", "content": LLM_ONLY_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


# The agentic steps (src/graph.py) ---------------------------------------------------------
# Extra calls the answering model makes about its own search results. Tuned only on the dev
# set, never on the test set.

GRADE_SYSTEM_PROMPT = """You check search results before a question is answered from them.
You get a QUESTION and numbered PASSAGES, each with its source. Decide:
- "relevant": the numbers of the passages that state a fact needed to answer the question. A
  passage is relevant only if it is about the university, organisation and programme that the
  question names.
- "complete": true if the relevant passages together state every fact needed to answer the
  question. The facts may sit in different passages: a comparison or conclusion that follows
  from them does not have to be written anywhere. Passages that disagree are not missing
  information.
- "missing": when "complete" is false, the fact that is still missing, with the university or
  organisation it is about; otherwise "".
Reply with JSON only, in this form:
{"reason": "<one sentence>", "relevant": [<passage numbers>], "complete": true | false, "missing": "<text>"}

Two examples, about made-up universities:
QUESTION: Which allows more absences, Riverside University or Lakeside College?
PASSAGES: [1] Riverside University: a student may miss up to 10% of classes. [2] Lakeside College:
a student may miss up to 15% of classes. [3] Lakeside College: hostel visiting hours.
Reply: {"reason": "Passages 1 and 2 give both limits, so they can be compared.", "relevant": [1, 2], "complete": true, "missing": ""}
QUESTION: the same. PASSAGES: [1] Riverside University: a student may miss up to 10% of classes.
[2] Lakeside College: hostel visiting hours.
Reply: {"reason": "Riverside's limit is given, Lakeside's is not.", "relevant": [1], "complete": false, "missing": "Lakeside College's limit on missed classes"}"""

# The form of the grading reply, enforced by the server when it supports structured outputs.
GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "relevant": {"type": "array", "items": {"type": "integer"}},
        "complete": {"type": "boolean"},
        "missing": {"type": "string"},
    },
    "required": ["reason", "relevant", "complete", "missing"],
    "additionalProperties": False,
}

REWRITE_SYSTEM_PROMPT = """You write search queries for a search engine over university and HEC regulations.
You get a QUESTION and the information still MISSING to answer it. Write one search query of at
most 15 words that looks for the MISSING information only. Name the university, organisation or
policy that the missing information is about, exactly as the MISSING text or the QUESTION writes
it, and never add any other name.
Example, about made-up universities:
QUESTION: Which allows more absences, Riverside University or Lakeside College?
MISSING: Lakeside College's limit on missed classes
Query: Lakeside College limit on missed classes
Reply with the query only."""


def grade_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    """Chat messages asking which passages are relevant and whether they are enough."""
    user = f"QUESTION: {question}\n\nPASSAGES:\n\n{format_context(results)}"
    return [
        {"role": "system", "content": GRADE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def rewrite_messages(question: str, missing: str) -> list[dict[str, str]]:
    """Chat messages asking for a search query that finds the missing information."""
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": f"QUESTION: {question}\n\nMISSING: {missing}"},
    ]


# The judge -------------------------------------------------------------------------------
# A separate, stronger model grades each answer. It replies in JSON, reason first, so it
# explains before it decides.

CORRECTNESS_SYSTEM_PROMPT = """You grade answers to questions about university and HEC regulations.
Compare the ANSWER with the REFERENCE answer, which was written from the source document and is
the truth. Grade only the facts the question asks for, not the style.

Verdicts:
- "correct": the answer gives every fact that the question asks for, matching the reference.
  Different wording, extra correct detail and citations in square brackets are fine.
- "partial": nothing in the answer contradicts the reference, but part of what the question asks
  for is missing.
- "incorrect": the answer contradicts the reference (for example a different number, limit or
  rule), answers a different question, or gives no answer.

Do not use outside knowledge: if the answer disagrees with the reference, the reference is right.
Reply with JSON only, in this form:
{"reason": "<one sentence>", "verdict": "correct" | "partial" | "incorrect"}"""

FAITHFULNESS_SYSTEM_PROMPT = """You check whether an answer is supported by the passages it was given.
The passages are numbered and name their source; the answer cites sources in square brackets.
The question is shown for context only: words in the answer that just repeat the question are
not claims to check.

Verdicts:
- "supported": every factual claim in the answer is stated in the passages or follows directly
  from them.
- "unsupported": at least one claim is not in the passages or contradicts them.

Check the facts only: ignore wording and how citations are written. Do not use outside
knowledge: a claim that is true but not in the passages is unsupported.
Reply with JSON only, in this form:
{"unsupported_claims": ["<claim>", ...], "verdict": "supported" | "unsupported"}"""


def correctness_messages(question: str, reference: str, answer: str) -> list[dict[str, str]]:
    """Chat messages asking the judge whether an answer matches the reference answer."""
    user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER: {answer}"
    return [
        {"role": "system", "content": CORRECTNESS_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def faithfulness_messages(
    question: str, answer: str, results: list[SearchResult]
) -> list[dict[str, str]]:
    """Chat messages asking the judge whether an answer is backed by its passages.

    The question is included so that the answer repeating it (for example its
    "for an engineering programme") is not mistaken for an unsupported claim.
    """
    user = f"QUESTION: {question}\n\nPASSAGES:\n\n{format_context(results)}\n\nANSWER: {answer}"
    return [
        {"role": "system", "content": FAITHFULNESS_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
