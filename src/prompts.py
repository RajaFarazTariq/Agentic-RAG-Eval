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
# Extra calls the answering model makes about the question, its own search results and its
# answers. Tuned only on the dev set, never on the test set.

ROUTE_SYSTEM_PROMPT = """You decide how a message to an assistant for university and HEC regulations is answered.
- "documents": the message asks about universities, colleges, HEC, degrees, programmes,
  admissions, fees, scholarships, hostels, exams, grades, attendance, students or staff, or any
  other rule or policy of education, even about a university the documents may not cover. When
  in doubt, choose "documents".
- "direct": the message has nothing to do with education, for example a greeting, thanks, small
  talk, general knowledge or arithmetic.
Reply with JSON only, in this form:
{"reason": "<one sentence>", "route": "documents" | "direct"}

Two examples, the first about a made-up university:
MESSAGE: Can a Riverside University student repeat a failed course?
Reply: {"reason": "It asks about a university's rule on failed courses.", "route": "documents"}
MESSAGE: What is the boiling point of water?
Reply: {"reason": "It is general knowledge, not about education.", "route": "direct"}"""

# The form of the routing reply, enforced by the server when it supports structured outputs.
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "route": {"type": "string", "enum": ["documents", "direct"]},
    },
    "required": ["reason", "route"],
    "additionalProperties": False,
}

DIRECT_SYSTEM_PROMPT = """You are an assistant for questions about university and HEC regulations in Pakistan.
This message is not about those regulations. Reply briefly and politely, in at most 2
sentences. Do not state any rule, fee or date of a university or of HEC."""

# Added by the code (not the model) after every direct answer, so the user always learns that
# the reply has no sources, and what the assistant is for.
DIRECT_NOTE = ("This reply is not from the documents. Ask me about university or HEC regulations, "
               "and I will answer from the official documents with page citations.")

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


CHECK_SYSTEM_PROMPT = """You check an answer against the passages it was written from.
You get a QUESTION, numbered PASSAGES, each with its source, and an ANSWER that cites the
passages by number in square brackets. Find every claim in the answer that the passages do not
support:
- a number, limit, date, name or rule that is not in the passages or differs from them;
- a conclusion that does not follow from the passages, for example a wrong comparison or a day
  placed in the wrong period.
Words that only repeat the question are not claims. A comparison or calculation that follows
correctly from the passages is supported. An answer that only says the passages do not contain
the answer makes no claims.
Reply with JSON only, in this form:
{"reason": "<one sentence>", "unsupported_claims": ["<claim>", ...], "supported": true | false}
"supported" is true only when "unsupported_claims" is empty.

Two examples, about a made-up university:
QUESTION: How many classes may a Riverside University student miss, and is any fee refunded on day 10?
PASSAGES: [1] Riverside University: a student may miss up to 10% of classes. The fee is refunded
in full up to the 7th day of classes, and half of it up to the 14th day.
ANSWER: A student may miss up to 10% of classes [1], and half the fee is refunded on day 10 [1].
Reply: {"reason": "Both facts are in passage 1, and day 10 falls in the half-refund period.", "unsupported_claims": [], "supported": true}
ANSWER: A student may miss up to 15% of classes [1], and no fee is refunded on day 10 [1].
Reply: {"reason": "Passage 1 says 10%, and day 10 is within the 14 days of the half refund.", "unsupported_claims": ["a student may miss up to 15% of classes", "no fee is refunded on day 10"], "supported": false}"""

# The form of the check reply, enforced by the server when it supports structured outputs.
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "supported": {"type": "boolean"},
    },
    "required": ["reason", "unsupported_claims", "supported"],
    "additionalProperties": False,
}

# No refusal line here: the answer prompt already has one, and repeated as the last words the
# model read, a small model added it to the end of a right answer (dev set, first try).
REGENERATE_PROMPT = """A check of your answer against the passages found claims that they do not support:
{claims}
{reason}Answer the question again, correcting these claims. Use only facts stated in the
passages and cite each one."""


def route_messages(question: str) -> list[dict[str, str]]:
    """Chat messages asking whether a question is about the documents' subject or off-topic."""
    return [
        {"role": "system", "content": ROUTE_SYSTEM_PROMPT},
        {"role": "user", "content": f"MESSAGE: {question}"},
    ]


def direct_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for a short reply to an off-topic message, without any documents."""
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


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


def check_messages(question: str, results: list[SearchResult], answer: str) -> list[dict[str, str]]:
    """Chat messages asking whether every claim in an answer is backed by its passages.

    `answer` is the model's reply as written, citing the passages by number.
    """
    user = f"QUESTION: {question}\n\nPASSAGES:\n\n{format_context(results)}\n\nANSWER: {answer}"
    return [
        {"role": "system", "content": CHECK_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def regenerate_messages(question: str, results: list[SearchResult], previous: str,
                        unsupported: list[str], reason: str = "") -> list[dict[str, str]]:
    """The answer conversation, continued: the first answer, then the claims to fix and the
    check's reason, so the model learns why they are wrong, not only which they are."""
    claims = "\n".join(f"- {claim}" for claim in unsupported)
    why = f"The check's reason: {reason.strip()}\n" if reason.strip() else ""
    return rag_messages(question, results) + [
        {"role": "assistant", "content": previous},
        {"role": "user", "content": REGENERATE_PROMPT.format(claims=claims, reason=why)},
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
