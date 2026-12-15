"""Systems 4 and 5: agentic RAG as a LangGraph graph.

    START -> route_question --(off-topic)--> direct_answer -> END
                |
      (about the documents)
                v
             retrieve -> rerank -> grade_documents --(enough)--> generate -> check_hallucination -> END
               ^                        |                           ^                |
               |          (not enough, searches left)               +----------------+
               |                        v                    (a claim not backed, tries left)
               +------------------ rewrite_query

    No searches left: generate from what was found, or refuse (-> END) if nothing was.

- route_question (system 5 only): one model call decides whether the question is about
  university and HEC rules ("documents") or off-topic ("direct"), for example a greeting.
  When in doubt, or if the reply is unusable, the question goes to the documents.
- direct_answer: one model call replies briefly to an off-topic message without searching,
  and a fixed note says that the reply is not from the documents. It is not checked: there
  are no passages to check it against.
- retrieve: search the index (`rerank_candidates` passages with the reranker, else `top_k`).
  A second search skips the passages already kept.
- rerank: the cross-encoder keeps the `top_k` best for the current search query (as system 3).
- grade_documents: one model call reads the kept and the new passages, keeps the relevant ones,
  and says whether they answer the whole question and, if not, what is missing.
- rewrite_query: one model call writes a search query for the missing part.
- generate: the baselines' answer prompt, from the kept passages (src/baselines.answer_from).
  After a failed check, the same conversation continues with the claims to fix and the
  check's reason.
- check_hallucination (system 5 only): one model call lists the answer's claims that its
  passages do not back. If there are any, generate writes the answer again (at most
  `max_generations` answers). The last answer is kept even if it still fails the check: the
  checker is the same model and can be wrong. A refusal is not checked.
- refuse: the refusal sentence, without a model call.

When the passages are still not enough after the last search but some are relevant, the graph
answers from them: the answer prompt itself tells the model to refuse if they don't contain the
answer. Each step can be switched off in the `agentic` section of the config (for the ablation).
System 4 (graded_rag) is this graph without route_question and check_hallucination; system 5
(agentic_rag) has both.
"""

from __future__ import annotations

import operator
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.baselines import Answer, answer_from
from src.citations import extract_citations
from src.evaluate import is_refusal
from src.llm import CallCounter, LLMResponse, json_object, json_schema_format
from src.prompts import (CHECK_SCHEMA, DIRECT_NOTE, GRADE_SCHEMA, REFUSAL, ROUTE_SCHEMA,
                         check_messages, direct_messages, grade_messages, regenerate_messages,
                         rewrite_messages, route_messages)
from src.search_result import SearchResult

if TYPE_CHECKING:  # only for type hints: keeps the search libraries out of this import
    from src.reranker import Reranker
    from src.vector_store import VectorStore

NOTHING_RELEVANT = "everything: none of the passages found so far is relevant"
MAX_QUERY_WORDS = 40  # a longer "query" is the model talking, not a search
NO_CLAIM_NAMED = "a claim that the passages do not state"  # when the check names none
ROUTES = ("documents", "direct")  # the router's choices: search, or answer an off-topic message


@dataclass(frozen=True)
class GraphSettings:
    """Which steps the graph has, and their limits (the `agentic` and `retrieval` config)."""

    top_k: int = 3  # passages per search that reach the grader (and the answer)
    rerank_candidates: int = 20  # passages a search returns for the reranker to re-order
    route_question: bool = False  # system 5: answer off-topic messages without searching
    grade_documents: bool = True
    rewrite_query: bool = True
    max_retrievals: int = 2  # searches per question, the first one included
    check_hallucination: bool = False  # system 5: check the answer against its passages
    max_generations: int = 2  # answers per question, the first one included
    json_schema: bool = True  # ask the server to enforce the form of the JSON replies
    json_attempts: int = 2  # how often to ask when a routing, grading or check reply is unusable

    def __post_init__(self) -> None:
        if self.rewrite_query and not self.grade_documents:
            raise ValueError("rewrite_query needs grade_documents: the grader decides when to search again.")
        if min(self.max_retrievals, self.max_generations, self.json_attempts, self.top_k) < 1:
            raise ValueError("max_retrievals, max_generations, json_attempts and top_k must be at least 1.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GraphSettings:
        """The graph's settings from the `agentic` and `retrieval` sections of the config."""
        agentic, retrieval = config["agentic"], config["retrieval"]
        return cls(top_k=retrieval["top_k"], rerank_candidates=retrieval["rerank_candidates"],
                   route_question=agentic["route_question"],
                   grade_documents=agentic["grade_documents"], rewrite_query=agentic["rewrite_query"],
                   max_retrievals=agentic["max_retrievals"],
                   check_hallucination=agentic["check_hallucination"],
                   max_generations=agentic["max_generations"], json_schema=agentic["json_schema"])


@dataclass(frozen=True)
class Route:
    """The router's decision about a question."""

    route: str  # "documents" (search them) or "direct" (an off-topic message)
    reason: str


@dataclass(frozen=True)
class Grading:
    """The grader's decision about a list of passages."""

    relevant: list[int]  # passage numbers, from 1
    complete: bool  # do the relevant passages answer the whole question?
    missing: str  # what is still missing, if not complete
    reason: str


@dataclass(frozen=True)
class Check:
    """The answer check's decision."""

    supported: bool  # is every claim of the answer backed by its passages?
    unsupported: list[str]  # the claims that are not
    reason: str


def as_bool(value: Any, name: str) -> bool:
    """A JSON true/false, also when written as the string "true" or "false"."""
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' is not true or false: {value!r}")
    return value


def parse_route(text: str) -> Route:
    """Read and check the router's JSON reply. Raises ValueError if it is unusable."""
    data = json_object(text)
    route = data.get("route")
    if not isinstance(route, str) or route.strip().lower() not in ROUTES:
        raise ValueError(f"'route' is not one of {ROUTES}: {route!r}")
    return Route(route=route.strip().lower(), reason=str(data.get("reason") or ""))


def parse_grading(text: str, passages: int) -> Grading:
    """Read and check the grader's JSON reply. Raises ValueError if it is unusable.

    Passage numbers outside 1..`passages` are dropped. Nothing relevant is never complete.
    """
    data = json_object(text)
    relevant = data.get("relevant")
    if not isinstance(relevant, list):
        raise ValueError(f"'relevant' is not a list: {relevant!r}")
    numbers: list[int] = []
    for item in relevant:
        if isinstance(item, bool) or not str(item).strip().isdigit():
            raise ValueError(f"'relevant' holds {item!r}, not a passage number")
        number = int(str(item).strip())
        if 1 <= number <= passages and number not in numbers:
            numbers.append(number)
    complete = as_bool(data.get("complete"), "complete")
    return Grading(relevant=sorted(numbers), complete=complete and bool(numbers),
                   missing=str(data.get("missing") or "").strip(), reason=str(data.get("reason") or ""))


def parse_check(text: str) -> Check:
    """Read and check the answer check's JSON reply. Raises ValueError if it is unusable.

    A claim listed as unsupported outweighs "supported": true.
    """
    data = json_object(text)
    claims = data.get("unsupported_claims")
    if not isinstance(claims, list) or not all(isinstance(claim, str) for claim in claims):
        raise ValueError(f"'unsupported_claims' is not a list of claims: {claims!r}")
    claims = [claim.strip() for claim in claims if claim.strip()]
    supported = as_bool(data.get("supported"), "supported")
    return Check(supported=supported and not claims, unsupported=claims,
                 reason=str(data.get("reason") or ""))


def clean_query(text: str) -> str:
    """The search query in the rewriter's reply: its first line, without quotes or a label."""
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    line = re.sub(r"^(search\s+)?query\s*:\s*", "", line, flags=re.IGNORECASE)
    line = line.strip().strip("`\"'").strip()
    words = line.split()
    return " ".join(words[:MAX_QUERY_WORDS])


def where(results: list[SearchResult]) -> list[list[Any]]:
    """[document, page] of each passage, for the trace."""
    return [[hit.metadata["doc_name"], hit.metadata["page"]] for hit in results]


class RAGState(TypedDict):
    """Everything the steps share. Each step returns only the fields it changes."""

    question: str  # the user's question, never changed
    route: str  # the router: "documents" or "direct"
    query: str  # what the next search uses; rewrite_query changes it
    candidates: list[SearchResult]  # the latest search's passages, not graded yet
    documents: list[SearchResult]  # passages kept so far (graded relevant)
    complete: bool  # the grader: do the documents answer the whole question?
    missing: str  # the grader: what is still missing
    retrieval_attempts: int
    retrieval_seconds: float
    answer: str
    reply: LLMResponse | None  # the answer's model reply (None when refused)
    generation_attempts: int
    supported: bool  # the check: is every claim of the answer backed by its passages?
    unsupported: list[str]  # the check: the claims to fix in the next answer
    check_reason: str  # the check: why, passed on with the claims
    trace: Annotated[list[dict[str, Any]], operator.add]  # steps append instead of replacing


class AgenticRAG:
    """The graph as a function question -> Answer, like the baselines."""

    def __init__(self, store: VectorStore, llm: CallCounter, reranker: Reranker | None = None,
                 settings: GraphSettings | None = None) -> None:
        self.store = store
        self.llm = llm
        self.reranker = reranker
        self.settings = settings or GraphSettings()
        self.graph = self.build()

    def build(self):
        """Wire the steps that are switched on, and compile the graph."""
        graph = StateGraph(RAGState)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("generate", self.generate)
        if self.settings.route_question:
            graph.add_node("route_question", self.route_question)
            graph.add_node("direct_answer", self.direct_answer)
            graph.add_edge(START, "route_question")
            graph.add_conditional_edges("route_question", self.after_routing, ["retrieve", "direct_answer"])
            graph.add_edge("direct_answer", END)
        else:
            graph.add_edge(START, "retrieve")
        if self.settings.check_hallucination:
            graph.add_node("check_hallucination", self.check_hallucination)
            graph.add_conditional_edges("generate", self.after_generating, ["check_hallucination", END])
            # The loop back, capped by max_generations.
            graph.add_conditional_edges("check_hallucination", self.after_checking, ["generate", END])
        else:
            graph.add_edge("generate", END)
        last = "retrieve"
        if self.reranker is not None:
            graph.add_node("rerank", self.rerank)
            graph.add_edge("retrieve", "rerank")
            last = "rerank"
        if not self.settings.grade_documents:
            graph.add_edge(last, "generate")
            return graph.compile()

        graph.add_node("grade_documents", self.grade_documents)
        graph.add_node("refuse", self.refuse)
        graph.add_edge(last, "grade_documents")
        graph.add_edge("refuse", END)
        targets = ["generate", "refuse"]
        if self.settings.rewrite_query:
            graph.add_node("rewrite_query", self.rewrite_query)
            graph.add_edge("rewrite_query", "retrieve")  # the loop back, capped by max_retrievals
            targets.append("rewrite_query")
        graph.add_conditional_edges("grade_documents", self.after_grading, targets)
        return graph.compile()

    def __call__(self, question: str) -> Answer:
        """Run one question through the graph."""
        start: RAGState = {"question": question, "route": "documents", "query": question,
                           "candidates": [], "documents": [], "complete": False, "missing": "",
                           "retrieval_attempts": 0,
                           "retrieval_seconds": 0.0, "answer": "", "reply": None,
                           "generation_attempts": 0, "supported": True, "unsupported": [],
                           "check_reason": "", "trace": []}
        state = self.graph.invoke(start)
        return Answer(question=question, text=state["answer"], citations=extract_citations(state["answer"]),
                      sources=self.shown(state) if state["reply"] else [], llm=state["reply"],
                      retrieval_seconds=state["retrieval_seconds"], trace=state["trace"])

    def shown(self, state: RAGState) -> list[SearchResult]:
        """The passages the answer is written from: the kept ones, or the search's without grading."""
        return state["documents"] if self.settings.grade_documents else state["candidates"]

    # The steps ------------------------------------------------------------------------------

    def route_question(self, state: RAGState) -> dict[str, Any]:
        """Decide whether to search the documents or answer an off-topic message directly."""
        route, problem = self.route(state["question"])
        step = {"step": "route_question", "route": route.route, "reason": route.reason}
        if problem:
            step["fallback"] = problem
        return {"route": route.route, "trace": [step]}

    def route(self, question: str) -> tuple[Route, str]:
        """Ask the model for the route (again if its reply is unusable).

        If it never gives a usable reply, the question goes to the documents, as in the
        system without routing. The second value says why.
        """
        form = json_schema_format("route", ROUTE_SCHEMA) if self.settings.json_schema else None
        problem = ""
        for _ in range(self.settings.json_attempts):
            reply = self.llm.chat(route_messages(question), response_format=form)
            try:
                return parse_route(reply.text), ""
            except ValueError as err:
                problem = f"unusable route reply ({err}): {reply.text[:200]}"
        return Route("documents", ""), problem

    def after_routing(self, state: RAGState) -> str:
        """The conditional edge after routing: search, or answer directly."""
        return "direct_answer" if state["route"] == "direct" else "retrieve"

    def direct_answer(self, state: RAGState) -> dict[str, Any]:
        """Reply to an off-topic message without the documents, and say so."""
        reply = self.llm.chat(direct_messages(state["question"]))
        text = reply.text.strip()
        answer = f"{text}\n\n{DIRECT_NOTE}" if text else DIRECT_NOTE
        return {"answer": answer, "reply": reply, "trace": [{"step": "direct_answer"}]}

    def retrieve(self, state: RAGState) -> dict[str, Any]:
        """Search with the current query, skipping passages already kept."""
        start = time.perf_counter()
        kept = {doc.id for doc in state["documents"]}
        wanted = self.settings.rerank_candidates if self.reranker else self.settings.top_k
        found = self.store.search(state["query"], wanted + len(kept))
        candidates = [hit for hit in found if hit.id not in kept][:wanted]
        step = {"step": "retrieve", "query": state["query"], "found": len(candidates)}
        if self.reranker is None:
            step["passages"] = where(candidates)
        return {"candidates": candidates, "retrieval_attempts": state["retrieval_attempts"] + 1,
                "retrieval_seconds": state["retrieval_seconds"] + time.perf_counter() - start,
                "trace": [step]}

    def rerank(self, state: RAGState) -> dict[str, Any]:
        """Keep the `top_k` passages the reranker scores best for the current query."""
        start = time.perf_counter()
        best = self.reranker.rerank(state["query"], state["candidates"], self.settings.top_k)
        return {"candidates": best,
                "retrieval_seconds": state["retrieval_seconds"] + time.perf_counter() - start,
                "trace": [{"step": "rerank", "passages": where(best),
                           "search_ranks": [hit.metadata.get("search_rank") for hit in best]}]}

    def grade_documents(self, state: RAGState) -> dict[str, Any]:
        """Keep the relevant passages (old and new) and note whether they are enough."""
        passages = state["documents"] + state["candidates"]
        grading, problem = self.grade(state["question"], passages)
        kept = [passages[number - 1] for number in grading.relevant]
        step = {"step": "grade_documents", "passages": where(passages), "relevant": grading.relevant,
                "complete": grading.complete, "missing": grading.missing, "reason": grading.reason}
        if problem:
            step["fallback"] = problem
        return {"documents": kept, "candidates": [], "complete": grading.complete,
                "missing": grading.missing, "trace": [step]}

    def grade(self, question: str, passages: list[SearchResult]) -> tuple[Grading, str]:
        """Ask the model to grade the passages (again if its reply is unusable).

        If it never gives a usable reply, all passages are kept and taken as enough, so the
        question is answered as by the system without grading. The second value says why.
        """
        if not passages:
            return Grading([], False, NOTHING_RELEVANT, "no passages found"), ""
        form = json_schema_format("grading", GRADE_SCHEMA) if self.settings.json_schema else None
        problem = ""
        for _ in range(self.settings.json_attempts):
            reply = self.llm.chat(grade_messages(question, passages), response_format=form)
            try:
                return parse_grading(reply.text, len(passages)), ""
            except ValueError as err:
                problem = f"unusable grading reply ({err}): {reply.text[:200]}"
        return Grading(list(range(1, len(passages) + 1)), True, "", ""), problem

    def after_grading(self, state: RAGState) -> str:
        """The conditional edge: answer, search again, or refuse."""
        if state["documents"] and state["complete"]:
            return "generate"
        if self.settings.rewrite_query and state["retrieval_attempts"] < self.settings.max_retrievals:
            return "rewrite_query"
        return "generate" if state["documents"] else "refuse"

    def rewrite_query(self, state: RAGState) -> dict[str, Any]:
        """Write a search query for what is still missing."""
        missing = state["missing"] or (NOTHING_RELEVANT if not state["documents"] else
                                       "the rest of what the question asks for")
        reply = self.llm.chat(rewrite_messages(state["question"], missing))
        query = clean_query(reply.text)
        step = {"step": "rewrite_query", "query": query}
        if not query:  # an empty reply: search for the grader's description instead
            query = state["missing"] or state["question"]
            step.update(query=query, fallback=f"empty rewrite reply: {reply.text[:200]!r}")
        return {"query": query, "trace": [step]}

    def generate(self, state: RAGState) -> dict[str, Any]:
        """Answer from the kept passages with the baselines' prompt; after a failed check,
        continue that conversation with the claims to fix."""
        passages = self.shown(state)
        attempt = state["generation_attempts"] + 1
        messages = None
        if attempt > 1:
            messages = regenerate_messages(state["question"], passages, state["reply"].text,
                                           state["unsupported"], state["check_reason"])
        answer = answer_from(state["question"], passages, self.llm, messages=messages)
        return {"answer": answer.text, "reply": answer.llm, "generation_attempts": attempt,
                "trace": [{"step": "generate", "passages": len(passages), "attempt": attempt}]}

    def after_generating(self, state: RAGState) -> str:
        """The conditional edge after an answer: check it, unless it is a refusal."""
        return END if is_refusal(state["answer"]) else "check_hallucination"

    def check_hallucination(self, state: RAGState) -> dict[str, Any]:
        """List the answer's claims that its passages do not back."""
        check, problem = self.check(state["question"], self.shown(state), state["reply"].text)
        step = {"step": "check_hallucination", "supported": check.supported,
                "unsupported": check.unsupported, "reason": check.reason}
        if problem:
            step["fallback"] = problem
        claims = check.unsupported or [NO_CLAIM_NAMED]
        return {"supported": check.supported, "unsupported": [] if check.supported else claims,
                "check_reason": check.reason, "trace": [step]}

    def check(self, question: str, passages: list[SearchResult], answer: str) -> tuple[Check, str]:
        """Ask the model to check the answer (again if its reply is unusable).

        If it never gives a usable reply, the answer is kept as it is, as by the system
        without the check. The second value says why.
        """
        form = json_schema_format("answer_check", CHECK_SCHEMA) if self.settings.json_schema else None
        problem = ""
        for _ in range(self.settings.json_attempts):
            reply = self.llm.chat(check_messages(question, passages, answer), response_format=form)
            try:
                return parse_check(reply.text), ""
            except ValueError as err:
                problem = f"unusable check reply ({err}): {reply.text[:200]}"
        return Check(True, [], ""), problem

    def after_checking(self, state: RAGState) -> str:
        """The conditional edge after the check: done, or write the answer again."""
        if not state["supported"] and state["generation_attempts"] < self.settings.max_generations:
            return "generate"
        return END

    def refuse(self, state: RAGState) -> dict[str, Any]:
        """Nothing relevant was found: refuse without asking the model."""
        return {"answer": REFUSAL, "reply": None, "trace": [{"step": "refuse"}]}
