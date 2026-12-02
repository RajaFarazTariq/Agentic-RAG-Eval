"""Demo: a small LangGraph with a conditional edge and a capped retry loop.

It has the same shape as the agentic RAG graph (retrieve -> decide -> answer,
search again, or refuse), but uses simple stand-in steps instead of models,
so it runs instantly and every path can be tested:
    python -m scripts.demo_graph
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.prompts import REFUSAL

MAX_RETRIEVALS = 2  # the cap that stops the retry loop from running forever

# A tiny made-up knowledge base: topic word -> document text.
DOCUMENTS = {
    "tuition": "The tuition cost for the master's program is PKR 150,000 per semester.",
    "attendance": "Students must attend at least 75% of classes to sit the final exam.",
    "plagiarism": "Copying another person's work without credit is plagiarism.",
}
# How the rewrite step rephrases words the knowledge base doesn't use.
SYNONYMS = {"fee": "tuition", "fees": "tuition", "classes": "attendance", "copying": "plagiarism"}


class GraphState(TypedDict):
    """Everything the steps share. Each node returns only the fields it changes."""

    question: str  # the user's question, never changed
    query: str  # what we search with; the rewrite step may change it
    documents: list[str]  # documents found by the last search
    answer: str
    retrieval_attempts: int
    steps: Annotated[list[str], operator.add]  # nodes append their name instead of replacing


def words(text: str) -> list[str]:
    """Lower-case words without punctuation."""
    return [word.strip("?.,!'\"").lower() for word in text.split()]


def retrieve(state: GraphState) -> dict:
    """Find documents whose topic word appears in the query."""
    found = [DOCUMENTS[word] for word in words(state["query"]) if word in DOCUMENTS]
    return {
        "documents": found,
        "retrieval_attempts": state["retrieval_attempts"] + 1,
        "steps": ["retrieve"],
    }


def rewrite_query(state: GraphState) -> dict:
    """Rephrase the query with words the knowledge base knows (a model does this later)."""
    new_query = " ".join(SYNONYMS.get(word, word) for word in words(state["query"]))
    return {"query": new_query, "steps": ["rewrite_query"]}


def generate(state: GraphState) -> dict:
    """Answer from the documents found (a model writes the answer later)."""
    return {"answer": " ".join(state["documents"]), "steps": ["generate"]}


def refuse(state: GraphState) -> dict:
    """Give up honestly when nothing relevant was found."""
    return {"answer": REFUSAL, "steps": ["refuse"]}


def route_after_retrieval(state: GraphState) -> Literal["generate", "rewrite_query", "refuse"]:
    """The conditional edge: pick the next step by looking at the state."""
    if state["documents"]:
        return "generate"
    if state["retrieval_attempts"] < MAX_RETRIEVALS:
        return "rewrite_query"
    return "refuse"


def build_graph():
    """Wire the nodes and edges together and compile the graph."""
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)
    graph.add_node("refuse", refuse)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve", route_after_retrieval, ["generate", "rewrite_query", "refuse"]
    )
    graph.add_edge("rewrite_query", "retrieve")  # the loop back
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()


def ask(question: str) -> GraphState:
    """Run one question through the graph and return the final state."""
    start: GraphState = {
        "question": question,
        "query": question,
        "documents": [],
        "answer": "",
        "retrieval_attempts": 0,
        "steps": [],
    }
    return build_graph().invoke(start)


def main() -> None:
    for question in [
        "What is the tuition cost?",  # found straight away
        "What is the MS fee?",  # found after rewriting 'fee' -> 'tuition'
        "What is the hostel rent?",  # never found: refused after the retry cap
    ]:
        result = ask(question)
        print(f"Q: {question}")
        print(f"   path:   {' -> '.join(result['steps'])}")
        print(f"   query:  {result['query']}")
        print(f"   answer: {result['answer']}\n")


if __name__ == "__main__":
    main()
