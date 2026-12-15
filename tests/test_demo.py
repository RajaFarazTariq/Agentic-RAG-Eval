"""Tests for src/demo.py: what the web demo shows."""

import json

from src.config import PROJECT_ROOT
from src.demo import (HTML, SYSTEM_LABELS, Document, baseline_steps, cost_markdown, escape, link_citations,
                      load_official, model_label, official_markdown, passages_markdown, question_choice,
                      read_documents, step_line, steps_markdown)
from src.questions import Question, Source, load_questions
from src.search_result import SearchResult

DOCS = {"fee_policy": Document("HEC Fee Refund Policy", "https://hec.gov.pk/refund.pdf"),
        "no_link": Document("A catalog", "")}
HIT = SearchResult("fee_policy:p6:c0", "8. Fees *are* refunded <in full>.", 0.9,
                   {"doc_name": "fee_policy", "page": 6})
LINK = "[fee\\_policy, p. 6](https://hec.gov.pk/refund.pdf#page=6)"


def test_every_document_has_a_title_and_a_link_to_its_pdf():
    documents = read_documents()
    assert len(documents) == 42
    assert all(document.title and document.url.startswith("https://") for document in documents.values())
    assert documents["hec_undergraduate_education_policy"].url == (
        "https://www.hec.gov.pk/english/services/students/UEP/Documents/UGE-Policy.pdf")
    # Habib's official catalog link now opens a web page, so citations open the archived copy of the PDF
    catalog = documents["habib_university_course_catalog_academic_policies"].url
    assert catalog == ("https://web.archive.org/web/20260323053057id_/"
                       "https://habib.edu.pk/wp-content/uploads/2025/11/HU-Course-Catalog-2025-26.pdf")


def test_text_from_documents_and_models_is_shown_as_written():
    assert escape("8. Fees *are* refunded <in full>.") == "8\\. Fees \\*are\\* refunded \\<in full\\>."
    assert escape("- a  [b]\n_c_ | $5") == "\\- a \\[b\\] \\_c\\_ \\| \\$5"
    assert escape("Section 7.2 of 10.") == "Section 7.2 of 10."


def test_citations_link_to_the_official_pdf_at_that_page():
    text = "Rs 100 is refunded [fee_policy, p. 6][fee_policy, p. 7]. See also [no_link, p. 2] and [other, p. 3]."
    assert link_citations(text, DOCS) == (
        f"Rs 100 is refunded {LINK}[fee\\_policy, p. 7](https://hec.gov.pk/refund.pdf#page=7). "
        "See also \\[no\\_link, p. 2\\] and \\[other, p. 3\\].")


def test_passages_are_numbered_as_the_model_saw_them():
    shown = passages_markdown([HIT], DOCS)
    assert shown == ("**[1]** [HEC Fee Refund Policy, p. 6](https://hec.gov.pk/refund.pdf#page=6)\n\n"
                     "> 8\\. Fees \\*are\\* refunded \\<in full\\>.")
    assert passages_markdown([], DOCS).startswith("No passages")


def official_trace():
    """A real trace of system 5: two searches, and an answer written again after its check."""
    records = json.loads((PROJECT_ROOT / "results/test/qwen3-8b/agentic_rag.json").read_text(encoding="utf-8"))
    return next(record["trace"] for record in records["records"] if record["id"] == "test-079")


def test_every_step_of_the_graph_is_told_in_plain_words():
    documents = read_documents()
    trace = official_trace()
    lines = [step_line(step, documents) for step in trace]
    assert [line.split("**")[1] for line in lines] == [
        "Route", "Search", "Rerank", "Grade", "Rewrite", "Search", "Rerank", "Grade",
        "Answer", "Check", "Answer", "Check"]
    assert lines[10].startswith("**Answer** again, fixing what the check found")
    assert "missing: Habib University's refund policy for security deposit" in lines[3]
    assert lines[4] == "**Rewrite**: the next search looks for “Habib University refund policy for security deposit”."
    assert "(https://" in lines[2] and "#page=" in lines[2]  # the kept passages link to their pages
    assert steps_markdown(lines[:2]).startswith("1. **Route**") and "\n2. **Search**" in steps_markdown(lines[:2])


def test_unusual_steps_are_told_too():
    check = {"step": "check_hallucination", "supported": False, "unsupported": ["Fees are Rs 5"], "reason": ""}
    assert step_line(check, DOCS) == "**Check**: not backed by the passages: “Fees are Rs 5”."
    assert step_line({"step": "generate", "passages": 2, "attempt": 2}, DOCS) == (
        "**Answer** again, fixing what the check found, from 2 passages.")
    route = {"step": "route_question", "route": "documents", "reason": "", "fallback": "unusable"}
    assert step_line(route, DOCS).startswith("**Route**: search the documents.") and "unusable" in step_line(route, DOCS)
    assert step_line({"step": "refuse"}, DOCS).startswith("**Refuse**")
    assert step_line({"step": "retrieve", "query": "fee", "found": 3, "passages": [["fee_policy", 6]]}, DOCS) == (
        f"**Search** for “fee”: 3 passages. The closest: {LINK}.")


def test_systems_without_a_graph_still_show_their_steps():
    assert baseline_steps("vanilla_rag", 3, 20) == ["**Search**: the question finds the 3 closest passages.",
                                                    "**Answer** from them."]
    assert len(baseline_steps("rerank_rag", 3, 20)) == 3


def test_the_cost_line():
    assert cost_markdown("Qwen3-8B", 9.52, 4, 2801, 185) == (
        "Qwen3-8B · 9.5 s · 4 model calls · 2,801 tokens read, 185 written")
    assert "1 model call ·" in cost_markdown("Qwen3-8B", 1, 1, 10, 1)


def test_official_answers_join_verdicts_with_passages_and_skip_unfinished_grading(tmp_path):
    def save(model, system, correctness):
        folder = tmp_path / model
        folder.mkdir(exist_ok=True)
        row = {"id": "q1", "answer": "Rs 100 [fee_policy, p. 6].", "correctness": correctness,
               "correctness_by": "judge", "faithfulness": "supported", "scores": {"refused": False},
               "seconds": 3.0, "llm_calls": 1}
        (folder / f"{system}.graded.json").write_text(json.dumps({"rows": [row]}), encoding="utf-8")
        record = {"id": "q1", "retrieved": [{"doc": "fee_policy", "page": 6, "text": "..."}]}
        (folder / f"{system}.json").write_text(json.dumps({"records": [record]}), encoding="utf-8")

    save("qwen3-8b", "rerank_rag", "correct")
    save("qwen3-8b", "agentic_rag", "error")  # grading stopped: left out
    official = load_official(tmp_path)
    assert list(official["q1"]["Qwen3-8B"]) == ["rerank_rag"]
    assert official["q1"]["Qwen3-8B"]["rerank_rag"]["retrieved"] == [["fee_policy", 6]]


def test_every_official_test_answer_can_be_shown():
    official = load_official(PROJECT_ROOT / "results" / "test")
    questions = load_questions(PROJECT_ROOT / "data" / "eval" / "questions.jsonl")
    assert set(official) == {question.id for question in questions}
    assert all(set(by_model) == {"Qwen3-4B", "Qwen3-8B"} for by_model in official.values())
    assert all(set(answers) == set(SYSTEM_LABELS) for by_model in official.values() for answers in by_model.values())
    documents = read_documents()
    page = official_markdown(questions[0], official[questions[0].id]["Qwen3-8B"], documents)
    assert page.count("#### System") == 5 and "**Answer key:**" in page and "✔️ Correct" in page


def test_the_answer_key_and_verdicts_read_plainly():
    answerable = Question("q1", "Fee?", "factual", "Rs 100.", (Source("fee_policy", 6, "x"),))
    unanswerable = Question("q2", "Hostel fee?", "unanswerable", "Not in the documents.")
    refused = {"answer": "I couldn't find this in the documents.", "correctness": "correct",
               "correctness_by": "rule", "faithfulness": None, "scores": {"refused": True},
               "seconds": 2.0, "llm_calls": 1, "retrieved": []}
    page = official_markdown(answerable, {}, DOCS)
    assert f"**Answer key:** Rs 100. Source: {LINK}." in page
    page = official_markdown(unanswerable, {"vanilla_rag": refused}, DOCS)
    assert "the right answer is to refuse" in page
    assert "✔️ Correct (the system refused)\n\nI couldn't find this in the documents.\n\n_2.0 s · 1 model call_" in page


def test_names_and_choices_for_people():
    assert model_label("qwen3-8b") == "Qwen3-8B" and model_label("other") == "other"
    long = Question("test-007", "x" * 120, "multi_hop", "A.")
    assert question_choice(long) == f"test-007 (multi-hop): {'x' * 89}…"


def test_the_same_words_are_written_as_html_for_the_static_explorer():
    docs = {**DOCS, "odd": Document("Odd & Co", "https://x.edu/a.pdf?v=1&t=2")}
    answer = link_citations("Fee <b>[fee_policy, p. 6]</b> and [odd, p. 2], not [no_link, p. 1].", docs, HTML)
    assert answer == ('Fee &lt;b&gt;<a href="https://hec.gov.pk/refund.pdf#page=6" target="_blank" rel="noopener">'
                      'fee_policy, p. 6</a>&lt;/b&gt; and <a href="https://x.edu/a.pdf?v=1&amp;t=2#page=2" '
                      'target="_blank" rel="noopener">odd, p. 2</a>, not [no_link, p. 1].')
    check = {"step": "check_hallucination", "supported": False, "unsupported": ["Fee <5%"], "reason": ""}
    assert step_line(check, DOCS, HTML) == "<b>Check</b>: not backed by the passages: “Fee &lt;5%”."
    route = {"step": "route_question", "route": "direct", "reason": "A *greeting*", "fallback": "x"}
    assert step_line(route, DOCS, HTML) == (
        "<b>Route</b>: reply directly: the message is not about the documents. <i>A *greeting*</i> "
        "<i>(the model's reply was unusable, so this step did what the system without it does)</i>")
