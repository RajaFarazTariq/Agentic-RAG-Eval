"""Find and resolve the citations in an answer.

The model cites passages by number, e.g. [2], because a short number is easier to
copy correctly than a document name. The code then turns each number into the
passage's source, e.g. [hec_fee_refund_policy, p. 6], which is what readers see
and what the evaluation checks.
"""

from __future__ import annotations

import re

from src.search_result import SearchResult

# [doc_name, p. 4]: the readable form of a citation.
PAGE_CITATION = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]")
# [2], [1, 3], [2][3], [Passage 2], [passages 1 and 3]: what the model writes.
NUMBER_CITATION = re.compile(
    r"\[\s*(?:passages?\s*)?(\d+(?:\s*(?:,|and|&)\s*(?:passages?\s*)?\d+)*)\s*\]",
    re.IGNORECASE,
)


def resolve_citations(text: str, sources: list[SearchResult]) -> tuple[str, list[int]]:
    """Replace passage numbers like [2] with [doc_name, p. N] of the passages shown.

    Returns the rewritten text and the numbers that match no passage; those stay
    in the text as written, e.g. [7] when only 3 passages were shown.
    """
    unknown: list[int] = []

    def rewrite(match: re.Match[str]) -> str:
        parts = []
        for number in map(int, re.findall(r"\d+", match.group(1))):
            if 1 <= number <= len(sources):
                metadata = sources[number - 1].metadata
                parts.append(f"[{metadata['doc_name']}, p. {metadata['page']}]")
            else:
                unknown.append(number)
                parts.append(f"[{number}]")
        return "".join(parts)

    return NUMBER_CITATION.sub(rewrite, text), unknown


def extract_citations(text: str) -> list[tuple[str, int]]:
    """Find citations like [doc_name, p. 4] in an answer, in order, without duplicates."""
    found = [(doc.strip(), int(page)) for doc, page in PAGE_CITATION.findall(text)]
    return list(dict.fromkeys(found))
