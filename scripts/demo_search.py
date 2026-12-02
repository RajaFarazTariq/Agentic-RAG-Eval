"""Demo (Day 3): search 10 sentences by meaning with BGE-M3 embeddings and Chroma.

Run from the repo root:
    python -m scripts.demo_search

The first run downloads BGE-M3 (about 2.3 GB) into the Hugging Face cache.
"""

import string

from huggingface_hub.utils import logging as hub_logging
from transformers import logging as transformers_logging

from src.config import load_config
from src.embeddings import Embedder
from src.vector_store import VectorStore

# Made-up example sentences for this demo (not real university or HEC rules).
SENTENCES = [
    "The tuition cost for the master's program is PKR 150,000 per semester.",
    "Students must attend at least 75% of classes to sit the final exam.",
    "Copying another person's work without credit is plagiarism and can lead to expulsion.",
    "One credit hour means one hour of classroom teaching per week for a whole semester.",
    "Hostel rooms are given first to students who live far from the campus.",
    "A grade point average below 2.0 puts a student on academic probation.",
    "The library is open from 8 am to 10 pm on weekdays.",
    "Need-based scholarships are available for students from low-income families.",
    "Applicants must submit their transcripts before the admission deadline.",
    "Students may transfer up to 30 credit hours from another recognised university.",
]

QUERIES = [
    "MS fee",
    "Can I skip lectures?",
    "What happens if I copy my friend's assignment?",
    "How do I bake a chocolate cake?",  # off-topic: every score should be low
]


def words(text: str) -> set[str]:
    """Lower-case words of a text, without punctuation."""
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return set(cleaned.split())


def quiet_model_loading() -> None:
    """Hide library chatter (notices, progress bars) while loading. Errors still show."""
    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


def main() -> None:
    quiet_model_loading()
    config = load_config()
    top_k = config["retrieval"]["top_k"]

    print("Loading the embedding model...")
    embedder = Embedder.from_config(config["embeddings"])
    store = VectorStore(embedder, collection_name="demo")
    store.add(ids=[f"s{i}" for i in range(len(SENTENCES))], texts=SENTENCES)
    print(f"Stored {store.count()} sentences (each vector has {embedder.dimension} numbers)\n")

    for query in QUERIES:
        print(f'Query: "{query}"')
        for rank, hit in enumerate(store.search(query, top_k), start=1):
            print(f"  {rank}. {hit.score:.2f}  {hit.text}")
        print()

    # The Day 3 check: "MS fee" must find the tuition sentence, which shares no words with it.
    best = store.search("MS fee", top_k=1)[0]
    passed = best.text == SENTENCES[0]
    shared = words("MS fee") & words(best.text)
    print(f'Check: "MS fee" finds the tuition sentence first: {"PASS" if passed else "FAIL"}')
    print(f"Words in common with the query: {', '.join(sorted(shared)) or 'none'}")


if __name__ == "__main__":
    main()
