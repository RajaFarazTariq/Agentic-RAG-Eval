# Agentic-RAG-Eval
An agentic RAG assistant built with LangGraph and small open LLMs. It grades its own retrieval, rewrites queries, checks its answers for hallucinations and refuses when the documents don't contain the answer. It is evaluated against baselines on a hand-built 100-question test set.

**Status:** work in progress. The vanilla RAG baseline works; the agentic checks and the evaluation are being built.

## How it works

```mermaid
flowchart TB
    subgraph indexing["Indexing: once per document"]
        direction LR
        pdf["PDF"] --> read["Read and clean the text"] --> chunk["Split into overlapping chunks"] --> embed["Embed with BGE-M3"] --> store[("Chroma vector store")]
    end
    subgraph answering["Answering: for each question"]
        direction LR
        question["Question"] --> qembed["Embed the question"] --> search["Find the closest chunks"] --> prompt["Prompt: answer only from these chunks"] --> llm["LLM"] --> answer["Answer with page citations"]
    end
    store --> search
```

1. **Read:** PyMuPDF extracts the text of every page. The text is normalized, so typographic ligatures like "ﬁ" become plain "fi" and search still matches.
2. **Chunk:** each page is split into 200-word chunks that overlap by 40 words. Every chunk keeps its document name and page number.
3. **Embed and store:** BGE-M3 turns each chunk, with its document's title in front, into a vector of 1,024 numbers that captures its meaning. The stored text stays the plain chunk. The vectors are saved in a Chroma index on disk, with a manifest recording the exact model version and chunk settings used.
4. **Retrieve:** the question is embedded the same way, and the chunks closest in meaning (cosine similarity) are returned.
5. **Answer:** the LLM is instructed to answer only from those chunks and to cite them as `[document, p. N]`. If they don't contain the answer, it should reply "I couldn't find this in the documents."

**Planned additions:** a reranker, document grading with query rewriting, a hallucination check, and an evaluation comparing five systems at two model sizes.

## Project structure

| Path | What it holds |
|---|---|
| `configs/base.yaml` | All settings: models, server address, chunk size, top-k |
| `data/sources.csv` | Links to the source documents (the PDFs are downloaded, not stored here) |
| `src/` | The project code, one file per job |
| `scripts/` | Things you run: data download, index build, questions and demos |
| `tests/` | Automatic checks (pytest) |

| Module | Job |
|---|---|
| `src/ingest.py` | Read PDFs, clean the text, split it into chunks |
| `src/embeddings.py` | Turn text into BGE-M3 vectors |
| `src/vector_store.py` | Store chunks in Chroma and search them by meaning |
| `src/search_result.py` | The search-hit type, usable without loading the search libraries |
| `src/llm.py` | Talk to the LLM through the OpenAI-compatible API |
| `src/prompts.py` | All prompts in one place |
| `src/baselines.py` | Baseline systems: LLM only and vanilla RAG |
| `src/questions.py` | Load and validate question sets |
| `src/evaluate.py` | Scoring helpers: source-page rank, refusal detection |
| `src/config.py` | Load the settings file |

## Quick start (Windows, Python 3.14)

Needs [Ollama](https://ollama.com) installed and running.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b

python -m scripts.download_data   # download the 42 source PDFs
python -m scripts.build_index     # build the search index (minutes on a GPU, hours on an older CPU)
python -m scripts.ask "What is the minimum CGPA for an Associate Degree?"
```

`python -m scripts.ask "..." --retrieve-only` shows the closest chunks without calling the LLM. `python -m scripts.build_index --limit 2` indexes only the first two documents, for a quick check.

**Building the index on a free GPU:** `notebooks/kaggle_build_index.ipynb` runs the same scripts on a Kaggle T4 GPU and packs the result as `index.zip`. Unzip it into `data/` to get `data/index/`.

**Changing a setting for one run:** scripts accept `--set section.key=value`, e.g. `python -m scripts.build_index --set index.add_document_title=true --set index.path=data/index_titles`. The index manifest records the settings actually used.

Demos:

| Command | What it shows |
|---|---|
| `python -m scripts.demo_rag` | Answer questions about one HEC policy, with page citations (builds a small index in memory) |
| `python -m scripts.demo_llm` | Ask the LLM directly |
| `python -m scripts.demo_search` | Search sentences by meaning (first run downloads BGE-M3, about 2.3 GB) |
| `python -m scripts.demo_graph` | A small LangGraph with a conditional edge and a capped retry loop: the shape of the agentic graph, with stand-in steps instead of models |

## Evaluation data

`data/eval/dev.jsonl` holds 15 development questions (factual, multi-hop, table, unanswerable and paraphrased), each with its reference answer and the exact evidence text, document and page it comes from. A test checks that every evidence quote appears on its stated page. The dev set is for testing and tuning; the separate test set is kept for scored runs only.

`python -m scripts.check_retrieval` shows, for each dev question, at what rank retrieval returns the source page (search only, no LLM).

`python -m scripts.check_answers` tests the LLM as a reader, without search: each dev question comes with the chunks holding its evidence plus distractor chunks from other documents (unanswerable questions get distractors only). It reports whether each answer cites the right page, refuses when it should, and how fast the model writes. Add `--json answers.json` to save every answer.

**Comparing models on a free GPU:** `notebooks/kaggle_compare_llms.ipynb` serves Qwen3.5 4B and 9B and Qwen3 4B and 8B one after another with [vLLM](https://docs.vllm.ai) on Kaggle's 2 x T4 GPUs and runs the same answer check on each (`scripts/compare_llms.py`), with thinking switched off through `llm.extra_body`.

## Development findings

Measured on the 15-question development set, not the final test set:

| Chunk embedding | Right page in the top 3 | Right page in the top 10 |
|---|---|---|
| Chunk text only | 5 / 16 | 10 / 16 |
| Document title + chunk text | **12 / 16** | **15 / 16** |

Chunk text rarely names its institution, so a question like "At UET Lahore, ..." could not match on the name; adding the document title to each chunk's embedding fixes that. Questions that need two documents, and recognising questions the documents cannot answer, remain hard for retrieval alone: that is what the agentic steps are for. The results are identical on a Kaggle GPU and a laptop CPU.

## Tests

```powershell
python -m pytest                        # all tests
python -m pytest -m "not integration"   # fast tests only, no models needed
```

The integration tests load BGE-M3 and call Ollama, so they need about 6 GB of free memory.

## Data

42 public English documents, about 1,800 pages:

- **19 HEC policies:** undergraduate and graduate education, plagiarism, fee refunds, harassment, distance learning, exams and credit transfer, qualifications framework, degree attestation and more.
- **23 regulation documents from 11 Pakistani universities:** student handbooks, academic rules, admission, grading, conduct, hostel and refund policies.

`data/sources.csv` lists every document with its official link, and `python -m scripts.download_data` downloads them into `data/raw/`. The PDFs come from the publishers' own websites and are not redistributed in this repository.
