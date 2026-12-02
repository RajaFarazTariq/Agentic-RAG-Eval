# Agentic-RAG-Eval
An agentic RAG assistant built with LangGraph and small open LLMs. It grades its own retrieval, rewrites queries, checks its answers for hallucinations and refuses when the documents don't contain the answer. It is evaluated against baselines on a hand-built 100-question test set.

**Status:** work in progress (started December 2026).

## Project structure

| Path | What it holds |
|---|---|
| `configs/base.yaml` | All settings: model, server address, embedding model, top-k |
| `src/` | The project code, one file per job |
| `scripts/` | Demos you can run |
| `tests/` | Automatic checks (pytest) |

## Quick start (Windows, Python 3.14)

Needs [Ollama](https://ollama.com) installed and running.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b

python -m scripts.demo_llm      # ask the local model a question
python -m scripts.demo_search   # search sentences by meaning (first run downloads BGE-M3, ~2.3 GB)
python -m pytest                # run all tests
```
