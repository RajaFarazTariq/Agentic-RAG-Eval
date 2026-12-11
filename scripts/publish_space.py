"""Collect the files of the web demo's Hugging Face Space into one folder, ready to upload.

Run from the repo root:
    python -m scripts.publish_space                  # writes build/space/

The folder holds app.py, only the code it imports, the settings, the question sets, the
official test-set results, the Space's own README (its settings) and requirements. No PDFs
and no index: the index goes to a private dataset, because it holds the documents' text.
Uploading is done by hand, logged in to Hugging Face (the steps are printed at the end), so
no token is ever handled here.
"""

from __future__ import annotations

import argparse
import ast
import shutil
import sys
from pathlib import Path

from scripts.common import use_utf8_output
from src.config import PROJECT_ROOT, load_config

GRADIO_VERSION = "6.33.0"  # the Space installs Gradio itself, from sdk_version
PYTHON_VERSION = "3.12.12"  # a Python version ZeroGPU supports
# What app.py imports, and the pinned package that provides it on the Space.
SPACE_PACKAGES = {
    "torch": "torch==2.13.0",  # the newest PyTorch ZeroGPU supports
    "transformers": "transformers==5.25.0",
    "sentence_transformers": "sentence-transformers==6.3.0",
    "chromadb": "chromadb==1.5.9",
    "langgraph": "langgraph==1.2.25",
    "numpy": "numpy==2.5.5",
    "pymupdf": "pymupdf==2.2",  # src/reranker.py uses a helper of src/ingest.py, which reads PDFs
    "huggingface_hub": "huggingface-hub==2.5.0",
    "yaml": "pyyaml==6.0.4",
    "requests": "requests==2.34.2",
    "spaces": "spaces==0.53.0",  # ZeroGPU's GPU lending
}
INSTALLED_BY_SPACE = {"gradio"}
DATA_FILES = ("LICENSE", "configs/base.yaml", "data/sources.csv", "data/eval/dev.jsonl",
              "data/eval/questions.jsonl")
RESULTS = "results/test/*/*.json"  # the official answers (*.json) and their grades (*.graded.json)
MARKER = ".space-build"  # marks a folder this script wrote, so only such a folder is replaced

README = """---
title: Agentic RAG Eval
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio}
python_version: "{python}"
app_file: app.py
pinned: false
short_description: Agentic RAG over Pakistani university and HEC rules
models:
{models}
---

# Agentic RAG over Pakistani university and HEC rules

The live demo of [Agentic-RAG-Eval](https://github.com/RajaFarazTariq/Agentic-RAG-Eval): ask the
evaluated systems a question about 42 official HEC and university documents, follow every step
they take, or read their official test-set answers with the judge's verdicts. The code, the
results and how they were measured are in the GitHub repository.

Copyright (c) 2026 Raja Faraz Tariq. All rights reserved: see LICENSE.
"""


def imports(path: Path) -> set[str]:
    """Every module a Python file imports, anywhere in it (also inside functions)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def module_file(module: str, root: Path) -> Path | None:
    """The project file of a module such as "src.demo", or None if it is not one."""
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    return path if module.split(".")[0] in ("src", "scripts") and path.is_file() else None


def code_files(entry: Path, root: Path = PROJECT_ROOT) -> tuple[list[Path], set[str]]:
    """The project files `entry` needs (itself, what it imports, and so on), and the
    outside packages they import."""
    needed, outside, todo = {entry}, set(), [entry]
    while todo:
        for module in imports(todo.pop()):
            path = module_file(module, root)
            if path is not None and path not in needed:
                needed.add(path)
                todo.append(path)
            elif path is None and module.split(".")[0] not in ("src", "scripts"):
                outside.add(module.split(".")[0])
    packages = {root / part / "__init__.py" for part in ("src", "scripts")}
    return sorted(needed | {path for path in packages if path.is_file()}), outside - set(sys.stdlib_module_names)


def requirements(packages: set[str]) -> str:
    """The Space's requirements.txt. Raises ValueError for a package with no pinned version."""
    unknown = sorted(packages - set(SPACE_PACKAGES) - INSTALLED_BY_SPACE)
    if unknown:
        raise ValueError(f"No pinned version for {unknown}: add them to SPACE_PACKAGES.")
    pins = sorted(SPACE_PACKAGES[name] for name in packages if name in SPACE_PACKAGES)
    return "# Installed by the Space before app.py starts (Gradio comes from sdk_version in README.md).\n" + \
        "\n".join(pins) + "\n"


def readme(config: dict) -> str:
    """The Space's README: its settings (the YAML block) and a short description."""
    models = [model["name"] for model in config["demo"]["models"]] + [
        config["embeddings"]["model_name"], config["reranker"]["model_name"]]
    return README.format(gradio=GRADIO_VERSION, python=PYTHON_VERSION,
                         models="\n".join(f"- {model}" for model in models))


def build(out: Path, root: Path = PROJECT_ROOT) -> list[Path]:
    """Write the Space's folder and return the files written, relative to it."""
    if out.exists():
        if not (out / MARKER).is_file():
            raise FileExistsError(f"{out} exists and was not written by this script: choose another --out.")
        shutil.rmtree(out)
    code, packages = code_files(root / "app.py", root)
    sources = code + [root / name for name in DATA_FILES] + sorted(root.glob(RESULTS))
    written = []
    for source in sources:
        target = out / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        written.append(target.relative_to(out))
    config = load_config(root / "configs" / "base.yaml")
    for name, text in (("README.md", readme(config)), ("requirements.txt", requirements(packages)),
                       (MARKER, "Written by scripts/publish_space.py; replaced on every run.\n")):
        (out / name).write_text(text, encoding="utf-8", newline="\n")  # the Space runs on Linux
    return written + [Path("README.md"), Path("requirements.txt")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the web demo's Space files into one folder.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "build" / "space")
    args = parser.parse_args()
    use_utf8_output()
    written = build(args.out)
    print(f"Wrote {len(written)} files to {args.out}")
    print("\nUpload them, logged in to Hugging Face (hf auth login), with:")
    print(f'    hf upload <your-name>/<space-name> "{args.out}" . --repo-type space --exclude {MARKER}')


if __name__ == "__main__":
    main()
