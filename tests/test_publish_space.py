"""Tests for scripts/publish_space.py: the files of the web demo's Space."""

import re

import pytest
import yaml

from scripts.publish_space import (GRADIO_VERSION, MARKER, SPACE_PACKAGES, build, code_files, imports,
                                   requirements)
from src.config import PROJECT_ROOT


def pinned(text):
    """{package: version} of a requirements file."""
    return dict(re.findall(r"^([\w.-]+)==(\S+)", text, re.M))


def test_the_space_gets_only_the_code_the_app_imports_and_every_package_it_needs():
    files, packages = code_files(PROJECT_ROOT / "app.py")
    names = {path.relative_to(PROJECT_ROOT).as_posix() for path in files}
    assert {"app.py", "src/demo.py", "src/local_llm.py", "src/graph.py", "scripts/run_system.py",
            "src/__init__.py", "scripts/__init__.py"} <= names
    assert not names & {"src/judge.py", "scripts/build_index.py", "scripts/grade_run.py"}
    assert packages <= set(SPACE_PACKAGES) | {"gradio"}
    assert {"torch", "transformers", "spaces", "gradio"} <= packages
    requirements(packages)  # every package has a pinned version


def test_imports_inside_functions_count_too(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("import os\nfrom src.demo import escape\n\ndef f():\n    import torch\n", encoding="utf-8")
    assert {"os", "src.demo", "src.demo.escape", "torch"} == imports(path)


def test_a_package_without_a_pinned_version_is_refused():
    with pytest.raises(ValueError, match="pandas"):
        requirements({"torch", "pandas"})


def test_the_space_uses_the_same_versions_as_the_repo():
    repo = pinned((PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8"))
    space = pinned("\n".join(SPACE_PACKAGES.values()))
    shared = [name for name in space if name in repo]
    assert len(shared) == 9 and all(space[name] == repo[name] for name in shared)
    assert repo["gradio"] == GRADIO_VERSION


def test_the_space_folder_holds_its_settings_and_no_documents_or_index(tmp_path):
    out = tmp_path / "space"
    written = {path.as_posix() for path in build(out)}
    assert {"app.py", "README.md", "requirements.txt", "LICENSE", "configs/base.yaml", "data/sources.csv",
            "data/eval/questions.jsonl", "results/test/qwen3-8b/agentic_rag.graded.json"} <= written
    assert not [name for name in written if name.endswith(".pdf") or name.startswith("data/index")]
    assert len([name for name in written if name.startswith("results/test/")]) == 20  # 5 systems x 2 models x 2
    readme = (out / "README.md").read_text(encoding="utf-8")
    settings = yaml.safe_load(readme.split("---")[1])
    assert settings["sdk"] == "gradio" and settings["sdk_version"] == GRADIO_VERSION
    assert settings["python_version"] == "3.12.12" and settings["app_file"] == "app.py"
    assert "Qwen/Qwen3-8B" in settings["models"] and len(settings["short_description"]) <= 60
    assert b"\r\n" not in (out / "requirements.txt").read_bytes()


def test_only_a_folder_written_by_the_script_is_replaced(tmp_path):
    out = tmp_path / "space"
    build(out)
    (out / "old.txt").write_text("from an earlier build", encoding="utf-8")
    build(out)
    assert not (out / "old.txt").exists() and (out / MARKER).is_file()
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(FileExistsError):
        build(other)
