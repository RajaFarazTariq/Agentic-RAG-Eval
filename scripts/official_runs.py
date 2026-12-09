"""The official runs: answer the test set with every system and both model sizes, on GPUs.

For each model (Qwen3-4B on one GPU, then Qwen3-8B split over two), serve it with vLLM
(the server handling of scripts/compare_llms.py), run scripts.run_system once per system
against it, then stop it and delete its weights. Thinking is off and answers are capped
at 512 tokens, as in the model comparison. vLLM holds the GPUs, so the questions are
embedded on the CPU: build the index first (python -m scripts.build_index).

Made for Kaggle's 2 x T4 GPUs:
    python -u -m scripts.official_runs --out /kaggle/working/results/test
    python -u -m scripts.official_runs --out /kaggle/working/trial --questions dev --limit 3
    python -u -m scripts.official_runs --out /kaggle/working/results/routing --questions routing \
        --systems agentic_rag      # the router's check set (not graded)

Each answer file is written as results/<questions>/<model>/<system>.json; grade it with
python -m scripts.grade_run. Running the command again continues unfinished files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output
from scripts.compare_llms import EXTRA_BODY, Candidate, gpu_names, package_version, run_candidate
from scripts.run_system import QUESTION_SETS, RETRIEVAL_SYSTEMS, SYSTEMS
from src.config import PROJECT_ROOT, load_config
from src.questions import load_questions

# The reranker runs on the second GPU while vLLM serves: Qwen3-4B leaves it free, and
# Qwen3-8B, spread over both, leaves about 2 GB on each at 0.85 (the default 0.90 leaves
# too little). With one question at a time, this only changes vLLM's cache size.
MODELS = (Candidate("Qwen/Qwen3-4B", gpus=1),
          Candidate("Qwen/Qwen3-8B", gpus=2, gpu_memory_utilization=0.85))
RERANKER_DEVICE = "cuda:1"


def slug(model: str) -> str:
    """A folder name for a model: "Qwen/Qwen3-4B" -> "qwen3-4b"."""
    return model.split("/")[-1].lower()


def run_command(system: str, model: str, base_url: str, out_path: Path, questions: str,
                limit: int | None = None) -> list[str]:
    """The scripts.run_system command for one system against the served model."""
    overrides = {
        "llm.base_url": base_url,
        "llm.model": model,
        "llm.extra_body": json.dumps(EXTRA_BODY),
        "llm.timeout_seconds": "600",
        "embeddings.device": "cpu",  # vLLM holds the GPUs
        "reranker.device": RERANKER_DEVICE,  # far too slow on the CPU (see MODELS)
    }
    command = [sys.executable, "-m", "scripts.run_system", "--system", system,
               "--questions", questions, "--out", str(out_path), "--resume"]
    if limit:
        command += ["--limit", str(limit)]
    for key, value in overrides.items():
        command += ["--set", f"{key}={value}"]
    return command


def run_systems(model: str, base_url: str, out_dir: Path, systems: tuple[str, ...],
                questions: str, limit: int | None = None) -> list[str]:
    """Run every system against the served model; returns the problems (failed systems)."""
    problems = []
    for system in systems:
        out_path = out_dir / slug(model) / f"{system}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n--- {model}: {system} on the {questions} set ---", flush=True)
        code = subprocess.run(run_command(system, model, base_url, out_path, questions, limit),
                              cwd=PROJECT_ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                              check=False).returncode
        if code != 0:
            problems.append(f"{system}: exit code {code}")
    return problems


def inputs_problem(config: dict[str, Any], systems: tuple[str, ...], questions: str) -> str | None:
    """Why the runs could not start (no question file, no index), or None if they can.

    Checked before any model is loaded, so a missing file costs seconds, not GPU time.
    """
    try:
        load_questions(PROJECT_ROOT / config["data"][QUESTION_SETS[questions]])
    except (OSError, ValueError) as err:
        return str(err)
    index_manifest = PROJECT_ROOT / config["index"]["path"] / "manifest.json"
    if set(systems) & RETRIEVAL_SYSTEMS and not index_manifest.exists():
        return f"{index_manifest} is missing: build the index first (python -m scripts.build_index)"
    return None


def file_counts(path: Path) -> str:
    """How many answers, and how many errors, a run file holds."""
    if not path.exists():
        return "no file"
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    return f"{len(records)} answers, {sum(bool(r['error']) for r in records)} errors"


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question set with every system and model.")
    parser.add_argument("--out", type=Path, required=True, help="folder for answers and logs")
    parser.add_argument("--only", action="append", metavar="MODEL",
                        help="run only this model, e.g. Qwen/Qwen3-4B (repeatable)")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--questions", choices=tuple(QUESTION_SETS), default="test")
    parser.add_argument("--limit", type=int, help="answer only the first N questions (a trial)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ready-timeout", type=float, default=1800,
                        help="seconds to wait for each model to download and start")
    parser.add_argument("--keep-weights", action="store_true",
                        help="keep downloaded models (by default they are deleted after use)")
    args = parser.parse_args()

    use_utf8_output()
    known = {m.model for m in MODELS}
    unknown = sorted(set(args.only or []) - known)
    if unknown:
        sys.exit(f"Unknown model(s) {unknown}. Choose from: {sorted(known)}")
    systems = tuple(args.systems)
    problem = inputs_problem(load_config(), systems, args.questions)
    if problem:
        sys.exit(f"The runs cannot start: {problem}")
    if shutil.which("vllm") is None:
        sys.exit("vLLM is not installed: pip install vllm")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"vLLM {package_version('vllm')}; GPUs: {gpu_names()}", flush=True)

    results = []
    for candidate in (m for m in MODELS if not args.only or m.model in args.only):
        work = partial(run_systems, out_dir=args.out, systems=systems, questions=args.questions,
                       limit=args.limit)
        result = run_candidate(candidate, args.port, args.out, args.ready_timeout,
                               args.keep_weights, work=work)
        result["gpu_memory_utilization"] = candidate.gpu_memory_utilization
        result["files"] = {s: file_counts(args.out / slug(candidate.model) / f"{s}.json")
                           for s in systems}
        results.append(result)

    print("\nModel            Started  " + "  ".join(f"{s:28}" for s in systems))
    for r in results:
        files = "  ".join(f"{r['files'][s]:28}" for s in systems)
        print(f"{r['model']:16} {str(r['mode']):8} {files}  {'; '.join(r['problems'])}")
    summary = {"vllm": package_version("vllm"), "gpus": gpu_names(), "extra_body": EXTRA_BODY,
               "questions": args.questions, "results": results}
    (args.out / "runs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {args.out / 'runs.json'}")


if __name__ == "__main__":
    main()
