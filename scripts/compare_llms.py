"""Compare LLMs as readers on a GPU machine: serve each with vLLM, check its answers, stop it.

For each candidate model: start `vllm serve`, wait until it answers, run
scripts.check_answers against it with thinking switched off, then stop the server
and delete the downloaded weights to free the disk. A model that fails to start is
tried once more in vLLM's slower but safer eager mode; if that fails too, the
reason is recorded and the next model runs.

Made for Kaggle's 2 x T4 GPUs (15 GB each, no bfloat16, so float16 is used):
    python -m scripts.compare_llms --out /kaggle/working/llm_check
    python -m scripts.compare_llms --only Qwen/Qwen3-4B --out /kaggle/working/llm_check
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import requests

from scripts.check_answers import load_evidence_chunks
from scripts.common import use_utf8_output
from src.config import PROJECT_ROOT, load_config
from src.questions import load_questions

# Sent with every question: answer directly without thinking, in at most 512 tokens.
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 512}
POLL_SECONDS = 5.0


@dataclass(frozen=True)
class Candidate:
    """A model to test and how to serve it."""

    model: str  # Hugging Face id
    gpus: int  # split the model across this many GPUs (tensor parallelism)
    extra_args: tuple[str, ...] = ()  # extra vLLM flags (left out if vLLM doesn't know them)
    gpu_memory_utilization: float = 0.90  # share of each GPU's memory vLLM may take


CANDIDATES = (
    # Qwen3.5 models can also read images; --language-model-only skips loading that part.
    Candidate("Qwen/Qwen3.5-4B", gpus=1, extra_args=("--language-model-only",)),
    Candidate("Qwen/Qwen3.5-9B", gpus=2, extra_args=("--language-model-only",)),
    Candidate("Qwen/Qwen3-4B", gpus=1),
    Candidate("Qwen/Qwen3-8B", gpus=2),
)


def serve_command(
    candidate: Candidate, port: int, safe: bool = False, extras: bool = True
) -> list[str]:
    """The `vllm serve` command. Safe mode skips CUDA graphs: slower, but needs less memory."""
    command = [
        "vllm", "serve", candidate.model,
        "--dtype", "half",                   # T4 GPUs cannot compute in bfloat16
        "--max-model-len", "4096",           # prompts are ~1,200 tokens; shorter = less memory
        "--max-num-seqs", "8",               # one question at a time, so a small batch is enough
        "--gpu-memory-utilization", f"{candidate.gpu_memory_utilization:.2f}",
        "--tensor-parallel-size", str(candidate.gpus),
        "--port", str(port),
    ]
    if extras:
        command += candidate.extra_args
    if safe:
        command.append("--enforce-eager")
    return command


def start_server(command: list[str], log_path: Path) -> subprocess.Popen:
    """Start the server in its own process group, writing everything it prints to `log_path`."""
    env = {**os.environ, "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}  # no usage reports
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )


def wait_until_ready(
    process: subprocess.Popen, base_url: str, model: str, timeout: float,
    poll_seconds: float = POLL_SECONDS,
) -> str | None:
    """Wait until the server lists `model`. Returns None when ready, otherwise why not."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return f"the server stopped (exit code {process.returncode})"
        try:
            response = requests.get(f"{base_url}/models", timeout=5)
            if response.ok and any(m.get("id") == model for m in response.json()["data"]):
                return None
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            pass  # not up yet, or not the answer we wait for
        time.sleep(poll_seconds)
    return f"not ready after {timeout:.0f} s"


def _signal(process: subprocess.Popen, force: bool) -> None:
    """Signal the server's whole process group (Linux), or just the server (Windows)."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except ProcessLookupError:
            pass  # already gone
    elif process.poll() is None:
        if force:
            process.kill()
        else:
            process.terminate()


def stop_server(process: subprocess.Popen, grace_seconds: float = 60) -> None:
    """Stop the server and every worker it started (vLLM runs one per GPU)."""
    _signal(process, force=False)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        _signal(process, force=True)
        process.wait()
    _signal(process, force=True)  # any worker that outlived the server


def gpu_memory_used() -> list[int]:
    """MiB in use on each GPU (empty without nvidia-smi)."""
    if shutil.which("nvidia-smi") is None:
        return []
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout
    return [int(value) for value in output.split() if value.isdigit()]


def wait_for_free_gpus(timeout: float = 120, max_used_mib: int = 1000) -> None:
    """Wait until the stopped server's GPU memory is released, so the next model fits."""
    deadline = time.monotonic() + timeout
    used = gpu_memory_used()
    while used and max(used) >= max_used_mib and time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
        used = gpu_memory_used()
    if used and max(used) >= max_used_mib:
        print(f"Warning: GPU memory still in use (MiB per GPU): {used}", flush=True)


def delete_weights(model: str) -> None:
    """Delete the model's downloaded files from the Hugging Face cache to free the disk."""
    from huggingface_hub.constants import HF_HUB_CACHE

    shutil.rmtree(Path(HF_HUB_CACHE) / f"models--{model.replace('/', '--')}", ignore_errors=True)


def tail(path: Path, lines: int = 40) -> str:
    """The last lines of a log file."""
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return "\n".join(text.splitlines()[-lines:])


def run_check(model: str, base_url: str, json_path: Path) -> int:
    """Run scripts.check_answers against the served model. Returns its exit code."""
    overrides = {
        "llm.base_url": base_url,
        "llm.model": model,
        "llm.extra_body": json.dumps(EXTRA_BODY),
        "llm.timeout_seconds": "600",
    }
    command = [sys.executable, "-m", "scripts.check_answers", "--json", str(json_path)]
    for key, value in overrides.items():
        command += ["--set", f"{key}={value}"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # show each answer as it arrives
    return subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False).returncode


def run_candidate(
    candidate: Candidate, port: int, out_dir: Path, ready_timeout: float,
    keep_weights: bool = False,
    command_for: Callable[..., list[str]] = serve_command,
    poll_seconds: float = POLL_SECONDS,
    work: Callable[[str, str], list[str]] | None = None,
) -> dict[str, Any]:
    """Serve one model (retrying once in safe mode), run the work against it, clean up.

    `work(model, base_url)` runs once the server is ready and returns any problems; by
    default it is the dev-set answer check (scripts/official_runs.py passes its own).
    """
    name = candidate.model.replace("/", "--")
    base_url = f"http://127.0.0.1:{port}/v1"
    result: dict[str, Any] = {"model": candidate.model, "gpus": candidate.gpus, "mode": None,
                              "startup_seconds": None, "problems": []}
    extras = True
    try:
        for mode in ("normal", "safe"):
            command = command_for(candidate, port, safe=mode == "safe", extras=extras)
            log_path = out_dir / f"{name}.{mode}.log"
            print(f"\n=== {candidate.model}: starting vLLM ({mode} mode) ===", flush=True)
            print("$ " + " ".join(command), flush=True)
            start = time.monotonic()
            process = start_server(command, log_path)
            try:
                problem = wait_until_ready(process, base_url, candidate.model, ready_timeout,
                                           poll_seconds)
                if problem is None:
                    result["mode"] = mode
                    result["startup_seconds"] = round(time.monotonic() - start)
                    print(f"Ready after {result['startup_seconds']} s "
                          "(download + load + warm-up).", flush=True)
                    if work is not None:
                        result["problems"] += work(candidate.model, base_url)
                        return result
                    code = run_check(candidate.model, base_url, out_dir / f"{name}.json")
                    if code != 0:
                        result["problems"].append(f"answer check exit code {code}")
                    return result
                result["problems"].append(f"{mode} mode: {problem}")
                print(f"vLLM did not start: {problem}. Last lines of {log_path.name}:", flush=True)
                print(tail(log_path), flush=True)
                extras = "unrecognized arguments" not in tail(log_path, lines=200)
            finally:
                stop_server(process)
                wait_for_free_gpus()
        return result
    finally:
        if not keep_weights:
            delete_weights(candidate.model)


def inputs_problem(config: dict[str, Any]) -> str | None:
    """Why the answer check could not run (e.g. PDFs missing), or None if it can.

    Checked before any model is loaded, so a missing file costs seconds, not GPU time.
    """
    try:
        load_evidence_chunks(
            load_questions(PROJECT_ROOT / config["data"]["dev_set"]),
            PROJECT_ROOT / config["data"]["raw_dir"],
            config["chunking"]["chunk_words"],
            config["chunking"]["overlap_words"],
        )
    except (OSError, ValueError) as err:
        return str(err)
    return None


def package_version(name: str) -> str:
    """An installed package's version, or "not installed"."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def gpu_names() -> list[str]:
    """Name and compute capability of each GPU (empty without nvidia-smi)."""
    if shutil.which("nvidia-smi") is None:
        return []
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip()]


def attach_scores(result: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Add the answer check's totals to a model's result (None if the check never ran)."""
    path = out_dir / f"{result['model'].replace('/', '--')}.json"
    scores = json.loads(path.read_text(encoding="utf-8"))["summary"] if path.exists() else None
    return {**result, "scores": scores}


def print_table(results: list[dict[str, Any]]) -> None:
    """Print one row per model: whether it started, its speed and its answer-check scores."""
    header = (f"{'Model':18} {'Started':8} {'tok/s':>6} {'Answered':>9} {'Right page':>11} "
              f"{'Refused 2':>10} {'Invented':>9} {'Cut off':>8}")
    print("\n" + header + "\n" + "-" * len(header))
    for r in results:
        s = r["scores"]
        if s is None:
            print(f"{r['model']:18} {'no':8}  " + "; ".join(r["problems"]))
            continue
        n = s["answerable"]
        print(f"{r['model']:18} {r['mode']:8} {s['tokens_per_second']:>6} "
              f"{s['answered']:>6}/{n:<2} {s['cited_source_page']:>8}/{n:<2} "
              f"{s['refused_unanswerable']:>8}/{s['unanswerable']} "
              f"{s['invented_citations']:>9} {s['cut_off']:>8}")
    print("\nRight page = cited a page that holds the evidence. Refused = unanswerable "
          "questions refused. Invented = citations to pages not shown.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LLMs served with vLLM on the dev set.")
    parser.add_argument("--out", type=Path, required=True, help="folder for logs and results")
    parser.add_argument("--only", action="append", metavar="MODEL",
                        help="test only this model, e.g. Qwen/Qwen3-4B (repeatable)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ready-timeout", type=float, default=1800,
                        help="seconds to wait for each model to download and start")
    parser.add_argument("--keep-weights", action="store_true",
                        help="keep downloaded models (by default they are deleted after use)")
    args = parser.parse_args()

    use_utf8_output()
    known = {candidate.model for candidate in CANDIDATES}
    unknown = sorted(set(args.only or []) - known)
    if unknown:
        sys.exit(f"Unknown model(s) {unknown}. Choose from: {sorted(known)}")
    problem = inputs_problem(load_config())
    if problem:
        sys.exit(f"The answer check cannot run: {problem}")
    if shutil.which("vllm") is None:
        sys.exit("vLLM is not installed: pip install vllm")
    candidates = [c for c in CANDIDATES if not args.only or c.model in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"vLLM {package_version('vllm')}; GPUs: {gpu_names()}", flush=True)

    results = [
        attach_scores(
            run_candidate(candidate, args.port, args.out, args.ready_timeout, args.keep_weights),
            args.out,
        )
        for candidate in candidates
    ]
    print_table(results)
    summary = {"vllm": package_version("vllm"), "gpus": gpu_names(), "extra_body": EXTRA_BODY,
               "results": results}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
