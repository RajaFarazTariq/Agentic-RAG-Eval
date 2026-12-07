"""Tests for scripts/compare_llms.py, with a small fake server standing in for vLLM."""

import json
import socket
import subprocess
import sys

import pytest

from scripts.compare_llms import (
    CANDIDATES,
    EXTRA_BODY,
    Candidate,
    attach_scores,
    inputs_problem,
    run_candidate,
    serve_command,
    start_server,
    stop_server,
    tail,
    wait_until_ready,
)
from src.config import PROJECT_ROOT, load_config

# Answers every question by citing the first passage shown, like a (lazy) model would.
FAKE_SERVER = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT, MODEL = int(sys.argv[1]), sys.argv[2]

class Handler(BaseHTTPRequestHandler):
    def send(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send({"object": "list", "data": [{"id": MODEL}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["chat_template_kwargs"] == {"enable_thinking": False}
        assert "[1] Source: " in request["messages"][1]["content"]
        self.send({"choices": [{"message": {"content": "Answer [1]."},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 5}})

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
'''

CANDIDATE = Candidate("test/fake-model", gpus=1)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_vllm(candidate, port, safe=False, extras=True):
    return [sys.executable, "-c", FAKE_SERVER, str(port), candidate.model]


# serve_command and settings ---------------------------------------------------

def test_serve_command_uses_float16_and_the_gpu_count():
    command = serve_command(Candidate("org/m", gpus=2, extra_args=("--x",)), port=8123)
    assert command[:3] == ["vllm", "serve", "org/m"]
    flags = dict(zip(command[3::2], command[4::2]))
    assert flags["--dtype"] == "half"
    assert flags["--tensor-parallel-size"] == "2"
    assert flags["--port"] == "8123"
    assert flags["--gpu-memory-utilization"] == "0.90"
    assert "--x" in command and "--enforce-eager" not in command
    smaller = serve_command(Candidate("org/m", gpus=2, gpu_memory_utilization=0.85), port=8123)
    assert dict(zip(smaller[3::2], smaller[4::2]))["--gpu-memory-utilization"] == "0.85"


def test_safe_mode_adds_eager_and_can_drop_extra_flags():
    command = serve_command(Candidate("org/m", gpus=1, extra_args=("--x",)), 8000,
                            safe=True, extras=False)
    assert "--enforce-eager" in command and "--x" not in command


def test_candidates_are_distinct_and_fit_two_gpus():
    models = [c.model for c in CANDIDATES]
    assert len(models) == len(set(models))
    assert all(c.gpus in (1, 2) for c in CANDIDATES)


def test_thinking_is_switched_off_and_answers_are_capped():
    assert EXTRA_BODY["chat_template_kwargs"] == {"enable_thinking": False}
    assert EXTRA_BODY["max_tokens"] > 0


# server lifecycle -------------------------------------------------------------

def test_ready_when_the_server_lists_the_model(tmp_path):
    port = free_port()
    process = start_server(fake_vllm(CANDIDATE, port), tmp_path / "server.log")
    try:
        assert wait_until_ready(process, f"http://127.0.0.1:{port}/v1", CANDIDATE.model,
                                timeout=60, poll_seconds=0.2) is None
        assert wait_until_ready(process, f"http://127.0.0.1:{port}/v1", "other/model",
                                timeout=1, poll_seconds=0.2) == "not ready after 1 s"
    finally:
        stop_server(process, grace_seconds=10)
    assert process.poll() is not None


def test_a_server_that_crashes_is_reported_at_once(tmp_path):
    command = [sys.executable, "-c", "print('boom'); raise SystemExit(3)"]
    process = start_server(command, tmp_path / "server.log")
    problem = wait_until_ready(process, "http://127.0.0.1:9/v1", "m", timeout=60,
                               poll_seconds=0.2)
    stop_server(process, grace_seconds=10)
    assert problem == "the server stopped (exit code 3)"
    assert tail(tmp_path / "server.log") == "boom"


def test_stop_server_ends_a_running_server(tmp_path):
    process = start_server([sys.executable, "-c", "import time; time.sleep(120)"],
                           tmp_path / "server.log")
    stop_server(process, grace_seconds=10)
    assert process.poll() is not None


# a full run against the fake server -------------------------------------------

def pdfs_missing() -> bool:
    return not any((PROJECT_ROOT / load_config()["data"]["raw_dir"]).glob("*.pdf"))


@pytest.mark.skipif(pdfs_missing(), reason="PDFs not downloaded (python -m scripts.download_data)")
def test_full_run_serves_checks_and_stops(tmp_path):
    result = run_candidate(CANDIDATE, free_port(), tmp_path, ready_timeout=60,
                           keep_weights=True, command_for=fake_vllm, poll_seconds=0.2)
    assert result["mode"] == "normal" and result["problems"] == []
    report = json.loads((tmp_path / "test--fake-model.json").read_text(encoding="utf-8"))
    assert report["extra_body"] == EXTRA_BODY
    assert report["summary"]["errors"] == 0
    assert report["summary"]["questions"] == len(report["answers"]) == 15
    scores = attach_scores(result, tmp_path)["scores"]
    assert scores == report["summary"]


@pytest.mark.skipif(pdfs_missing(), reason="PDFs not downloaded (python -m scripts.download_data)")
def test_a_failed_start_is_retried_in_safe_mode(tmp_path):
    def crash_unless_safe(candidate, port, safe=False, extras=True):
        if not safe:
            return [sys.executable, "-c", "print('out of memory'); raise SystemExit(1)"]
        return fake_vllm(candidate, port)

    result = run_candidate(CANDIDATE, free_port(), tmp_path, ready_timeout=60,
                           keep_weights=True, command_for=crash_unless_safe, poll_seconds=0.2)
    assert result["mode"] == "safe"
    assert result["problems"] == ["normal mode: the server stopped (exit code 1)"]
    assert "out of memory" in (tmp_path / "test--fake-model.normal.log").read_text()


def test_a_model_that_never_starts_is_recorded_not_fatal(tmp_path):
    def always_crash(candidate, port, safe=False, extras=True):
        return [sys.executable, "-c", "raise SystemExit(2)"]

    result = run_candidate(CANDIDATE, free_port(), tmp_path, ready_timeout=60,
                           keep_weights=True, command_for=always_crash, poll_seconds=0.2)
    assert result["mode"] is None and len(result["problems"]) == 2
    assert attach_scores(result, tmp_path)["scores"] is None


def test_unknown_model_is_rejected_before_anything_starts(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.compare_llms", "--out", str(tmp_path),
         "--only", "no/such-model"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1 and "Unknown model" in result.stderr


def test_missing_pdfs_are_found_before_any_model_loads(tmp_path):
    config = load_config(overrides=[f"data.raw_dir={tmp_path.as_posix()}"])
    assert "is missing" in inputs_problem(config)


@pytest.mark.skipif(pdfs_missing(), reason="PDFs not downloaded (python -m scripts.download_data)")
def test_inputs_are_fine_when_the_pdfs_are_there():
    assert inputs_problem(load_config()) is None
