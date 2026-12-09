"""Tests for scripts/official_runs.py, with a small fake server standing in for vLLM."""

import json
import sys
from functools import partial

from scripts.compare_llms import EXTRA_BODY, Candidate, run_candidate
from scripts.official_runs import MODELS, inputs_problem, run_command, run_systems, slug
from src.config import load_config
from tests.test_compare_llms import free_port

# Lists the model, and answers every chat request with a refusal.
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
        self.send({"choices": [{"message": {"content": "I couldn't find this in the documents."},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 50, "completion_tokens": 9}})

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
'''


def fake_vllm(candidate, port, safe=False, extras=True):
    return [sys.executable, "-c", FAKE_SERVER, str(port), candidate.model]


def test_models_are_the_two_qwen3_sizes_on_one_and_two_gpus():
    assert [(m.model, m.gpus) for m in MODELS] == [("Qwen/Qwen3-4B", 1), ("Qwen/Qwen3-8B", 2)]
    # Qwen3-8B shares the second GPU with the reranker, so it takes less memory
    assert [m.gpu_memory_utilization for m in MODELS] == [0.90, 0.85]
    assert slug("Qwen/Qwen3-8B") == "qwen3-8b"


def test_run_command_points_the_system_at_the_server_and_can_resume(tmp_path):
    command = run_command("vanilla_rag", "Qwen/Qwen3-4B", "http://127.0.0.1:8000/v1",
                          tmp_path / "a.json", "test", limit=3)
    assert command[1:5] == ["-m", "scripts.run_system", "--system", "vanilla_rag"]
    assert "--resume" in command and command[command.index("--limit") + 1] == "3"
    settings = [command[i + 1] for i, part in enumerate(command) if part == "--set"]
    assert "llm.model=Qwen/Qwen3-4B" in settings
    assert "embeddings.device=cpu" in settings  # vLLM holds the GPUs
    assert "reranker.device=cuda:1" in settings
    assert f"llm.extra_body={json.dumps(EXTRA_BODY)}" in settings


def test_a_missing_index_is_found_before_any_model_loads(tmp_path):
    config = load_config(overrides=[f"index.path={tmp_path.as_posix()}"])
    assert "build the index" in inputs_problem(config, ("vanilla_rag",), "test")
    assert "build the index" in inputs_problem(config, ("rerank_rag",), "test")
    assert inputs_problem(config, ("llm_only",), "test") is None
    assert inputs_problem(config, ("llm_only",), "routing") is None  # the router's check set is found


def test_a_full_run_serves_the_model_answers_and_stops(tmp_path):
    candidate = Candidate("test/fake-model", gpus=1)
    work = partial(run_systems, out_dir=tmp_path, systems=("llm_only",), questions="dev", limit=2)
    result = run_candidate(candidate, free_port(), tmp_path, ready_timeout=60, keep_weights=True,
                           command_for=fake_vllm, poll_seconds=0.2, work=work)

    assert result["mode"] == "normal" and result["problems"] == []
    saved = json.loads((tmp_path / "fake-model" / "llm_only.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in saved["records"]] == ["dev-01", "dev-02"]
    assert not any(r["error"] for r in saved["records"])
    assert saved["run"]["llm"]["extra_body"] == EXTRA_BODY
    assert saved["run"]["retrieval"] is False
