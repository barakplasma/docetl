"""Protocol-level coverage through LiteLLM's real Files and Batches clients."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from docetl.execution import BatchRequest, execute_batch
from docetl.runner import DSLRunner


def _output_row(custom_id: str) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "request_id": f"provider-{custom_id}",
            "body": {
                "id": f"completion-{custom_id}",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"answer": f"answer-{custom_id}"}),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        },
        "error": None,
    }


BATCH_CALLS = [
    ("POST", "/v1/files"),
    ("POST", "/v1/batches"),
    ("GET", "/v1/batches/batch-local"),
    ("GET", "/v1/files/file-output/content"),
]


@pytest.fixture
def batch_server():
    """A local Files and Batches API that answers uploaded rows in reverse order."""
    requests_seen: list[tuple[str, str]] = []
    custom_ids: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def send_json(self, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            length = int(self.headers.get("Content-Length", "0"))
            uploaded = self.rfile.read(length).decode("utf-8")
            requests_seen.append(("POST", self.path))
            if self.path == "/v1/files":
                custom_ids.extend(re.findall(r'"custom_id": ?"([^"]+)"', uploaded))
                self.send_json(
                    {
                        "id": "file-input",
                        "object": "file",
                        "bytes": length,
                        "created_at": 0,
                        "filename": "input.jsonl",
                        "purpose": "batch",
                        "status": "processed",
                    }
                )
                return
            if self.path == "/v1/batches":
                self.send_json(
                    {
                        "id": "batch-local",
                        "object": "batch",
                        "endpoint": "/v1/chat/completions",
                        "input_file_id": "file-input",
                        "completion_window": "24h",
                        "status": "validating",
                        "created_at": 0,
                    }
                )
                return
            self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            requests_seen.append(("GET", self.path))
            if self.path == "/v1/batches/batch-local":
                self.send_json(
                    {
                        "id": "batch-local",
                        "object": "batch",
                        "endpoint": "/v1/chat/completions",
                        "input_file_id": "file-input",
                        "completion_window": "24h",
                        "status": "completed",
                        "created_at": 0,
                        "completed_at": 1,
                        "output_file_id": "file-output",
                    }
                )
                return
            if self.path == "/v1/files/file-output/content":
                encoded = "".join(
                    json.dumps(_output_row(custom_id)) + "\n"
                    for custom_id in reversed(custom_ids)
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests_seen
    server.shutdown()
    thread.join()
    server.server_close()


def test_litellm_files_and_batches_protocol_end_to_end(tmp_path, batch_server):
    """Exercise HTTP upload, submit, retrieve, download, and ID reordering."""
    base_url, requests_seen = batch_server
    results = execute_batch(
        [
            BatchRequest("first", {"model": "test-model", "messages": []}),
            BatchRequest("second", {"model": "test-model", "messages": []}),
        ],
        {
            "backend": "litellm",
            "provider": "hosted_vllm",
            "provider_kwargs": {"api_base": base_url, "api_key": "test"},
            "poll_interval_seconds": 0,
            "work_dir": str(tmp_path),
        },
    )
    assert [result.custom_id for result in results] == ["first", "second"]
    assert requests_seen == BATCH_CALLS


@pytest.mark.parametrize("provider", ["openai", "hosted_vllm"])
def test_default_lm_api_base_receives_every_batch_call(
    tmp_path, batch_server, monkeypatch, provider
):
    base_url, requests_seen = batch_server
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "test")
    source, output = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps([{"text": "a"}, {"text": "b"}]))
    DSLRunner(
        {
            "default_model": f"{provider}/test-model",
            "default_lm_api_base": base_url,
            "bypass_cache": True,
            "datasets": {"docs": {"type": "file", "path": str(source)}},
            "operations": [
                {
                    "name": "answer",
                    "type": "map",
                    "prompt": "Answer {{ input.text }}",
                    "output": {
                        "schema": {"answer": "string"},
                        "mode": "structured_output",
                    },
                    "execution": {
                        "mode": "batch",
                        "backend": "litellm",
                        "poll_interval_seconds": 0,
                        "work_dir": str(tmp_path / "jobs"),
                    },
                }
            ],
            "pipeline": {
                "steps": [{"name": "s", "input": "docs", "operations": ["answer"]}],
                "output": {"type": "file", "path": str(output)},
            },
        },
        max_threads=2,
    ).load_run_save()
    assert requests_seen == BATCH_CALLS
    rows = json.loads(output.read_text())
    assert [row["text"] for row in rows] == ["a", "b"]
    assert all(row["answer"].startswith("answer-") for row in rows)
