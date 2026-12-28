"""Exercise MapOperation against an OpenAI-compatible Batch HTTP gateway."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import litellm
import pytest
from diskcache import Cache

from docetl.execution import ExecutionError
from docetl.operations.map import MapOperation
from docetl.operations.utils import api as api_module
from docetl.runner import DSLRunner

_MOCK_KEY = "test-gateway-key"
_MODEL = "gpt-4o-mini"
_COMPLETIONS = "/v1/chat/completions"


def _input_text(row: dict[str, Any]) -> str:
    return row["body"]["messages"][-1]["content"].split("\n")[-1]


def _completion_row(row: dict[str, Any], label: Any) -> dict[str, Any]:
    custom_id = row["custom_id"]
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": {
                "id": f"completion-{custom_id}",
                "object": "chat.completion",
                "created": 0,
                "model": row["body"]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"label": label}),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        },
        "error": None,
    }


class _Gateway:
    def __init__(self, prefix: str, *, fail_once: bool, always_fail: bool):
        self.lock = threading.Lock()
        self.prefix = prefix
        self.fail_once = fail_once
        self.always_fail = always_fail
        self.base_url = ""
        self.files: dict[str, list[dict[str, Any]]] = {}
        self.batches: dict[str, dict[str, Any]] = {}
        self.attempts: Counter[str] = Counter()
        self.calls: list[tuple[str, str, float]] = []
        self.rejected_poll: tuple[str, float] | None = None
        self.poll_seen = threading.Event()
        self.release_results = threading.Event()
        self.unexpected_paths: list[str] = []
        self.errors: list[str] = []

    def create_batch(self, submitted: dict[str, Any]) -> dict[str, Any]:
        batch_id = f"batch-{len(self.batches)}"
        input_file_id = submitted["input_file_id"]
        rows = self.files[input_file_id]
        assert submitted["endpoint"] == _COMPLETIONS

        outputs = []
        errors = []
        for row in reversed(rows):
            text = _input_text(row)
            self.attempts[text] += 1
            inject_fault = self.always_fail or (
                self.fail_once and self.attempts[text] == 1
            )
            if inject_fault and text == "transient":
                errors.append(
                    {
                        "custom_id": row["custom_id"],
                        "response": None,
                        "error": {
                            "code": "rate_limit_exceeded",
                            "message": "Temporary model capacity exhausted",
                        },
                    }
                )
                continue
            label = 42 if inject_fault and text == "invalid" else f"{self.prefix}{text}"
            outputs.append(_completion_row(row, label))

        batch = {
            "id": batch_id,
            "object": "batch",
            "endpoint": _COMPLETIONS,
            "input_file_id": input_file_id,
            "completion_window": submitted["completion_window"],
            "status": "validating",
            "created_at": 0,
        }
        completed = {**batch, "status": "completed", "completed_at": 1}
        for kind, result_rows in (("output", outputs), ("error", errors)):
            if result_rows:
                file_id = f"file-{kind}-{batch_id}"
                self.files[file_id] = result_rows
                completed[f"{kind}_file_id"] = file_id
        self.batches[batch_id] = completed
        return batch


@contextmanager
def _serve_gateway(
    prefix: str = "",
    *,
    fail_once: bool = False,
    always_fail: bool = False,
    hold_results: bool = False,
) -> Iterator[_Gateway]:
    gateway = _Gateway(prefix, fail_once=fail_once, always_fail=always_fail)
    if not hold_results:
        gateway.release_results.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def send_data(
            self,
            data: bytes,
            content_type: str,
            status: int,
            headers: dict[str, str],
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def send_json(
            self, payload: dict[str, Any], status: int = 200, **headers: str
        ) -> None:
            self.send_data(
                json.dumps(payload).encode(), "application/json", status, headers
            )

        def handle_request(self) -> None:
            now = time.monotonic()
            with gateway.lock:
                gateway.calls.append((self.command, self.path, now))
                try:
                    assert self.headers.get("Authorization") == f"Bearer {_MOCK_KEY}"
                    self.route_request(now)
                except (AssertionError, KeyError, ValueError) as exc:
                    gateway.errors.append(f"{self.command} {self.path}: {exc!r}")
                    self.send_json({"error": {"message": str(exc)}}, 400)

        def route_request(self, now: float) -> None:
            if self.command == "POST":
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/v1/files":
                    self.upload_file(body)
                    return
                if self.path == "/v1/batches":
                    self.send_json(gateway.create_batch(json.loads(body)))
                    return
            elif self.path.startswith("/v1/batches/"):
                if gateway.fail_once and gateway.rejected_poll is None:
                    gateway.rejected_poll = (self.path, now)
                    self.send_json(
                        {
                            "error": {
                                "message": "Too many requests",
                                "type": "rate_limit_error",
                                "code": "rate_limit_exceeded",
                            }
                        },
                        429,
                        **{"Retry-After": "1"},
                    )
                    return
                batch = gateway.batches[self.path.split("/")[-1]]
                if not gateway.release_results.is_set():
                    batch = {
                        **batch,
                        "status": "in_progress",
                        "completed_at": None,
                        "output_file_id": None,
                        "error_file_id": None,
                    }
                self.send_json(batch)
                gateway.poll_seen.set()
                return
            elif self.path.startswith("/v1/files/") and self.path.endswith("/content"):
                file_id = self.path.split("/")[-2]
                content = "".join(
                    json.dumps(row) + "\n" for row in gateway.files[file_id]
                )
                self.send_data(content.encode(), "application/octet-stream", 200, {})
                return
            gateway.unexpected_paths.append(self.path)
            self.send_json({"error": {"message": "Unexpected endpoint"}}, 404)

        def upload_file(self, body: bytes) -> None:
            content_type = self.headers["Content-Type"].encode("ascii")
            multipart = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + content_type + b"\r\n\r\n" + body
            )
            parts = {
                part.get_param("name", header="Content-Disposition"): part.get_payload(
                    decode=True
                )
                for part in multipart.iter_parts()
            }
            assert parts["purpose"] == b"batch"
            file_bytes = parts["file"]
            rows = [json.loads(line) for line in file_bytes.splitlines()]
            file_id = f"file-input-{len(gateway.files)}"
            gateway.files[file_id] = rows
            self.send_json(
                {
                    "id": file_id,
                    "object": "file",
                    "bytes": len(file_bytes),
                    "created_at": 0,
                    "filename": "input.jsonl",
                    "purpose": "batch",
                    "status": "processed",
                }
            )

        do_POST = do_GET = handle_request

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    gateway.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield gateway
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        assert gateway.errors == []
        assert gateway.unexpected_paths == []


def _fail_sync_call(*args, **kwargs):
    pytest.fail("Batch gateway execution attempted a synchronous model call")


@pytest.fixture(autouse=True)
def _batch_only_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(litellm, "completion", _fail_sync_call)
    monkeypatch.setattr(api_module, "completion", _fail_sync_call)
    isolated_cache = Cache(str(tmp_path / "llm-cache"))
    monkeypatch.setattr(api_module, "cache", isolated_cache)
    try:
        yield
    finally:
        isolated_cache.close()


def _operation(
    base_url: str,
    work_dir: Path,
    *,
    api_key: str = _MOCK_KEY,
    model: str = _MODEL,
    poll_interval_seconds: float = 0,
    timeout_seconds: float = 15,
) -> MapOperation:
    runner = DSLRunner(
        {
            "default_model": model,
            "operations": [],
            "pipeline": {"steps": [], "output": {"path": str(work_dir / "out.json")}},
        },
        max_threads=2,
    )
    return MapOperation(
        runner,
        {
            "name": "gateway_labels",
            "type": "map",
            "prompt": "Return a label containing the following value exactly.\n{{ input.text }}",
            "output": {"mode": "structured_output", "schema": {"label": "string"}},
            "execution": {
                "mode": "batch",
                "backend": "litellm",
                "provider": "openai",
                "provider_kwargs": {"api_base": base_url, "api_key": api_key},
                "work_dir": str(work_dir),
                "max_concurrent_batches": 2,
                "max_batch_requests": 2,
                "max_request_retries": 1,
                "poll_interval_seconds": poll_interval_seconds,
                "timeout_seconds": timeout_seconds,
            },
        },
        model,
        2,
    )


def test_map_gateway_retries_and_caches_only_valid_rows(tmp_path):
    inputs = [
        {"text": text}
        for text in ("first", "second", "transient", "third", "invalid", "fourth")
    ]
    expected = [{**item, "label": f"one:{item['text']}"} for item in inputs]
    work_dir = tmp_path / "batches"

    with _serve_gateway("one:", fail_once=True) as first:
        output, _ = _operation(first.base_url, work_dir).execute(inputs)
        assert output == expected
        assert first.attempts == {
            "first": 1,
            "second": 1,
            "transient": 2,
            "third": 1,
            "invalid": 2,
            "fourth": 1,
        }

        uploads = [
            rows for name, rows in first.files.items() if name.startswith("file-input-")
        ]
        assert Counter(tuple(_input_text(row) for row in rows) for rows in uploads) == {
            ("first", "second"): 1,
            ("transient", "third"): 1,
            ("invalid", "fourth"): 1,
            ("transient",): 1,
            ("invalid",): 1,
        }
        for rows in uploads:
            assert 1 <= len(rows) <= 2
            for row in rows:
                assert row["url"] == _COMPLETIONS
                assert row["method"] == "POST"
                assert row["body"]["model"] == _MODEL
                assert "tools" not in row["body"]
                assert "api_key" not in row["body"]
                response_format = row["body"]["response_format"]
                assert response_format["type"] == "json_schema"
                assert response_format["json_schema"]["schema"]["required"] == ["label"]

        assert first.rejected_poll is not None
        path, rejected_at = first.rejected_poll
        poll_calls = [
            at for method, route, at in first.calls if (method, route) == ("GET", path)
        ]
        assert len(poll_calls) >= 2
        assert poll_calls[1] - rejected_at >= 0.9

        calls = list(first.calls)
        cached, cost = _operation(first.base_url, tmp_path / "fresh-work-dir").execute(
            inputs
        )
        assert cached == expected
        assert cost == 0
        assert first.calls == calls

        with _serve_gateway("two:") as second:
            isolated, _ = _operation(second.base_url, work_dir).execute(inputs)
            assert isolated == [
                {**item, "label": f"two:{item['text']}"} for item in inputs
            ]
            assert second.attempts == {item["text"]: 1 for item in inputs}
            assert first.calls == calls


def test_map_gateway_raises_after_retry_budget_without_sync_fallback(tmp_path):
    with _serve_gateway(always_fail=True) as gateway:
        with pytest.raises(ExecutionError):
            _operation(gateway.base_url, tmp_path / "batches").execute(
                [{"text": "transient"}]
            )
        assert gateway.attempts == {"transient": 2}


def _run_interrupted_map(base_url: str, work_dir: Path, cache_dir: Path):
    litellm.completion = api_module.completion = _fail_sync_call
    isolated_cache = Cache(str(cache_dir))
    api_module.cache = isolated_cache
    try:
        _operation(base_url, work_dir, poll_interval_seconds=5).execute(
            [{"text": "resume-me"}]
        )
    finally:
        isolated_cache.close()


def test_map_gateway_resumes_same_job_after_process_termination(tmp_path):
    work_dir = tmp_path / "batches"
    with _serve_gateway(hold_results=True) as gateway:
        process = multiprocessing.get_context("spawn").Process(
            target=_run_interrupted_map,
            args=(gateway.base_url, work_dir, tmp_path / "worker-cache"),
        )
        process.start()
        try:
            assert gateway.poll_seen.wait(timeout=20), "Worker never polled the gateway"
            assert process.is_alive()
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        assert process.exitcode not in (None, 0)
        process.close()

        calls_before_resume = [(method, path) for method, path, _ in gateway.calls]
        assert calls_before_resume == [
            ("POST", "/v1/files"),
            ("POST", "/v1/batches"),
            ("GET", "/v1/batches/batch-0"),
        ]
        gateway.release_results.set()
        output, _ = _operation(gateway.base_url, work_dir).execute(
            [{"text": "resume-me"}]
        )

        assert output == [{"text": "resume-me", "label": "resume-me"}]
        calls_after_resume = [(method, path) for method, path, _ in gateway.calls]
        assert calls_after_resume[len(calls_before_resume) :] == [
            ("GET", "/v1/batches/batch-0"),
            ("GET", "/v1/files/file-output-batch-0/content"),
        ]
        assert gateway.attempts == {"resume-me": 1}


@pytest.mark.skipif(
    os.getenv("DOCETL_BATCH_E2E") != "1", reason="live Batch API opt-in"
)
def test_live_map_openai_compatible_gateway(tmp_path):
    required = ("DOCETL_BATCH_API_BASE", "DOCETL_BATCH_MODEL", "DOCETL_BATCH_API_KEY")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        pytest.fail(f"DOCETL_BATCH_E2E=1 requires {', '.join(missing)}")
    base_url, model, api_key = (os.environ[key] for key in required)
    if not model.startswith("openai/"):
        model = f"openai/{model}"
    inputs = [{"text": f"docetl-gateway-probe-{index}"} for index in range(1, 4)]
    output, _ = _operation(
        base_url,
        tmp_path / "live-batches",
        api_key=api_key,
        model=model,
        poll_interval_seconds=5,
        timeout_seconds=300,
    ).execute(inputs)
    assert output == [{**item, "label": item["text"]} for item in inputs]
