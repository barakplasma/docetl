"""Durability and response validation for one resilient OpenAI Batch job."""

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import litellm
import pytest
from openai import OpenAI

from docetl.execution import batch


def _output(custom_id):
    return {
        "custom_id": custom_id,
        "response": {"status_code": 200, "body": {"answer": custom_id}},
        "error": None,
    }


def _jsonl(*rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


class _HTTPFailure(Exception):
    def __init__(self, status, headers=None):
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


@pytest.fixture
def requests():
    return [batch.BatchRequest(custom_id, {}) for custom_id in ("a", "b", "c")]


@pytest.fixture
def provider(monkeypatch):
    calls = []
    terminal = {
        "id": "batch-id",
        "status": "completed",
        "output_file_id": "file-output",
        "error_file_id": "file-error",
    }
    contents = {
        "file-output": _jsonl(_output("b"), _output("a")),
        "file-error": _jsonl({"custom_id": "c", "error": {"code": "invalid_request"}}),
    }

    def check(kwargs):
        assert kwargs["max_retries"] == kwargs["num_retries"] == 0

    def upload(file, **kwargs):
        check(kwargs)
        calls.append("upload")
        assert [json.loads(row)["custom_id"] for row in file] == ["a", "b", "c"]
        return {"id": "file-input"}

    def submit(input_file_id, **kwargs):
        check(kwargs)
        assert input_file_id == "file-input"
        calls.append("submit")
        return {"id": "batch-id", "status": "validating"}

    def retrieve(batch_id, **kwargs):
        check(kwargs)
        assert batch_id == "batch-id"
        calls.append("retrieve")
        return terminal

    def download(file_id, **kwargs):
        check(kwargs)
        calls.append(file_id)
        return contents[file_id]

    def completion(**_):
        pytest.fail(
            "Resilient provider execution called the synchronous completion API"
        )

    monkeypatch.setattr(litellm, "create_file", upload)
    monkeypatch.setattr(litellm, "create_batch", submit)
    monkeypatch.setattr(litellm, "retrieve_batch", retrieve)
    monkeypatch.setattr(litellm, "file_content", download)
    monkeypatch.setattr(litellm, "completion", completion)
    return SimpleNamespace(
        calls=calls,
        terminal=terminal,
        contents=contents,
        submit=submit,
        download=download,
    )


def test_resume_downloads_only_missing_provider_file(
    requests, provider, tmp_path, monkeypatch
):
    def download(file_id, **kwargs):
        if file_id == "file-error":
            raise _HTTPFailure(403)
        return provider.download(file_id, **kwargs)

    monkeypatch.setattr(litellm, "file_content", download)
    with pytest.raises(_HTTPFailure):
        batch.execute_resilient_job(requests, {}, tmp_path)
    assert provider.calls == ["upload", "submit", "retrieve", "file-output"]
    assert (tmp_path / "output.jsonl").exists()

    monkeypatch.setattr(litellm, "file_content", provider.download)
    status, results = batch.execute_resilient_job(requests, {}, tmp_path)
    assert status == "completed"
    assert [row.custom_id for row in results] == ["a", "b", "c"]
    assert results[2].error == {"code": "invalid_request"}
    assert provider.calls == [
        "upload",
        "submit",
        "retrieve",
        "file-output",
        "file-error",
    ]
    assert batch.execute_resilient_job(requests, {}, tmp_path) == (status, results)
    assert provider.calls.count("file-error") == 1


@pytest.mark.parametrize("terminal_status", ["expired", "cancelled", "failed"])
def test_incomplete_terminal_job_preserves_provider_rows(
    requests, provider, tmp_path, terminal_status
):
    provider.terminal["status"] = terminal_status
    provider.contents["file-output"] = _jsonl(_output("b"))
    status, rows = batch.execute_resilient_job(requests, {}, tmp_path)
    assert status == terminal_status
    assert [row.error for row in rows] == [
        {"code": terminal_status},
        None,
        {"code": "invalid_request"},
    ]
    assert rows[1].body == {"answer": "b"}


@pytest.mark.parametrize(
    "error_rows, message",
    [
        ("", "missing"),
        (_jsonl(_output("a")), "duplicate"),
        (_jsonl(_output("other")), "unexpected"),
        (_jsonl({"custom_id": "c"}), "no response or error"),
        (_jsonl({"custom_id": "c", "response": {"status_code": "200"}}), "Malformed"),
        (_jsonl(["c"]), "Malformed"),
        ("{\n", "Invalid JSON"),
    ],
)
def test_provider_evidence_validation(
    requests, provider, tmp_path, error_rows, message
):
    provider.contents["file-error"] = error_rows
    with pytest.raises(batch.BatchExecutionError, match=message):
        batch.execute_resilient_job(requests, {}, tmp_path)


def test_submission_retry_bound_preserves_upload(
    requests, provider, tmp_path, monkeypatch
):
    seen = []
    waits = []

    def submit(**kwargs):
        seen.append(kwargs["input_file_id"])
        raise _HTTPFailure(429, {"Retry-After": "2.5"})

    monkeypatch.setattr(litellm, "create_batch", submit)
    monkeypatch.setattr(batch.time, "sleep", waits.append)
    with pytest.raises(_HTTPFailure):
        batch.execute_resilient_job(requests, {}, tmp_path)
    assert seen == ["file-input"] * 6
    assert waits == [2.5] * 5

    monkeypatch.setattr(litellm, "create_batch", provider.submit)
    status, _ = batch.execute_resilient_job(requests, {}, tmp_path)
    assert status == "completed"
    assert provider.calls.count("upload") == 1


def test_get_transient_failures_use_backoff(requests, provider, tmp_path, monkeypatch):
    failures = iter([_HTTPFailure(503), TimeoutError()])
    waits = []

    def retrieve(**kwargs):
        failure = next(failures, None)
        if failure is not None:
            raise failure
        return provider.terminal

    monkeypatch.setattr(litellm, "retrieve_batch", retrieve)
    monkeypatch.setattr(batch.time, "sleep", waits.append)
    monkeypatch.setattr(batch.random, "uniform", lambda lower, upper: upper / 2)
    status, _ = batch.execute_resilient_job(requests, {}, tmp_path)
    assert status == "completed"
    assert waits == [0.5, 1]


def test_deadline_caps_wait_and_resumes_same_provider_job(
    requests, provider, tmp_path, monkeypatch
):
    clock = [0.0]
    polls = []

    def sleep(seconds):
        clock[0] += seconds

    def retrieve(timeout, **kwargs):
        polls.append(timeout)
        return {"status": "in_progress"}

    monkeypatch.setattr(batch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(batch.time, "sleep", sleep)
    real_retrieve = litellm.retrieve_batch
    monkeypatch.setattr(litellm, "retrieve_batch", retrieve)
    with pytest.raises(TimeoutError, match="rerun the pipeline to resume"):
        batch.execute_resilient_job(
            requests, {"timeout_seconds": 2, "poll_interval_seconds": 30}, tmp_path
        )
    assert polls == [2]
    assert clock == [2]

    monkeypatch.setattr(litellm, "retrieve_batch", real_retrieve)
    status, _ = batch.execute_resilient_job(requests, {}, tmp_path)
    assert status == "completed"
    assert provider.calls.count("submit") == 1


def test_cancellation_after_upload_preserves_upload(
    requests, provider, tmp_path, monkeypatch
):
    stopped = threading.Event()
    real_upload = litellm.create_file

    def upload(**kwargs):
        result = real_upload(**kwargs)
        stopped.set()
        return result

    monkeypatch.setattr(litellm, "create_file", upload)
    with pytest.raises(asyncio.CancelledError):
        batch.execute_resilient_job(requests, {"_stop_event": stopped}, tmp_path)
    assert provider.calls == ["upload"]
    assert batch.execute_resilient_job(requests, {}, tmp_path)[0] == "completed"
    assert provider.calls.count("upload") == 1


def test_ambiguous_submission_has_no_hidden_sdk_retry(tmp_path, monkeypatch):
    from litellm.llms.openai import openai as provider_module

    seen = []
    waits = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.url.path == "/v1/files":
            return httpx.Response(
                200,
                json={
                    "id": "file-input",
                    "object": "file",
                    "bytes": 10,
                    "created_at": 0,
                    "filename": "input.jsonl",
                    "purpose": "batch",
                },
            )
        if request.url.path == "/v1/batches":
            if seen.count(("POST", "/v1/batches")) == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "0.25"},
                    json={"error": {"message": "rate limited"}},
                )
            return httpx.Response(500, json={"error": {"message": "upstream failure"}})
        pytest.fail(f"Unexpected provider request {request.method} {request.url.path}")

    def make_client(**kwargs):
        return OpenAI(
            http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs
        )

    monkeypatch.setattr(provider_module, "OpenAI", make_client)
    monkeypatch.setattr(
        batch._ResilientProviderCalls, "wait", lambda self, delay: waits.append(delay)
    )
    requests = [batch.BatchRequest("one", {"model": "gpt-4o-mini", "messages": []})]
    config = {
        "provider": "openai",
        "provider_kwargs": {"api_base": "https://example.test/v1", "api_key": "test"},
    }
    for _ in range(2):
        with pytest.raises(
            batch.BatchExecutionError, match="submission outcome is unknown"
        ):
            batch.execute_resilient_job(requests, config, tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["input_file_id"] == "file-input"
    assert manifest["submission_pending"] is True
    assert waits == [0.25]
    assert seen == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
        ("POST", "/v1/batches"),
    ]


def test_corrupt_manifest_with_missing_batch_id_cannot_resubmit(
    requests, provider, tmp_path
):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"backend": "litellm", "input_file_id": "file-input", "status": "completed"}
        )
    )
    with pytest.raises(batch.BatchExecutionError, match="batch_id"):
        batch.execute_resilient_job(requests, {}, tmp_path)
    assert provider.calls == []
