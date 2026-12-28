import json
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident

import pytest

from docetl.execution import BatchExecutionError, BatchRequest, BatchResult
from docetl.execution import resilient


def _requests(*ids):
    return [BatchRequest(custom_id, {"model": "test"}) for custom_id in ids]


def _success(custom_id):
    return BatchResult(custom_id, {"answer": custom_id}, status_code=200)


def _manifest(job_dir, batch_id, status):
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "manifest.json").write_text(
        json.dumps({"batch_id": batch_id, "status": status}), encoding="utf-8"
    )


def _run(tmp_path, requests, **kwargs):
    config = {"work_dir": str(tmp_path), **kwargs.pop("config", {})}
    return resilient.run_resilient(
        requests,
        config,
        identity="cafe",
        lookup=kwargs.pop("lookup", lambda custom_id: None),
        accept=kwargs.pop("accept", lambda custom_id, body: True),
        cancelled=kwargs.pop("cancelled", lambda: False),
        **kwargs,
    )


def test_recovers_original_plan_after_cache_changes(tmp_path, monkeypatch):
    requests = _requests("cached", "complete", "active", "queued")
    cache = {"cached": {"answer": "original hit"}}
    calls = []

    def initial(chunk, config, job_dir):
        custom_id = chunk[0].custom_id
        calls.append(custom_id)
        _manifest(job_dir, "batch-" + custom_id, "in_progress")
        if custom_id == "active":
            raise ConnectionError("interrupted poll")
        _manifest(job_dir, "batch-" + custom_id, "completed")
        return "completed", [_success(custom_id)]

    monkeypatch.setattr(resilient, "execute_resilient_job", initial)
    with pytest.raises(ConnectionError, match="interrupted poll"):
        _run(
            tmp_path,
            requests,
            config={"max_batch_requests": 1},
            lookup=cache.get,
        )

    def resumed(chunk, config, job_dir):
        assert len(chunk) == 1
        custom_id = chunk[0].custom_id
        calls.append(custom_id)
        if custom_id == "active":
            assert json.loads((job_dir / "manifest.json").read_text())["batch_id"] == (
                "batch-active"
            )
        _manifest(job_dir, "batch-" + custom_id, "completed")
        return "completed", [_success(custom_id)]

    cache.clear()
    cache["active"] = {"answer": "new cache entry"}
    monkeypatch.setattr(resilient, "execute_resilient_job", resumed)
    success = _run(tmp_path, requests, lookup=cache.get)

    assert calls == ["complete", "active", "active", "queued"]
    assert success == {
        "cached": {"answer": "original hit"},
        "complete": {"answer": "complete"},
        "active": {"answer": "active"},
        "queued": {"answer": "queued"},
    }


def test_bounded_workers_count_resumed_batches_before_opening_slots(
    tmp_path, monkeypatch
):
    requests = _requests("not-submitted", "first-active", "second-active", "queued")
    first_wave = Barrier(3)

    def interrupted(chunk, config, job_dir):
        custom_id = chunk[0].custom_id
        assert custom_id != "queued"
        if custom_id != "not-submitted":
            _manifest(job_dir, custom_id, "in_progress")
        first_wave.wait(timeout=5)
        raise ConnectionError("interrupted")

    monkeypatch.setattr(resilient, "execute_resilient_job", interrupted)
    with pytest.raises(ConnectionError, match="interrupted"):
        _run(
            tmp_path,
            requests,
            config={"max_batch_requests": 1, "max_concurrent_batches": 3},
        )

    calls = []

    def resume(chunk, config, job_dir):
        custom_id = chunk[0].custom_id
        calls.append(custom_id)
        return "completed", [_success(custom_id)]

    monkeypatch.setattr(resilient, "execute_resilient_job", resume)
    assert len(_run(tmp_path, requests, config={"max_concurrent_batches": 1})) == 4
    assert calls == ["first-active", "second-active", "not-submitted", "queued"]


def test_retries_only_transient_and_invalid_rows(tmp_path, monkeypatch, caplog):
    ids = [
        "ok",
        "rate-limit",
        "invalid",
        "expired",
        "bad-request",
        "quota",
        "timeout",
    ]
    calls = []
    scheduler_thread = get_ident()

    def execute(chunk, config, job_dir):
        ids = [request.custom_id for request in chunk]
        attempt = len(calls)
        calls.append(ids)
        if attempt == 0:
            _manifest(job_dir, "batch-0", "expired")
            return "expired", [
                _success("ok"),
                BatchResult("rate-limit", None, status_code=429),
                BatchResult("invalid", {"malformed": "output"}, status_code=200),
                BatchResult("expired", None, {"code": "expired"}),
                BatchResult("bad-request", None, {"code": "invalid_request"}, 400),
                BatchResult(
                    "quota", {"error": {"code": "insufficient_quota"}}, status_code=429
                ),
                BatchResult("timeout", None, status_code=408),
            ]
        _manifest(job_dir, f"batch-{attempt}", "completed")
        return "completed", [
            BatchResult("timeout", None, status_code=408)
            if custom_id == "timeout"
            else _success(custom_id)
            for custom_id in ids
        ]

    def accept(custom_id, body):
        assert get_ident() == scheduler_thread
        return body.get("answer") == custom_id

    monkeypatch.setattr(resilient, "execute_resilient_job", execute)
    successes = _run(tmp_path, _requests(*ids), accept=accept)
    assert set(successes) == {"ok", "rate-limit", "invalid", "expired"}
    assert calls == [ids, ["rate-limit", "invalid", "expired", "timeout"], ["timeout"]]
    assert "Batch job batch-2 exhausted request retries for 1 row(s)" in caplog.text
    assert _run(tmp_path, _requests(*ids), accept=accept) == successes
    assert len(calls) == 3


def test_remote_cancellation_persists_partial_successes(tmp_path, monkeypatch):
    requests = _requests("ok", "cancelled", "queued")
    calls = []

    def execute(chunk, config, job_dir):
        calls.append([request.custom_id for request in chunk])
        _manifest(job_dir, "cancelled-job", "cancelled")
        return "cancelled", [
            _success("ok"),
            BatchResult("cancelled", None, {"code": "cancelled"}),
        ]

    monkeypatch.setattr(resilient, "execute_resilient_job", execute)
    for _ in range(2):
        with pytest.raises(BatchExecutionError, match="cancelled-job was cancelled"):
            _run(tmp_path, requests, config={"max_batch_requests": 2})
    assert calls == [["ok", "cancelled"]]
    outcomes = list((tmp_path / "cafe").glob("chunk-*/attempt-*/outcome.json"))
    assert len(outcomes) == 1
    outcome = json.loads(outcomes[0].read_text())
    assert outcome["successes"] == {"ok": {"answer": "ok"}}
    assert outcome["retryable"] == []


def test_local_cancellation_stops_polling_and_preserves_the_job(tmp_path, monkeypatch):
    requests = _requests("active", "queued")
    started = Event()
    cancelled = Event()
    calls = []

    def execute(chunk, config, job_dir):
        custom_id = chunk[0].custom_id
        calls.append(custom_id)
        assert custom_id == "active"
        _manifest(job_dir, "active-batch", "in_progress")
        started.set()
        assert config["_stop_event"].wait(timeout=5)
        assert config["_stop_requested"]()
        raise CancelledError("Operation was cancelled")

    monkeypatch.setattr(resilient, "execute_resilient_job", execute)
    with ThreadPoolExecutor(max_workers=1) as executor:
        run = executor.submit(
            _run,
            tmp_path,
            requests,
            config={"max_batch_requests": 1},
            cancelled=cancelled.is_set,
        )
        assert started.wait(timeout=5)
        cancelled.set()
        with pytest.raises(CancelledError):
            run.result(timeout=5)
    assert calls == ["active"]
    assert len(list((tmp_path / "cafe").glob("chunk-*/attempt-*/manifest.json"))) == 1


@pytest.mark.parametrize("corruption", ["duplicate", "unknown", "missing", "version"])
def test_rejects_inconsistent_plan_before_submission(tmp_path, monkeypatch, corruption):
    requests = _requests("cached", "queued")
    root = tmp_path / "cafe"
    root.mkdir()
    plan = {
        "version": 1,
        "request_ids": ["cached", "queued"],
        "cached": {"cached": {"answer": "cached"}},
        "chunks": [["queued"]],
    }
    if corruption == "duplicate":
        plan["chunks"] = [["queued", "cached"]]
    elif corruption == "unknown":
        plan["chunks"] = [["foreign"]]
    elif corruption == "missing":
        plan["chunks"] = []
    else:
        plan["version"] = 2
    (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(
        resilient,
        "execute_resilient_job",
        lambda *args: pytest.fail("invalid plan was submitted"),
    )
    with pytest.raises(BatchExecutionError, match="resilient batch"):
        _run(tmp_path, requests)


def test_rejects_unknown_submission_before_scheduling_any_batch(tmp_path, monkeypatch):
    requests = _requests("unsubmitted", "ambiguous")
    root = tmp_path / "cafe"
    job_dir = root / "chunk-000001" / "attempt-000000"
    job_dir.mkdir(parents=True)
    (job_dir / "manifest.json").write_text(
        json.dumps({"submission_pending": True}), encoding="utf-8"
    )
    monkeypatch.setattr(
        resilient,
        "execute_resilient_job",
        lambda *args: pytest.fail("ambiguous submission did not stop the scheduler"),
    )
    with pytest.raises(BatchExecutionError, match="submission outcome is unknown"):
        _run(tmp_path, requests, config={"max_batch_requests": 1})
