"""Durable scheduling for independent requests sent to provider batches."""

from __future__ import annotations

import json
import logging
import re
from asyncio import CancelledError
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from threading import Event
from typing import Any

from .batch import (
    TERMINAL_BATCH_STATES,
    BatchExecutionError,
    BatchRequest,
    BatchResult,
    _job_lock,
    atomic_write,
    execute_resilient_job,
    partition_batch_requests,
)

_logger = logging.getLogger(__name__)
_PLAN_VERSION = 1
_TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504, 529}
_TRANSIENT_CODES = {
    "batch_expired",
    "expired",
    "internal_error",
    "internal_server_error",
    "model_overloaded",
    "overloaded",
    "rate_limit_exceeded",
    "request_timeout",
    "server_error",
    "service_unavailable",
    "timeout",
    "too_many_requests",
}
_PERMANENT_CODES = {
    "cancelled",
    "canceled",
    "insufficient_quota",
    "invalid_api_key",
    "invalid_request",
    "invalid_request_error",
    "permission_denied",
}


@dataclass(frozen=True)
class _Attempt:
    chunk_dir: Path
    number: int
    request_ids: list[str]

    @property
    def job_dir(self) -> Path:
        return self.chunk_dir / f"attempt-{self.number:06d}"

    def retry(self, request_ids: list[str]) -> _Attempt:
        return _Attempt(self.chunk_dir, self.number + 1, request_ids)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BatchExecutionError(
            f"Invalid resilient batch checkpoint {path.name}"
        ) from exc
    if not isinstance(payload, dict):
        raise BatchExecutionError(f"Invalid resilient batch checkpoint {path.name}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write(path, json.dumps(payload, sort_keys=True) + "\n")


def _load_plan(
    path: Path,
    requests: list[BatchRequest],
    config: dict[str, Any],
    lookup: Callable[[str], dict[str, Any] | None],
) -> dict[str, Any]:
    request_ids = [request.custom_id for request in requests]
    if path.exists():
        plan = _read_json(path)
        if plan.get("version") != _PLAN_VERSION:
            raise BatchExecutionError("Unsupported resilient batch checkpoint version")
        if plan.get("request_ids") != request_ids:
            raise BatchExecutionError(
                "Resilient batch checkpoint has different requests"
            )
        cached = plan.get("cached")
        chunks = plan.get("chunks")
        if (
            not isinstance(cached, dict)
            or not all(isinstance(body, dict) for body in cached.values())
            or not isinstance(chunks, list)
            or not all(isinstance(chunk, list) and chunk for chunk in chunks)
        ):
            raise BatchExecutionError("Invalid resilient batch plan partition")
        partition = [*cached, *chain.from_iterable(chunks)]
        if (
            not all(isinstance(request_id, str) for request_id in partition)
            or len(partition) != len(request_ids)
            or set(partition) != set(request_ids)
        ):
            raise BatchExecutionError("Invalid resilient batch plan partition")
        return plan

    cached = {}
    misses = []
    for request in requests:
        body = lookup(request.custom_id)
        if body is None:
            misses.append(request)
        else:
            cached[request.custom_id] = body
    max_bytes = config.get("max_batch_bytes", 200_000_000)
    chunks = partition_batch_requests(
        misses,
        max_requests=int(config.get("max_batch_requests", 50_000)),
        max_bytes=int(max_bytes) if max_bytes is not None else None,
    )
    plan = {
        "version": _PLAN_VERSION,
        "request_ids": request_ids,
        "cached": cached,
        "chunks": [[request.custom_id for request in chunk] for chunk in chunks],
    }
    _write_json(path, plan)
    return plan


def _manifest(attempt: _Attempt) -> dict[str, Any]:
    path = attempt.job_dir / "manifest.json"
    if not path.exists():
        return {}
    manifest = _read_json(path)
    submission_pending = manifest.get("submission_pending", False)
    if submission_pending is True:
        raise BatchExecutionError(
            f"Provider batch submission outcome is unknown at {path}; "
            "reconcile the provider job before resuming"
        )
    if not isinstance(submission_pending, bool) or (
        "status" in manifest and not isinstance(manifest["status"], str)
    ):
        raise BatchExecutionError(f"Invalid provider batch manifest at {path}")
    return manifest


def _job_label(attempt: _Attempt) -> str:
    job_id = _manifest(attempt).get("batch_id")
    if isinstance(job_id, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", job_id):
        return job_id
    return f"{attempt.chunk_dir.name}/{attempt.job_dir.name}"


def _remote_cancelled(attempt: _Attempt) -> BatchExecutionError:
    return BatchExecutionError(f"Provider batch {_job_label(attempt)} was cancelled")


def _pending_attempts(
    root: Path,
    chunks: list[list[str]],
    successes: dict[str, dict[str, Any]],
    max_retries: int,
) -> deque[_Attempt]:
    active = []
    terminal = []
    unsubmitted = []
    cancelled_jobs = []
    for index, request_ids in enumerate(chunks):
        attempt = _Attempt(root / f"chunk-{index:06d}", 0, request_ids)
        while attempt.request_ids:
            manifest = _manifest(attempt)
            outcome_path = attempt.job_dir / "outcome.json"
            if outcome_path.exists():
                outcome = _read_json(outcome_path)
                collected = outcome.get("successes")
                retryable = outcome.get("retryable")
                if (
                    not isinstance(collected, dict)
                    or not all(isinstance(body, dict) for body in collected.values())
                    or not isinstance(retryable, list)
                    or not all(isinstance(request_id, str) for request_id in retryable)
                    or not set(collected).isdisjoint(retryable)
                    or len(set(retryable)) != len(retryable)
                    or not (collected.keys() | set(retryable))
                    <= set(attempt.request_ids)
                    or outcome.get("status") not in TERMINAL_BATCH_STATES
                ):
                    raise BatchExecutionError("Invalid resilient batch attempt outcome")
                successes.update(collected)
                if outcome["status"] == "cancelled":
                    raise _remote_cancelled(attempt)
                # A persisted outcome is the source of retry membership, even
                # when cache entries or concurrency change between runs.
                attempt = attempt.retry(retryable)
                continue

            if manifest.get("batch_id"):
                status = manifest.get("status")
                if status == "cancelled":
                    cancelled_jobs.append(attempt)
                elif status in TERMINAL_BATCH_STATES:
                    terminal.append(attempt)
                else:
                    active.append(attempt)
            elif attempt.number <= max_retries:
                unsubmitted.append(attempt)
            break
    # Poll known active jobs before opening new slots. A terminal cancellation
    # still needs collection, but precludes scheduling unsubmitted attempts.
    return deque(cancelled_jobs or [*active, *terminal, *unsubmitted])


def _can_retry(result: BatchResult) -> bool:
    error = result.error
    if error is None and isinstance(result.body, dict):
        error = result.body.get("error")
    code = (
        (error.get("code") or error.get("type")) if isinstance(error, dict) else error
    )
    code = code.lower() if isinstance(code, str) else None
    if code in _PERMANENT_CODES:
        return False
    status_code = result.status_code
    if status_code is not None and status_code >= 400:
        return status_code in _TRANSIENT_STATUS_CODES
    return code in _TRANSIENT_CODES


def _record_outcome(
    attempt: _Attempt,
    status: str,
    results: list[BatchResult],
    accept: Callable[[str, dict[str, Any]], bool],
    successes: dict[str, dict[str, Any]],
) -> list[str]:
    if (
        status not in TERMINAL_BATCH_STATES
        or len(results) != len(attempt.request_ids)
        or {result.custom_id for result in results} != set(attempt.request_ids)
    ):
        raise BatchExecutionError("Invalid resilient batch attempt results")
    collected = {}
    retryable = []
    for result in results:
        body = result.body
        successful_status = (
            result.status_code is None or 200 <= result.status_code < 300
        )
        if result.error is None and successful_status and isinstance(body, dict):
            if accept(result.custom_id, body):
                collected[result.custom_id] = body
                continue
        if status != "cancelled" and (
            _can_retry(result) or (result.error is None and successful_status)
        ):
            retryable.append(result.custom_id)

    _write_json(
        attempt.job_dir / "outcome.json",
        {"status": status, "successes": collected, "retryable": retryable},
    )
    successes.update(collected)
    _logger.info(
        "Batch job %s ended with status %s, %d successful, %d retryable, "
        "and %d failed rows",
        _job_label(attempt),
        status,
        len(collected),
        len(retryable),
        len(results) - len(collected) - len(retryable),
    )
    return retryable


def run_resilient(
    requests: list[BatchRequest],
    config: dict[str, Any],
    *,
    identity: str,
    lookup: Callable[[str], dict[str, Any] | None],
    accept: Callable[[str, dict[str, Any]], bool],
    cancelled: Callable[[], bool],
) -> dict[str, dict[str, Any]]:
    """Return successful raw bodies, recovering prior submissions for this plan."""
    if cancelled():
        raise CancelledError("Operation was cancelled")
    if not requests:
        return {}
    by_id = {request.custom_id: request for request in requests}
    if len(by_id) != len(requests):
        raise ValueError("Batch request custom_id values must be unique")
    if len({request.url for request in requests}) != 1:
        raise ValueError("A batch may target only one endpoint")
    concurrency = int(config.get("max_concurrent_batches", 1))
    max_retries = int(config.get("max_request_retries", 2))
    if concurrency < 1 or max_retries < 0:
        raise ValueError(
            "execution.max_concurrent_batches must be positive and "
            "execution.max_request_retries must be nonnegative"
        )

    root = Path(config.get("work_dir", ".docetl/batches")) / identity
    with _job_lock(root):
        if cancelled():
            raise CancelledError("Operation was cancelled")
        plan = _load_plan(root / "plan.json", requests, config, lookup)
        successes = dict(plan["cached"])
        _logger.info(
            "Resilient batch plan has %d cache hits across %d requested rows",
            len(successes),
            len(requests),
        )
        pending = _pending_attempts(root, plan["chunks"], successes, max_retries)
        _run_pending(
            pending,
            by_id,
            config,
            concurrency,
            max_retries,
            accept,
            cancelled,
            successes,
        )
    if cancelled():
        raise CancelledError("Operation was cancelled")
    return successes


def _run_pending(
    pending: deque[_Attempt],
    requests: dict[str, BatchRequest],
    config: dict[str, Any],
    concurrency: int,
    max_retries: int,
    accept: Callable[[str, dict[str, Any]], bool],
    cancelled: Callable[[], bool],
    successes: dict[str, dict[str, Any]],
) -> None:
    if not pending:
        return
    stop_event = Event()
    worker_config = {
        **config,
        "_stop_event": stop_event,
        "_stop_requested": lambda: stop_event.is_set() or cancelled(),
    }
    running: dict[Future[tuple[str, list[BatchResult]]], _Attempt] = {}
    failure: Exception | CancelledError | None = None
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        try:
            while pending or running:
                if failure is None and cancelled():
                    failure = CancelledError("Operation was cancelled")
                    stop_event.set()
                while failure is None and pending and len(running) < concurrency:
                    attempt = pending.popleft()
                    _logger.info(
                        "Scheduling batch %s attempt %d for %d rows",
                        attempt.chunk_dir.name,
                        attempt.number + 1,
                        len(attempt.request_ids),
                    )
                    future = executor.submit(
                        execute_resilient_job,
                        [requests[request_id] for request_id in attempt.request_ids],
                        worker_config,
                        attempt.job_dir,
                    )
                    running[future] = attempt
                if not running:
                    break

                completed, _ = wait(running, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in completed:
                    attempt = running.pop(future)
                    try:
                        status, results = future.result()
                    except (Exception, CancelledError) as exc:
                        if failure is None:
                            failure = exc
                        stop_event.set()
                        continue
                    retryable = _record_outcome(
                        attempt, status, results, accept, successes
                    )
                    if status == "cancelled":
                        if failure is None:
                            failure = _remote_cancelled(attempt)
                        stop_event.set()
                    elif retryable:
                        if attempt.number < max_retries:
                            pending.append(attempt.retry(retryable))
                        else:
                            _logger.warning(
                                "Batch job %s exhausted request retries for %d row(s)",
                                _job_label(attempt),
                                len(retryable),
                            )
        finally:
            stop_event.set()
    if failure is not None:
        raise failure
