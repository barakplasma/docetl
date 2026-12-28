"""Compiled execution replayed from real OpenAI responses, without an API key.

Needs a running aimock (https://github.com/CopilotKit/aimock); CI starts one:

    npx @copilotkit/aimock@1.62.0 --config tests/fixtures/aimock/aimock.json --port 4010
    AIMOCK_URL=http://127.0.0.1:4010 pytest tests/test_aimock_execution.py

To record again after changing a prompt or schema (costs well under a cent):
delete tests/fixtures/aimock/recorded/openai-*.json, export a real OPENAI_API_KEY, then

    python -m tests.test_aimock_execution   # three real provider batches
    npx -p @copilotkit/aimock@1.62.0 llmock --record --port 4010 \\
        --provider-openai https://api.openai.com -f tests/fixtures/aimock
    AIMOCK_URL=http://127.0.0.1:4010 pytest tests/test_aimock_execution.py
    git add -f tests/fixtures/aimock          # *.json is gitignored
"""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
import requests

from docetl.operations.map import MapOperation
from docetl.operations.reduce import ReduceOperation
from docetl.runner import DSLRunner

BATCH_OUTPUT = Path(__file__).parent / "fixtures/aimock/batch_output.jsonl"
RESUMABLE_OUTPUT = BATCH_OUTPUT.with_name("resumable_batch_output.jsonl")
AIMOCK_URL = os.environ.get("AIMOCK_URL")
pytestmark = pytest.mark.skipif(not AIMOCK_URL, reason="needs AIMOCK_URL")


def _runner(**config):
    return DSLRunner(
        {
            "default_model": "openai/gpt-6-luna",
            "bypass_cache": True,
            "operations": [],
            "pipeline": {"steps": [], "output": {"path": "/tmp/out.json"}},
            **config,
        }
    )


@pytest.fixture
def runner(monkeypatch):
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("OPENAI_API_KEY", "test")
    return _runner(default_lm_api_base=f"{AIMOCK_URL}/v1")


def _execute(cls, runner, config, rows, execution=None):
    # gpt-6-luna rejects tool calls in Chat Completions while reasoning is on.
    config = {**config, "litellm_completion_kwargs": {"reasoning_effort": "none"}}
    if execution:
        config["execution"] = execution
    return cls(runner, config, "openai/gpt-6-luna", 4).execute(rows)[0]


MAP = {
    "name": "label",
    "type": "map",
    "prompt": "Is {{ input.item }} a fruit or a vegetable? Answer in one lowercase word.",
    "output": {"schema": {"label": "string"}},
}
ITEMS = [{"item": "apple"}, {"item": "carrot"}]
LABELED = [
    {"item": "apple", "label": "fruit"},
    {"item": "carrot", "label": "vegetable"},
]


def test_direct_map_matches_uncompiled(runner):
    direct = {"mode": "direct", "concurrency": 2}
    assert _execute(MapOperation, runner, MAP, ITEMS) == LABELED
    assert _execute(MapOperation, runner, MAP, ITEMS, direct) == LABELED


def test_direct_reduce_with_string_key_matches_uncompiled(runner):
    config = {
        "name": "total",
        "type": "reduce",
        "reduce_key": "team",
        "prompt": "Add up the scores of team {{ reduce_key.team }}: "
        "{% for row in inputs %}{{ row.n }} {% endfor %}",
        "output": {"schema": {"total": "integer"}},
    }
    rows = [{"team": "red", "n": 1}, {"team": "blue", "n": 2}, {"team": "red", "n": 3}]

    def by_team(output):
        return {row["team"]: row for row in output}

    compiled = by_team(
        _execute(ReduceOperation, runner, config, rows, {"mode": "direct"})
    )
    assert compiled == by_team(_execute(ReduceOperation, runner, config, rows))
    assert {team: row["total"] for team, row in compiled.items()} == {
        "red": 4,
        "blue": 2,
    }


def _batch_count():
    response = requests.get(
        f"{AIMOCK_URL}/v1/batches", params={"limit": 100}, timeout=10
    )
    response.raise_for_status()
    return len(response.json()["data"])


def test_provider_batch_runs_full_lifecycle_and_resumes(runner, tmp_path, monkeypatch):
    # aimock plays the upload/create/poll steps but answers every row with fixed
    # text, so the download returns the output file of a real OpenAI batch.
    recorded = SimpleNamespace(text=BATCH_OUTPUT.read_text())
    monkeypatch.setattr("litellm.file_content", lambda **_: recorded)

    execution = {
        "mode": "batch",
        "poll_interval_seconds": 0,
        "work_dir": str(tmp_path),
    }
    before = _batch_count()
    first = _execute(MapOperation, runner, MAP, ITEMS, execution)
    assert first == LABELED
    assert _batch_count() == before + 1

    # Resume from the recorded job ID alone: no second job may be submitted.
    for output in tmp_path.glob("*/output.jsonl"):
        output.unlink()
    assert _execute(MapOperation, runner, MAP, ITEMS, execution) == first
    assert _batch_count() == before + 1


# One row per job, so two jobs run at the same time.
RESUMABLE = {
    "mode": "batch",
    "max_batch_requests": 1,
    "max_concurrent_batches": 2,
}


def test_resumable_jobs_continue_after_a_crash(runner, tmp_path, monkeypatch):
    # IDs end in the row number; the rest is a hash that covers the server URL.
    recorded = {
        row["custom_id"].rsplit("-", 1)[1]: row
        for row in map(json.loads, RESUMABLE_OUTPUT.read_text().splitlines())
    }
    aimock_file_content = litellm.file_content

    def recorded_file_content(**kwargs):
        lines = aimock_file_content(**kwargs).text.splitlines()
        ids = [json.loads(line)["custom_id"] for line in lines]
        rows = [{**recorded[id.rsplit("-", 1)[1]], "custom_id": id} for id in ids]
        return SimpleNamespace(text="\n".join(map(json.dumps, rows)))

    def crash(**_):
        raise RuntimeError("process died")

    execution = {**RESUMABLE, "poll_interval_seconds": 0, "work_dir": str(tmp_path)}
    before = _batch_count()
    with (
        monkeypatch.context() as patch,
        pytest.raises(RuntimeError, match="process died"),
    ):
        patch.setattr("litellm.file_content", crash)
        _execute(MapOperation, runner, MAP, ITEMS, execution)
    submitted = _batch_count() - before
    assert submitted >= 1

    monkeypatch.setattr("litellm.file_content", recorded_file_content)
    assert _execute(MapOperation, runner, MAP, ITEMS, execution) == LABELED
    assert _batch_count() == before + 2
    # A finished plan replays from disk.
    assert _execute(MapOperation, runner, MAP, ITEMS, execution) == LABELED
    assert _batch_count() == before + 2


def test_missed_deadline_falls_back_to_direct_calls(runner, tmp_path):
    execution = {
        "mode": "batch",
        "poll_interval_seconds": 0.01,
        "deadline_seconds": 1e-9,
        "fallback": "direct",
        "work_dir": str(tmp_path),
    }
    output = _execute(MapOperation, runner, MAP, ITEMS, execution)
    assert output == LABELED


def _record(execution, output):
    with tempfile.TemporaryDirectory() as work_dir:
        execution = {**execution, "poll_interval_seconds": 5, "work_dir": work_dir}
        assert _execute(MapOperation, _runner(), MAP, ITEMS, execution) == LABELED
        files = sorted(Path(work_dir).rglob("output.jsonl"))
        output.write_text("".join(path.read_text() for path in files))


if __name__ == "__main__":  # record the outputs of real provider batches
    _record({"mode": "batch"}, BATCH_OUTPUT)
    _record(RESUMABLE, RESUMABLE_OUTPUT)
