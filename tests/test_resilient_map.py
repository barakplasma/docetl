"""Map-level acceptance tests for OpenAI-compatible deferred inference."""

import json

import pytest
from diskcache import Cache
from litellm import ModelResponse

from docetl.execution import BatchResult, ExecutionPolicy
from docetl.execution import resilient
from docetl.operations.map import MapOperation
from docetl.operations.utils import api


def _config():
    return {
        "name": "labels",
        "type": "map",
        "prompt": "Classify {{ input.text }}",
        "output": {"schema": {"label": "string"}},
        "execution": {
            "mode": "batch",
            "provider": "openai",
            "max_concurrent_batches": 1,
        },
    }


@pytest.mark.parametrize(
    "options",
    [
        {"max_concurrent_batches": 0},
        {"max_request_retries": -1},
        {"max_batch_requests": 0},
        {"max_batch_bytes": 0},
        {"poll_interval_seconds": -1},
        {"timeout_seconds": 0},
        {"completion_window": ""},
        {"provider_kwargs": {"api_base": ""}},
        {"api_base": "https://wrong-place.example/v1"},
        {"provider_kwargs": {"api_base": "https://host/v1?token=unsafe"}},
        {"max_concurrent_batches": 1, "fallback": "direct", "deadline_seconds": 3},
        {"max_concurrent_batches": 1, "backend": "vllm"},
        {"max_concurrent_batches": 1, "mode": "direct"},
    ],
)
def test_invalid_batch_configuration(options):
    config = _config()
    config["execution"].update(options)
    with pytest.raises(ValueError):
        MapOperation.schema.model_validate(config)


@pytest.mark.parametrize("op_type", ["filter", "reduce"])
def test_map_only(op_type):
    with pytest.raises(ValueError, match="batch map"):
        ExecutionPolicy.from_config(
            {"mode": "batch", "max_request_retries": 1}
        ).resilient_map(op_type)


@pytest.mark.parametrize(
    "options",
    [
        {"manually_fix_errors": True},
        {"flush_partial_results": True},
        {"output": {"schema": {"label": "string"}, "n": 2}},
        {"batch_prompt": "{{ inputs }}"},
        {"agent": True},
        {"retriever": "search"},
        {"calibrate": True},
        {"litellm_completion_kwargs": {"extra_headers": {"X-Key": "sensitive"}}},
        {"litellm_completion_kwargs": {"stream": True}},
        {"validate": [lambda item: True]},
    ],
)
def test_unsupported_map_features(options):
    with pytest.raises(ValueError):
        MapOperation.schema.model_validate({**_config(), **options})


def _body(label):
    return {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "fake-tool",
                            "type": "function",
                            "function": {
                                "name": "send_output",
                                "arguments": json.dumps({"label": label}),
                            },
                        }
                    ],
                },
            }
        ],
    }


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    with Cache(str(tmp_path / "cache")) as cache:
        monkeypatch.setattr(api, "cache", cache)
        yield cache


def test_validate_before_cache_and_resume(
    runner, tmp_path, monkeypatch, isolated_cache
):
    config = _config()
    config.update(
        validate=["output['label'] == output['expected']"], drop_keys=["expected"]
    )
    config["execution"].update(work_dir=str(tmp_path / "work"), max_request_retries=1)
    rows = [{"text": "one", "expected": "A"}, {"text": "one", "expected": "B"}]
    attempts = []

    def job(requests, config, job_dir):
        ids = [r.custom_id for r in requests]
        attempts.append(ids)
        assert requests[0].body["tools"][0]["function"]["strict"]
        if len(attempts) == 1:
            assert len(set(ids)) == 2
            return "completed", [BatchResult(i, _body("A")) for i in ids]
        assert ids == [attempts[0][1]]
        return "completed", [BatchResult(ids[0], _body("B"))]

    monkeypatch.setattr(resilient, "execute_resilient_job", job)
    op = MapOperation(runner, config, "gpt-4o-mini", 1)
    expected = [{"text": "one", "label": "A"}, {"text": "one", "label": "B"}]
    assert op.execute(rows)[0] == expected
    isolated_cache.clear()
    config["execution"].update(max_concurrent_batches=2, max_batch_requests=1)
    assert op.execute(rows) == (expected, 0)
    assert len(attempts) == 2


def test_native_map_reuses_sync_cache(runner, tmp_path, monkeypatch, isolated_cache):
    config = _config()
    config["execution"]["work_dir"] = str(tmp_path / "work")
    rows = [{"text": "first"}]
    monkeypatch.setattr(api, "completion", lambda **kw: ModelResponse(**_body("ok")))
    sync_config = {k: v for k, v in config.items() if k != "execution"}
    result, _ = MapOperation(runner, sync_config, "gpt-4o-mini", 1).execute(rows)
    monkeypatch.setattr(
        resilient, "execute_resilient_job", lambda *args: pytest.fail("cache miss")
    )
    assert MapOperation(runner, config, "gpt-4o-mini", 1).execute(rows) == (result, 0)


def test_prompt_packing_still_uses_one_synchronous_call(
    runner, monkeypatch, isolated_cache
):
    config = _config()
    del config["execution"]
    config.update(batch_prompt="Classify all {{ inputs }}", max_batch_size=2)
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        body = _body("packed")
        function = body["choices"][0]["message"]["tool_calls"][0]["function"]
        function["arguments"] = json.dumps(
            {"results": [{"label": "A"}, {"label": "B"}]}
        )
        return ModelResponse(**body)

    monkeypatch.setattr(api, "completion", completion)
    rows = [{"text": "one"}, {"text": "two"}]
    output, _ = MapOperation(runner, config, "gpt-4o-mini", 2).execute(rows)
    assert output == [{"text": "one", "label": "A"}, {"text": "two", "label": "B"}]
    assert len(calls) == 1
    assert "Classify all" in calls[0]["messages"][-1]["content"]


def test_documented_maps_compile_offline(runner, tmp_path, isolated_cache, monkeypatch):
    from pathlib import Path

    import yaml

    guide = (Path(__file__).parents[1] / "docs/execution/batch.md").read_text()
    section = guide.split("## Resumable OpenAI-compatible map jobs")[1].split(
        "### Limits"
    )[0]
    examples = [
        yaml.safe_load(block.split("```")[0])[0]
        for block in section.split("```yaml")[1:]
    ]
    assert len(examples) == 2
    seen = []

    def job(requests, config, job_dir):
        req = requests[0]
        seen.append(req.body["model"])
        body = _body("ok")
        body["choices"][0]["message"] = {
            "role": "assistant",
            "content": '{"category":"ok"}',
        }
        return "completed", [BatchResult(req.custom_id, body)]

    monkeypatch.setattr(resilient, "execute_resilient_job", job)
    for config in examples:
        config["execution"]["work_dir"] = str(tmp_path / "work")
        op = MapOperation(runner, config, "gpt-4o-mini", 1)
        assert op.execute([{"text": "one"}])[0] == [{"text": "one", "category": "ok"}]
    assert seen == ["gpt-4o-mini", "my-model"]


def test_batch_maps_opt_in_to_resumable_jobs():
    config = _config()
    del config["execution"]["max_concurrent_batches"]
    config["num_retries_on_validate_failure"] = 1
    config["validate"] = ["output['label']"]
    MapOperation.schema.model_validate(config)
    policy = ExecutionPolicy.from_config(config["execution"])
    assert not policy.resilient_map("map")
