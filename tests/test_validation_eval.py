"""Validation rules, output types, prompt limits and reduce order. No API key."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from docetl.operations.reduce import ReduceOperation
from docetl.operations.utils.llm import truncate_messages
from docetl.operations.utils.validation import convert_val, safe_eval
from docetl.runner import DSLRunner


@pytest.mark.parametrize(
    "rule, expected",
    [
        ("any(x > 1 for x in output['a'])", True),
        ("all(x > 1 for x in output['a'])", False),
        ("all(any(y == x for y in output['a']) for x in output['a'])", True),
        ("len(output['a']) == 2", True),
        ("  output['a'] == [1, 2]", True),
    ],
)
def test_safe_eval(rule, expected):
    assert safe_eval(rule, {"a": [1, 2]}) is expected


@pytest.mark.parametrize("rule", ["output['missing'] == 1", "output['a'] ==", "nope()"])
def test_safe_eval_raises_on_a_broken_rule(rule):
    with pytest.raises(Exception):
        safe_eval(rule, {"a": 1})


def test_safe_eval_does_not_expose_python_builtins():
    with pytest.raises(Exception):
        safe_eval("__import__('os').getcwd()", {})


def test_safe_eval_never_sees_another_threads_output():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        with ThreadPoolExecutor(8) as pool:
            passed = pool.map(
                lambda i: safe_eval(f"output['a'] == {i}", {"a": i}), range(4000)
            )
            assert all(passed)
    finally:
        sys.setswitchinterval(interval)


def test_convert_val_parses_nested_types():
    item = convert_val("list[{claim: string, evidence: enum[a, b], at: {x: int}}]")[
        "items"
    ]
    assert item["required"] == ["claim", "evidence", "at"]
    assert item["properties"]["evidence"] == {"type": "string", "enum": ["a", "b"]}
    assert item["properties"]["at"]["properties"] == {"x": {"type": "integer"}}


def test_only_models_with_a_known_limit_are_truncated():
    long = "word " * 200_000
    unknown = truncate_messages([{"role": "user", "content": long}], "openai/custom")
    assert unknown[0]["content"] == long
    known = truncate_messages([{"role": "user", "content": long}], "gpt-4o-mini")
    assert "tokens truncated" in known[0]["content"]


def test_reduce_keeps_group_order(monkeypatch):
    delays = {"slow": 0.2, "medium": 0.1, "fast": 0.0}

    def reduce_group(self, key, group, *_):
        time.sleep(delays[key[0]])
        return {"k": key[0], "summary": "x"}, "prompt", 0.0

    monkeypatch.setattr(ReduceOperation, "_batch_reduce", reduce_group)
    config = {
        "name": "summarize",
        "type": "reduce",
        "reduce_key": "k",
        "prompt": "{{ inputs }}",
        "output": {"schema": {"summary": "string"}},
    }
    runner = DSLRunner(
        {
            "default_model": "gpt-6-luna",
            "operations": [config],
            "pipeline": {
                "steps": [],
                "output": {"type": "file", "path": "unused.json"},
            },
        },
        max_threads=3,
    )
    operation = ReduceOperation(runner, config, "gpt-6-luna", 3)
    output, _ = operation.execute([{"k": key} for key in delays])
    assert [row["k"] for row in output] == ["slow", "medium", "fast"]
