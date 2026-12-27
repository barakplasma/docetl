"""Tests for bugs that type checking exposed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, get_type_hints
from unittest.mock import MagicMock

from docetl.apis.pd_accessors import SemanticAccessor
from docetl.moar.ParetoFrontier import ParetoFrontier
from docetl.operations.utils.api import APIWrapper
from docetl.optimizer import Optimizer
from docetl.optimizers.map_optimizer.utils import generate_and_validate_prompt
from docetl.optimizers.reduce_optimizer import ReduceOptimizer
from docetl.reasoning_optimizer.directives.agent_utils import AgenticDirectiveRunner
from docetl.runner import DSLRunner


def test_pareto_frontier_removed_broken_add_plan() -> None:
    assert not hasattr(ParetoFrontier, "add_plan")
    assert hasattr(ParetoFrontier, "add_plan_f1")
    assert hasattr(ParetoFrontier, "update_pareto_frontier_HV")


def test_reduce_optimizer_should_use_map_without_self_default_model() -> None:
    """ReduceOptimizer._should_use_map must not raise AttributeError on self.default_model."""
    fake_llm = MagicMock()
    fake_llm.generate_rewrite.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content={
                        "preprocessing_needed": False,
                        "rationale": "not needed",
                        "suggested_steps": "",
                    }
                )
            )
        ]
    )
    fake_runner = SimpleNamespace(
        config={"default_model": "gpt-4o-mini"},
        console=MagicMock(),
        optimizer=SimpleNamespace(llm_client=fake_llm),
        max_threads=1,
        status=None,
    )
    optimizer = ReduceOptimizer(runner=fake_runner, run_operation=MagicMock())
    assert not hasattr(optimizer, "default_model")

    needed, suggested_steps = optimizer._should_use_map(
        op_config={
            "prompt": "Summarize {{ inputs }}",
            "reduce_key": "k",
        },
        input_data=[{"k": "v", "text": "hello"}],
    )
    assert needed is False
    assert suggested_steps == ""
    assert fake_llm.generate_rewrite.call_args.kwargs["model"] == "gpt-4o-mini"


def test_pd_accessors_optional_annotations_are_explicit() -> None:
    for method in (SemanticAccessor.map, SemanticAccessor.reduce, SemanticAccessor.agg):
        hints = get_type_hints(method)
        assert hints["output"] == (dict[str, Any] | None)
        assert hints["output_schema"] == (dict[str, Any] | None)


def test_agentic_directive_runner_validation_func_annotation_is_valid() -> None:
    hints = get_type_hints(AgenticDirectiveRunner.__init__)
    assert hints["validation_func"] == (Callable | None)


def _reply(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_generated_prompt_with_broken_jinja_is_retried() -> None:
    llm = MagicMock()
    good = {"combine_prompt": "Merge {{ inputs }}"}
    llm.generate_rewrite.side_effect = [
        _reply(json.dumps({"combine_prompt": "Merge {% for x in inputs %}"})),
        _reply(json.dumps(good)),
    ]
    assert generate_and_validate_prompt(llm, "p", "s", {}, MagicMock()) == good
    assert llm.generate_rewrite.call_count == 2


def test_reset_env_reaches_child_processes(monkeypatch) -> None:
    monkeypatch.setenv("DOCETL_TEST_KEPT", "before")
    runner = SimpleNamespace(_original_env=os.environ.copy())
    monkeypatch.setenv("DOCETL_TEST_KEPT", "after")
    monkeypatch.setenv("DOCETL_TEST_ADDED", "1")
    environ = os.environ
    DSLRunner.reset_env(runner)
    assert os.environ is environ
    code = "import os; print(os.getenv('DOCETL_TEST_KEPT'), os.getenv('DOCETL_TEST_ADDED'))"
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert child.stdout.split() == ["before", "None"]


def test_should_optimize_resolve_returns_rows(monkeypatch) -> None:
    rows = [{"name": "a"}, {"name": "b"}]
    node = SimpleNamespace(
        config={"type": "resolve"},
        children=[
            SimpleNamespace(config={"type": "scan"}, next=lambda **_: (rows, 0.0, ""))
        ],
    )
    monkeypatch.setattr(
        "docetl.optimizer.JoinOptimizer",
        lambda *a, **k: SimpleNamespace(should_optimize=lambda data: (True, "dedupe")),
    )
    optimizer = Optimizer.__new__(Optimizer)
    optimizer.runner = MagicMock(op_container_map={"s/r": node}, total_cost=0.0)
    optimizer.llm_client = MagicMock(total_cost=0.0)
    optimizer.config = {}
    optimizer.console = MagicMock()
    optimizer.captured_output = MagicMock()
    optimizer._insert_empty_resolve_operations = MagicMock()
    result = optimizer.should_optimize("s", "r")
    assert result[:3] == ("dedupe", rows, [])


def test_deepseek_r1_unwraps_nested_duplicate_keys_in_every_field() -> None:
    content = json.dumps({"a": {"a": 1}, "b": 2})
    message = SimpleNamespace(content=content, tool_calls=None)
    response = SimpleNamespace(
        model="deepseek-r1",
        choices=[SimpleNamespace(finish_reason="stop", message=message)],
    )
    parsed = APIWrapper(MagicMock()).parse_llm_response(
        response, {"a": "int", "b": "int"}, use_structured_output=True
    )
    assert parsed == [{"a": 1, "b": 2}]
