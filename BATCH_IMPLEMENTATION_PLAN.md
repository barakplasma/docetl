# Resumable OpenAI-compatible map jobs

The review baseline is `fecd6d6736fb66f978013f39045a4ac635330bdc` on the contributor's compiled-batch-execution branch. Keep this work local until reviewed.

## Implementation and review sequence

1. Select the native lifecycle for an explicit OpenAI provider batch map without fallback. Validate settings before contacting the gateway. Keep direct, prompt-packed, offline vLLM, filter and reduce execution independent.
2. Render one logical call per row and reuse the existing compiler. Include the effective endpoint, input order, request bodies and validation semantics in execution identity. Assign an opaque prefix and original row ordinal to each request.
3. Under the plan lock, snapshot validated cache hits and immutable chunk membership before any submission. Restore this snapshot before consulting the current cache on restart.
4. Admit existing jobs first, then new chunks within the operation's concurrency limit. Persist upload IDs, submission intent, job IDs and terminal files separately. An ambiguous submission requires reconciliation.
5. Match both result files by ID, reject corrupt envelopes and validate schema and local rules before publishing successes. Retry only retryable IDs through additional batch jobs. Preserve the original row order and the ordinary completed-operation checkpoint.
6. Keep the protocol independent of map semantics through lookup and validation callbacks. Future operators can supply their own logical requests and callbacks. This change adds no agent, judge or reduce scheduling.

## Offline verification

Use the locked virtual environment and a host that permits loopback sockets. No paid inference is needed.

```bash
uv sync --frozen
export LITELLM_LOCAL_MODEL_COST_MAP=True
.venv/bin/python -m pytest -q tests/test_batch_execution.py tests/test_batch_protocol.py \
  tests/test_resilient_*.py tests/test_repository_examples.py \
  tests/test_map_calibration_config.py tests/test_cascade_cache.py
.venv/bin/mkdocs build --strict
git diff --check
```

Review submission counts, retry membership, cache isolation, malformed result handling, process restart, throttling and cancellation. The live compatibility probe is separately gated. See the [user guide](docs/execution/batch.md) and [draft submission](BATCH_DOCUMENTATION_AND_PR.md).

## Local verification record

The combined offline run on the contributor baseline plus these changes passed 129 tests. The single skipped test was the opt-in live gateway probe. The subprocess test observed only retrieval of the same job and its output after restart. Both guide examples compiled against mocked jobs. Ruff lint, the strict MkDocs build and Git whitespace checks passed. The full repository suite includes credential-dependent tests and was outside this offline run.
