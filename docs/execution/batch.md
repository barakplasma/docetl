# Deferred Batch Execution

DocETL normally sends each LLM request immediately from a per-row thread pool.
Adding an `execution` block to a map or reduce operation routes the same
requests through a small execution compiler instead: the operation renders its
prompts into provider-neutral logical requests, and the configured policy
decides whether they run as concurrent direct calls, as a hosted provider
Batch job, or as an offline `vllm run-batch` job.

![Prompts that miss the cache become one execution plan, which runs as direct calls, a provider batch job, or an offline vLLM run. Provider job IDs are saved to disk so a rerun resumes them, and a missed deadline falls back to direct calls. Results are matched by custom_id and parsed.](../assets/batch-execution.svg)

Caching, schema parsing, and operation semantics sit above this boundary, so
changing the physical target does not change prompts or result parsing.
Omitting `execution` leaves the operation on DocETL's original direct path,
unchanged.

This is different from `batch_prompt`:

| Feature | What is batched | LLM requests |
| --- | --- | --- |
| Ordinary map | Concurrent immediate calls | One request per row |
| `batch_prompt` | Several input rows inside one prompt | One request per group of rows |
| `execution.mode: batch` | The execution schedule | One request per row across one or more jobs |

Native provider execution preserves row-level prompts and output parsing while moving
execution out of the per-row thread pool — for example onto a provider Batch
API, where OpenAI sells the same tokens at a 50% discount in exchange for a
completion window of up to 24 hours.

## Direct execution through the compiler

Explicit direct mode runs the compiled requests with ordinary concurrent
LiteLLM completions. It is useful for testing an operation's compiled requests
cheaply before moving a high-volume operation to a batch backend.

=== "YAML"

    ```yaml
    - name: extract_facts
      type: map
      model: gpt-6-luna
      prompt: "Extract facts from {{ input.text }}"
      output:
        schema:
          facts: list[str]
      execution:
        mode: direct
        concurrency: 20
    ```

=== "Python"

    ```python
    facts = (
        docetl.read_json("documents.json")
        .map(
            prompt="Extract facts from {{ input.text }}",
            output={"schema": {"facts": "list[str]"}},
            model="gpt-6-luna",
            execution={"mode": "direct", "concurrency": 20},
        )
        .collect()
    )
    ```

## Hosted provider batches through LiteLLM

DocETL uses LiteLLM's Files and Batches abstraction for the hosted job
lifecycle. LiteLLM currently documents Batch support for OpenAI, Azure OpenAI,
Vertex AI, Bedrock, and hosted vLLM. This is a smaller set than the providers
supported by ordinary LiteLLM completions.

=== "YAML"

    ```yaml
    - name: classify_documents
      type: map
      model: openai/gpt-6-luna
      litellm_completion_kwargs:
        reasoning_effort: none
      prompt: "Classify this document: {{ input.text }}"
      output:
        schema:
          category: string
      execution:
        mode: batch
        backend: litellm
        provider: openai # optional when it can be inferred from model
        completion_window: 24h
        poll_interval_seconds: 30
    ```

=== "Python"

    ```python
    results = (
        docetl.read_json("documents.json")
        .map(
            prompt="Classify this document: {{ input.text }}",
            output={"schema": {"category": "string"}},
            model="openai/gpt-6-luna",
            litellm_completion_kwargs={"reasoning_effort": "none"},
            execution={
                "mode": "batch",
                "backend": "litellm",
                "provider": "openai",
                "completion_window": "24h",
                "poll_interval_seconds": 30,
            },
        )
        .collect()
    )
    ```

`reasoning_effort: none` is needed for `gpt-6-luna`: batch rows use OpenAI's Chat
Completions endpoint, where that model rejects tool calls while reasoning is on.
Without it, every row in the batch fails.

DocETL infers the provider adapter from a normal LiteLLM model string, so for
supported providers changing `openai/gpt-6-luna` to a model such as
`vertex_ai/gemini-...` is enough. Set `provider` explicitly when using a model
alias or custom routing. If you use a LiteLLM model alias for multi-account
routing, set `routing_model` in the execution block as well.

For the hosted OpenAI endpoint, DocETL applies the published 0.5 batch price multiplier to its estimated
cost only when `provider: openai`. Other providers set their own batch pricing
and lifecycle rules, so set `cost_multiplier` explicitly if you want the
estimated cost to reflect them.

Provider batches are split at 50,000 requests or 200 MB by default, matching
OpenAI's per-batch limits. Set `max_batch_requests` or `max_batch_bytes` to a
smaller provider-specific limit when needed.

## Resumable OpenAI-compatible map jobs

Set `max_concurrent_batches` or `max_request_retries` on an independent text map with `mode: batch` to select this lifecycle. It is for large or costly jobs: DocETL records each submission before sending it, so a crash never pays for the same job twice, and it can keep several jobs in flight. The runner waits for output while the provider schedules the work asynchronously. You can stop and restart the runner. The native path never calls synchronous inference.

### OpenAI

Set `OPENAI_API_KEY` in the process environment. This example submits at most two outstanding jobs.

```yaml
- name: classify_documents
  type: map
  model: openai/gpt-4o-mini
  prompt: "Classify this document: {{ input.text }}"
  output:
    mode: structured_output
    schema:
      category: string
  execution:
    mode: batch
    backend: litellm
    provider: openai
    max_batch_requests: 10000
    max_concurrent_batches: 2
    completion_window: 24h
    poll_interval_seconds: 30
    max_request_retries: 2
    work_dir: .docetl/batches
```

### OpenShift AI with llm-d Batch Gateway

Use an authenticated batch ingress. Replace the example host and model with your deployment's values. The `openai/` prefix selects the protocol adapter. The JSONL request carries the remaining model name.

```yaml
- name: classify_documents
  type: map
  model: openai/my-model
  prompt: "Classify this document: {{ input.text }}"
  output:
    mode: structured_output
    schema:
      category: string
  execution:
    mode: batch
    backend: litellm
    provider: openai
    provider_kwargs:
      api_base: https://batch.example.internal/v1
    max_batch_requests: 500
    max_concurrent_batches: 1
    completion_window: 24h
    poll_interval_seconds: 60
    max_request_retries: 2
    cost_multiplier: 0
    work_dir: /data/docetl/batches
```

Supply the gateway bearer credential through `OPENAI_API_KEY` in a dedicated process environment or inject `provider_kwargs.api_key` at runtime. Keep credentials out of YAML. Use the [gateway's trusted authentication proxy](https://github.com/llm-d/llm-d-batch-gateway/blob/main/docs/guides/security.md) for tenant identity. Confirm the model supports JSON schema output or use DocETL's default function mode with a model that supports `send_output`.

The client uploads to `/v1/files`, submits to `/v1/batches`, polls the batch ID and downloads both available result files. Each JSONL row targets `/v1/chat/completions`. A custom endpoint defaults to a cost multiplier of 1. Set 0 to disable estimated model costs on private infrastructure.

### Limits and validation

- Jobs are limited to 50,000 requests and 200,000,000 encoded bytes by default. Lower these with `max_batch_requests` and `max_batch_bytes`. A single oversized row fails before submission.
- `max_concurrent_batches` defaults to 1 per execution plan. Other pipelines can submit their own jobs. The provider controls token admission. The ordinary per-call limiter applies to synchronous inference.
- `completion_window` defaults to `24h`. Use a window supported by your gateway. Polling defaults to 30 seconds. An optional positive `timeout_seconds` bounds local waiting for a job and leaves its remote ID available to resume.
- Without either option, batch maps behave as described in the rest of this page, whichever provider they name.
- Use one choice per row. Local string expressions under `validate` run against merged output. The native path rejects interactive repair, callable rules, retrieval, calibration, agents, gleaning, PDF input, prompt packing and routing fallbacks. Use `max_request_retries` for schema or validation failures. The separate deadline fallback mode cannot be combined with these scheduling options.

### Restart and failure recovery

Use a persistent, access-controlled `work_dir` with POSIX locking. The files contain prompts and model responses. Keep separate tenants in separate working directories and response caches. Pipeline checkpoints under `intermediate_dir` still represent completed operations.

Finish any active job of a map before adding these options to it. The two lifecycles store jobs in different layouts, so neither resumes the other's.

Rerun the same input and operation with the same work directory. The plan records original positions, validated cache hits and chunk membership. Cache eviction, changing the polling interval or adjusting the concurrency limit does not repartition submitted requests. Changing chunk sizes affects new plans. Bypassing the response cache still permits job recovery.

DocETL records each upload and job ID, restores results by `custom_id` and checkpoints each attempt. It retries transient failures, invalid output and unfinished expired rows in new batch jobs, up to two additional attempts by default. Set `max_request_retries: 0` to disable resubmission. HTTP 429 responses use bounded transport retries and honor `Retry-After`. Duplicate, foreign or corrupt results stop execution. Permanent or exhausted rows fail the map unless `skip_on_error` is set. Explicit remote cancellation preserves available successes and stops automatic submission.

If the process loses a submission acknowledgement, `submission_pending` remains set in the attempt's `manifest.json`. Stop other runners and match `input_file_id` against the provider's jobs. Back up the manifest. For a confirmed match, record its `batch_id` and set `submission_pending` to false. Remove the `submission_pending` key entirely without a job ID only if the provider confirms it rejected the request. If uncertain, leave the plan stopped. Deleting the directory can cause duplicate work.

### Optional live compatibility probe

Set `DOCETL_BATCH_E2E=1`, `DOCETL_BATCH_API_BASE`, `DOCETL_BATCH_MODEL` and `DOCETL_BATCH_API_KEY` for a test deployment. Run `pytest tests/test_resilient_gateway.py -k test_live`. This sends real requests and may incur charges. The default suite uses a local HTTP server.

## Offline batches with vLLM

The vLLM backend writes the same JSONL requests and invokes `vllm run-batch`
as a subprocess. This is useful for an ephemeral GPU worker: start the worker,
load the model once, process the dataset, write the results, and shut the
worker down.

=== "YAML"

    ```yaml
    - name: classify_documents
      type: map
      model: Qwen/Qwen3-8B
      prompt: "Classify this document: {{ input.text }}"
      output:
        schema:
          category: string
      execution:
        mode: batch
        backend: vllm
        model: Qwen/Qwen3-8B
        request_defaults:
          max_tokens: 512
          min_tokens: 1
        engine_args:
          tensor_parallel_size: 2
          gpu_memory_utilization: 0.9
          max_model_len: 4096
          max_num_seqs: 256
          enforce_eager: false
    ```

=== "Python"

    ```python
    results = (
        docetl.read_json("documents.json")
        .map(
            prompt="Classify this document: {{ input.text }}",
            output={"schema": {"category": "string"}},
            model="Qwen/Qwen3-8B",
            execution={
                "mode": "batch",
                "backend": "vllm",
                "model": "Qwen/Qwen3-8B",
                "request_defaults": {"max_tokens": 512, "min_tokens": 1},
                "engine_args": {
                    "tensor_parallel_size": 2,
                    "gpu_memory_utilization": 0.9,
                    "max_model_len": 4096,
                },
            },
        )
        .collect()
    )
    ```

`request_defaults` become fields in each request body. `engine_args` become
vLLM CLI flags by converting underscores to hyphens; for example,
`tensor_parallel_size` becomes `--tensor-parallel-size`. Use vLLM's own option
names (`max_model_len`, not `max_model_length`). A false boolean is omitted,
while a true boolean becomes a flag.

An always-on vLLM or SGLang OpenAI-compatible server can already be used for
ordinary DocETL calls through LiteLLM. That provides continuous batching inside
the server, but it is not a durable offline job and does not start or stop GPU
capacity. Use the vLLM backend above when the job lifecycle is the objective.

## Durability and ordering for other compiled jobs

DocETL writes batch artifacts under `.docetl/batches/<job-hash>/` by default:

- `input.jsonl` contains the compiled requests.
- `manifest.json` records a hosted provider batch ID.
- `output.jsonl` and `errors.jsonl` contain downloaded results.

After the provider job ID has been written to the manifest, rerunning the same
operation resumes that job instead of submitting (and paying for) a duplicate.
Completed outputs are reused locally, and if collection stops between
downloading the provider's success and error files, the next run retrieves the
same job and completes the checkpoint. The command-line runner currently waits
synchronously after submitting a job, but because the job identity and inputs
are durable, stopping the pipeline mid-wait is safe.

Rerunning after a failure submits only what is missing. Rows that the provider
rejected, and rows left unprocessed when a job failed, expired or was cancelled,
go into a new job under `<job-hash>/retry/`. Rows that succeeded are not paid for
twice.

Provider output order is not trusted; DocETL joins responses to inputs by
`custom_id` and restores input order.

Identical runners that share the same POSIX `work_dir` are serialized with a
per-job advisory file lock, including when they are separate processes. Use a
filesystem with working advisory-lock semantics when several machines share
the directory; an object-store mount is not automatically a distributed lock.
Use `work_dir` to put these artifacts on persistent storage when the process
or node filesystem is ephemeral.

Outside resumable maps, one narrow window remains: if the process dies after a provider accepts a job
but before the returned job ID reaches the manifest, a rerun cannot discover
the unrecorded job and may submit another. Closing it would require provider
idempotency support or an external job registry, so DocETL promises resume
after manifest publication rather than exactly-once submission across two
systems.

### Deadline fallback

For a background job with a hard application deadline, a provider batch can
fall back to the ordinary direct API:

=== "YAML"

    ```yaml
    - name: classify_documents
      type: map
      model: openai/gpt-6-luna
      litellm_completion_kwargs:
        reasoning_effort: none
      prompt: "Classify this document: {{ input.text }}"
      output:
        schema:
          category: string
      execution:
        mode: batch
        backend: litellm
        provider: openai
        deadline_seconds: 5400
        fallback:
          mode: direct
          concurrency: 50
          direct_kwargs: {} # optional direct-provider client settings
    ```

=== "Python"

    ```python
    results = (
        docetl.read_json("documents.json")
        .map(
            prompt="Classify this document: {{ input.text }}",
            output={"schema": {"category": "string"}},
            model="openai/gpt-6-luna",
            litellm_completion_kwargs={"reasoning_effort": "none"},
            execution={
                "mode": "batch",
                "backend": "litellm",
                "provider": "openai",
                "deadline_seconds": 5400,
                "fallback": {"mode": "direct", "concurrency": 50},
            },
        )
        .collect()
    )
    ```

DocETL atomically records which side won — provider batch or direct — for the
plan. Once the direct fallback wins, a late batch result is never published,
and successful direct results are persisted and replayed on a rerun, so the
fallback cannot produce duplicate outputs. Provider-side cancellation is not
assumed to be reliable; correctness comes from the recorded winner, not from
cancelling the job.

## Batches and dependent operations

A compiled plan holds one set of independent requests. Anything that depends
on a result — a local transform, a downstream operation — starts a new plan
after the current one completes. A `map -> filter -> map` pipeline in batch
mode therefore submits three provider jobs in sequence.

Simple `reduce` is supported because grouping happens locally before any model
call: the compiled plan holds one request per group.

=== "YAML"

    ```yaml
    - name: summarize_accounts
      type: reduce
      reduce_key: account_id
      prompt: "Summarize these events for the account: {{ inputs }}"
      output:
        schema:
          summary: string
      execution:
        mode: batch
        backend: litellm
    ```

=== "Python"

    ```python
    summaries = (
        docetl.read_json("events.json")
        .reduce(
            reduce_key="account_id",
            prompt="Summarize these events for the account: {{ inputs }}",
            output={"schema": {"summary": "string"}},
            model="openai/gpt-6-luna",
            litellm_completion_kwargs={"reasoning_effort": "none"},
            execution={"mode": "batch", "backend": "litellm"},
        )
        .collect()
    )
    ```

### Validation retries

`validate` works with deferred execution in `map`, `filter` and `reduce`. When
the results arrive, DocETL checks each output against its schema and rules. All
rejected rows go into one follow-up job, with the rejected answer and the rules
added to each prompt. This repeats up to `num_retries_on_validate_failure` times
(2 by default), so with a hosted provider each retry is another batch to wait for.
`deadline_seconds`, when set, applies to each of these jobs separately.

A row that is still invalid fails the operation, or is dropped with
`skip_on_error: true`. Valid rows stay cached, invalid answers never do, and a
rerun asks for the invalid rows afresh.

### Fold and merge

Fold/merge reduce is rejected because each fold round depends on the previous
round's output. Supporting it means compiling one plan per round, which the
executor contract already allows a future pass to do.

## Current compatibility

Compiled execution currently covers independent `map` calls, the non-cascade
`filter` path, and single-round `reduce` groups. It supports DocETL's
tool-call and structured-output modes, caching, retrieval context,
observability, validation retries, and `skip_on_error`.

Features that create dependent follow-up calls are rejected at validation
rather than silently changing semantics: agents, gleaning, calibration, cascades, decision-model filters, and fold/merge reduce.
`batch_prompt` and PDF inputs are also not yet combined with deferred execution, and a filter `limit` is
rejected because DocETL cannot know which rows pass until the full batch has
run.

Compiled requests go to the operation's own `api_base`, or to
`default_lm_api_base` when that is set; `provider_kwargs` overrides both for a
provider batch. `fallback_models` are not used by compiled execution.
