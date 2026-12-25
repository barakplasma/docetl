# Native Batch API research

The local implementation starts at [PR #511, revision fecd6d6](https://github.com/agyaatcoder/docetl/tree/fecd6d6736fb66f978013f39045a4ac635330bdc). Compare the incremental changes against that revision. The upstream reference reviewed was [a01389b](https://github.com/ucbepic/docetl/tree/a01389b924eba0958f15a4a1601b44cd3b14c0d6). See [issue #20](https://github.com/ucbepic/docetl/issues/20), [earlier PR #508](https://github.com/ucbepic/docetl/pull/508), and [PR #511](https://github.com/ucbepic/docetl/pull/511).

## What already exists

- [Map](https://github.com/ucbepic/docetl/blob/main/docetl/operations/map.py) normally runs independent completions in a thread pool. Its optional `batch_prompt` combines documents in one prompt. Both paths can use immediate per-row calls.
- The [API wrapper](https://github.com/ucbepic/docetl/blob/main/docetl/operations/utils/api.py) handles parsing, logical response caching, synchronous rate limits and the Agents SDK. Dependent agent rounds require a different scheduling policy.
- DocETL's [pipeline checkpoints](https://github.com/ucbepic/docetl/blob/main/docetl/checkpoint.py) record completed operations. A running provider job needs an earlier checkpoint to survive process termination.
- The contributor branch already compiles logical requests, partitions UTF-8 JSONL, persists provider IDs, locks job directories and restores result order. It includes a broader set of backends and an explicit deadline fallback.

## Decisions

Reuse the contributor's compiler and LiteLLM's [Files](https://github.com/BerriAI/litellm/blob/main/litellm/files/main.py) and [Batches](https://github.com/BerriAI/litellm/blob/main/litellm/batches/main.py) calls. The locked environment uses LiteLLM 1.89.0. The original branch passed 45 offline batch tests before the change. No new runtime dependency is needed.

[OpenAI's protocol](https://platform.openai.com/docs/guides/batch) identifies independent requests by custom ID and can return separate output and error files. The [llm-d gateway](https://github.com/llm-d/llm-d-batch-gateway) supports those routes and Chat Completions. Authentication depends on the ingress and [gateway security configuration](https://github.com/llm-d/llm-d-batch-gateway/blob/main/docs/guides/security.md). Model-level support for schemas and tools must be checked on each deployment. [Pydantic AI](https://pydantic.dev/docs/ai/core-concepts/batch/) provides a useful deferred execution comparison, but its OpenAI batch support targets Responses models.

The main reliability gaps were sequential submission, mutable cache misses determining chunk membership, caching before row validation, and a crash window around job creation. The [implementation plan](BATCH_IMPLEMENTATION_PLAN.md) describes how to review each change.
