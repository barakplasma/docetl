# Draft PR · Resume OpenAI-compatible map jobs on shared batch gateways

## Motivation

A large DocETL map can compete with interactive workloads on a shared inference cluster. A provider queue lets infrastructure operators schedule independent requests alongside other traffic. This is particularly useful for OpenShift AI deployments exposing an llm-d Batch Gateway.

## Changes

This incremental contribution builds on [#511](https://github.com/ucbepic/docetl/pull/511) and addresses [#20](https://github.com/ucbepic/docetl/issues/20). It reuses the existing LiteLLM files and batch clients, bounds outstanding jobs per map, and records the original request partition before submission. Validation precedes cache publication. Expired jobs and partial failures retain successful results, and retry jobs contain only unresolved retryable rows.

The native path never calls synchronous inference. A missing submission acknowledgement stops automatic execution until the operator reconciles the uploaded file with the gateway. No distributed scheduler or new service is required.

## Examples and evidence

See the [OpenAI and llm-d configurations, limits and recovery procedure](docs/execution/batch.md) and [offline verification commands](BATCH_IMPLEMENTATION_PLAN.md). The mock gateway exercises LiteLLM over HTTP. A live OpenShift deployment has not been verified.

This draft is for local review. The contributor branch also contains other execution modes outside this incremental change.
