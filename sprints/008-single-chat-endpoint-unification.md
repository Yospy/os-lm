# Sprint 008: Single Chat Endpoint Unification

## Scope
Unify chat and tool-calling behind `POST /v1/chat`.

## Tasks
1. Remove separate runtime dependence on `mode` for tool invocation.
2. Route both question and command flows through `runtime.chat`.
3. Return unified response schema: `answer`, `status`, `safety`, `tool_trace`.
4. Keep `/v1/health` as the only additional endpoint.

## Verification
- Runtime tests for direct answer and command flow.
- API tests for chat endpoint schema.
