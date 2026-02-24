# Sprint 006: Tool-Calling and Simulator

## Scope
Add structured tool-calling, safety policy, and shell simulator.

## Assumptions
- v1 execution is policy-gated and simulation-first.

## Architectural Decisions
- Strict JSON tool-call schema.
- Human confirmation required for warned calls.

## Tasks
1. Implement command policy classifier.
2. Implement simulator for selected POSIX commands.
3. Implement tool router and schema validation.
4. Add tests for blocked/warn/safe scenarios.

## Risks
- Parser edge cases in shell syntax.

## Verification Strategy
- Unit + integration tests for route->policy->simulate flow.
