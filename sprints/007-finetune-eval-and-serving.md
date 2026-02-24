# Sprint 007: Finetune, Eval, and Serving

## Scope
Finalize instruction shaping, evaluation harnesses, and local serving.

## Assumptions
- Base model from pretraining is available.

## Architectural Decisions
- Expose CLI and localhost API.
- Evaluate command correctness and safety first.

## Tasks
1. Implement QA/command/safety/tool evaluators.
2. Implement FastAPI service and Typer CLI.
3. Add endpoint and CLI tests.
4. Document runtime commands.

## Risks
- Inference latency spikes on constrained memory.

## Verification Strategy
- End-to-end tests and local benchmark script.
