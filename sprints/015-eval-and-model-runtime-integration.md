# Sprint 015: Eval + Runtime Model Integration

## Scope
Evaluate trained model and wire checkpoint-backed inference into runtime.

## Tasks
1. Run QA/command/safety/tool eval harnesses.
2. Integrate trained checkpoint in `LocalRuntime` inference path.
3. Validate `/v1/chat` responses with real model outputs.

## Verification
- Evaluation reports produced.
- API/CLI e2e checks pass.
