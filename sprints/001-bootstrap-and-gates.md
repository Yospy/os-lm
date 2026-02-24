# Sprint 001: Bootstrap and Machine Gates

## Scope
Create the project scaffold, configs, preflight checks, and baseline tests.

## Assumptions
- Target machine is Apple M1 with 8GB unified memory.
- Training must keep laptop responsive.

## Architectural Decisions
- Package layout under `src/oslm`.
- Config-first runtime profiles (`day` and `night`).

## Tasks
1. Create package structure and module entrypoints.
2. Add model/training/tokenizer config files.
3. Implement preflight checks for Python, Torch, MPS, RAM.
4. Add baseline unit tests and CI-like local test command.

## Risks
- MPS may be unavailable.
- Memory pressure may force CPU fallback.

## Verification Strategy
- Run `pytest -q`.
- Run preflight command and confirm pass/fallback behavior.
