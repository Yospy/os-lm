# Sprint 005: Training Engine and Memory Control

## Scope
Implement training loop, checkpointing, and resource-aware control.

## Assumptions
- Training should run in day and night profiles.

## Architectural Decisions
- Micro-batch + gradient accumulation.
- Auto-throttle on memory pressure.

## Tasks
1. Implement losses, scheduler, loop, checkpoints.
2. Implement resource guard.
3. Add mock training suite.
4. Add resume reliability tests.

## Risks
- Swap thrashing during long runs.

## Verification Strategy
- Smoke, overfit, envelope, resume, stability pilots.
