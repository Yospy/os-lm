# Sprint 004: Hybrid Model Core

## Scope
Implement HySS-MoE model and layer tests.

## Assumptions
- Target size ~40M parameters.

## Architectural Decisions
- Per block: state branch + sparse attention + gated fusion + MoE FFN.

## Tasks
1. Implement state-space mixer.
2. Implement sparse attention with local/global mask.
3. Implement MoE FFN top-1 routing.
4. Implement full LM with memory tokens.
5. Add shape and gradient tests.

## Risks
- Numerical instability in mixed precision.

## Verification Strategy
- Forward/backward tests.
- NaN/Inf checks in outputs and losses.
