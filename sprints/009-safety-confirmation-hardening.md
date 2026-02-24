# Sprint 009: Safety + Confirmation Hardening

## Scope
Enforce policy gating and explicit confirmation-required behavior in single endpoint flow.

## Tasks
1. Require confirmation for warn-class shell commands.
2. Keep dangerous patterns blocked.
3. Return deterministic status transitions (`needs_confirmation`, `blocked`, `completed`).

## Verification
- Tests for warn/blocked/safe paths.
- Parser edge case regression tests.
