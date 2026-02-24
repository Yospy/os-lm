# Sprint 019: Real-Training Safety Unblock

## Scope
Add safety guardrails and strict config checks so real-data training can run safely on the current small corpus without accidental extreme overfitting.

## Assumptions
- Current dataset is still small and should not be used with full day/night long-run profiles.
- CPU fallback remains the stable default path.
- Mock suite must remain green.

## Architectural Decisions
1. Add projected-epoch guardrail in real training path.
2. Fail fast on tokenizer/model vocab mismatch.
3. Add optional lightweight validation loss logging (`val_loss`) without introducing full early stopping yet.
4. Make config parsing strict by default for unknown keys.
5. Add explicit unblock profiles separate from full profiles.

## Tasks
1. Extend `TrainConfig` with projected-epoch guardrail and eval knobs.
2. Implement projected-epoch calculation and hard fail unless override is explicitly set.
3. Implement tokenizer/model vocabulary compatibility check.
4. Add periodic validation loss evaluation in training metrics.
5. Add strict config validation in `oslm.train.run_real` and permissive override flag.
6. Add unblock train configs for current corpus.
7. Update README runbook with unblock commands and safety notes.
8. Add tests for guardrail, strict config, vocab mismatch, and val logging.
9. Re-run targeted tests and full test suite.
10. Re-run full non-quick mock suite to ensure no regressions.

## Risks
- Guardrail may block intentional experiments.
  - Mitigation: explicit `allow_overfit_run=true` override.
- Strict config mode may reject legacy extra keys.
  - Mitigation: `--allow-unknown-config-keys` CLI switch.

## Verification Strategy
- Unit/integration tests for real training path and CLI config handling.
- Full `pytest -q` pass.
- Full mock suite pass (`quick=false`) after changes.

## Done Criteria
- Real training is blocked on dangerous projected-epoch schedules by default.
- Unblock profiles run successfully on current corpus.
- Unknown config keys fail by default.
- Vocab mismatch fails fast before training starts.
- Validation metrics include `val_loss` when enabled.
