# Sprint 018: Training Readiness Execution

## Scope
Execute and close Sprints 011, 012, and 013 in deterministic order.

## Dependencies and Order
1. Sprint 011 (real data onboarding)
2. Dataset readiness gate (docs >= 20, val >= 2, test >= 2)
3. Sprint 012 (tokenizer finalization on real corpus)
4. Sprint 013 (full mock suite gate, non-quick, device auto)
5. Progress bookkeeping and handoff artifacts

## Locked Decisions
- Project execution scope: `hobby/` only.
- Real corpus policy: local files only.
- Source license policy: allowlisted licenses only.
- Mock suite artifact policy: write to timestamped `artifacts/mock_suite_runs/<timestamp>`.

## Tasks
1. Replace `data/sources.yaml` sample entries with local permissive corpus entries.
2. Build dataset artifacts in `artifacts/dataset`.
3. Verify split thresholds and license allowlist.
4. Build tokenizer corpus from dataset JSONL.
5. Train tokenizer under `artifacts/tokenizer`.
6. Run tokenizer encode/decode sanity checks.
7. Run preflight in active venv.
8. Run full mock suite with `--device auto` and `quick=false`.
9. Write deterministic checkpoint summary under `artifacts/checkpoints/training_readiness.json`.
10. Update `tasks/todo.md` and `README.md` runbook pointers.

## Verification
- `artifacts/dataset/train.jsonl`, `val.jsonl`, `test.jsonl`, `licenses_report.json` exist.
- Dataset thresholds pass: docs >= 20, val >= 2, test >= 2.
- Tokenizer artifacts exist: `artifacts/tokenizer/oslm_spm.model`, `.vocab`.
- Tokenizer sanity check passes for command/path-heavy strings.
- Mock suite summary status is `ok`, quick is `false`, and all five checks are present.
- `artifacts/checkpoints/training_readiness.json` captures env/data/tokenizer/mock_suite summary.

## Risks
- Local corpus may still be too small: expand source list before tokenizer step.
- Device fallback to CPU may occur: document in checkpoint summary.
