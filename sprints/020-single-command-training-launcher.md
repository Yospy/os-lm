# Sprint 020: Single-Command Training Launcher

## Scope
Add a single file launcher (`train.py`) so local real training can be started with one command while preserving existing trainer behavior.

## Assumptions
- Local venv runtime is the primary path.
- Day unblock profile is the safe default on current corpus size.
- Existing `oslm.train.run_real` remains the canonical training module.

## Architectural Decisions
1. Implement launcher at repo root as Python (`train.py`) for `python train.py` UX.
2. Keep training logic in `src/oslm/train/run_real.py`; launcher orchestrates only precheck + execution.
3. Default to strict config checks and pre-run compatibility validation.
4. Stream process output to terminal and `train.log` under run output directory.

## Tasks
1. Add `train.py` with profile mapping (`day_unblock` default).
2. Add precheck phase for required files + tokenizer/model vocab compatibility.
3. Add output directory resolution and live log teeing.
4. Add optional flags: `--profile`, `--out`, `--resume`, `--skip-precheck`, `--dry-run`.
5. Update README to promote `python train.py` as primary start command.
6. Add tests for launcher command building and precheck behavior.

## Risks
- Users might bypass precheck.
  - Mitigation: precheck enabled by default; explicit `--skip-precheck` required to bypass.
- Profile misuse on tiny corpus.
  - Mitigation: default profile is unblock and existing guardrails remain in real trainer.

## Verification Strategy
- Unit tests for launcher helpers.
- Full `pytest -q` pass.
- Launcher `--dry-run` validation from repo root.

## Done Criteria
- `python train.py` is sufficient to launch training with safe defaults.
- Command/output paths are printed clearly.
- Run logs are persisted to `<OUT>/train.log`.
