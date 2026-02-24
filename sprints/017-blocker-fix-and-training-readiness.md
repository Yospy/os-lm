# Sprint 017: Blocker Fix and Training Readiness

## Context Snapshot (Current Situation)
This sprint exists because training is still blocked even though project scaffolding is implemented.

Current verified state:
- Runtime/API baseline is implemented with a **single endpoint** (`POST /v1/chat`) for normal chat and tool-calling orchestration.
- Virtual environment is present at `hobby/venv` and active Python/pip resolve from that environment.
- Requirements are installed and `pip check` reports no broken dependency metadata.
- Blocking issue: importing `torch` in this `venv` fails immediately with:
  - `OMP: Error #179: Function Can't open SHM2 failed`
- Data is still scaffold-level:
  - `data/sources.yaml` points to tiny sample files in `sample_data/`.
  - `artifacts/dataset` contains only minimal rows and empty validation split.
- Tokenizer artifacts are not present yet (`artifacts/tokenizer` missing).
- Mock training suite cannot run due to the `torch` runtime failure.

Conclusion:
- We are **not training-ready** yet.
- We must resolve env/runtime + data/tokenizer readiness first.

---

## Goal
Make the project genuinely training-ready on this machine by fixing all hard blockers in deterministic order.

Success criteria:
1. `torch` imports successfully in `venv`.
2. Preflight runs end-to-end.
3. Real permissive corpus is ingested and split properly.
4. Production tokenizer artifacts are trained and present.
5. Mock training suite (`smoke/overfit/memory_envelope/resume/stability`) passes.

---

## Locked Decisions
- Environment recovery strategy: **recreate `venv`** if torch remains broken.
- Network installs: **allowed** for repairing dependency binaries.
- Data strategy: move to **real permissive OS/POSIX corpus now** (not sample-only).
- Command discipline: execute all commands using `source venv/bin/activate`.

---

## Scope
In scope:
- Environment recovery for torch/OpenMP import blocker.
- Real data onboarding and dataset rebuild.
- Tokenizer training on real corpus.
- Mock suite readiness gate.

Out of scope:
- Long full-model training runs.
- Post-training quality tuning.
- Advanced architecture modifications.

---

## Work Plan

### Phase 1: Fix Environment Blocker (Torch/OpenMP)

#### Tasks
1. Confirm current failing behavior for `torch` import in active `venv`.
2. Rebuild environment if needed:
   - Remove broken `venv`.
   - Create fresh `venv` with Python 3.11.
   - Reinstall `requirements.txt`.
3. Re-test torch import and preflight.
4. If still failing, switch to a known-good Apple Silicon torch wheel version and retest.
5. Lock the working torch version in `requirements.txt`.

#### Verification
- `source venv/bin/activate && python -c "import torch; print(torch.__version__)"` succeeds.
- `source venv/bin/activate && PYTHONPATH=src python -m oslm.train.preflight` succeeds.
- `source venv/bin/activate && python -m pip check` reports no broken requirements.

#### Exit condition
- No import/runtime crash on `torch` in `venv`.

---

### Phase 2: Replace Sample Data with Real Corpus

#### Tasks
1. Update `data/sources.yaml` with real local sources and explicit licenses.
2. Ensure all licenses are allowlisted/permissive.
3. Run dataset build pipeline.
4. Validate split sizes and corpus coverage.

#### Verification
- `artifacts/dataset/train.jsonl`, `val.jsonl`, `test.jsonl`, `licenses_report.json` all exist.
- `val.jsonl` and `test.jsonl` are non-empty.
- No license validation failures.

#### Exit condition
- Dataset is real, non-trivial, and license-clean.

---

### Phase 3: Train Production Tokenizer

#### Tasks
1. Build tokenizer corpus text from real dataset.
2. Run SentencePiece training (unigram + byte fallback).
3. Validate token behavior on shell commands, flags, paths, and symbols.

#### Verification
- Tokenizer artifacts exist in `artifacts/tokenizer` (`.model`, `.vocab`).
- Reserved control tokens exist.
- Encode/decode sanity tests pass for command-heavy strings.

#### Exit condition
- Tokenizer is ready for real training.

---

### Phase 4: Training Readiness Gate (Mock Suite)

#### Tasks
1. Run full mock suite with `--device auto`.
2. Validate all required checks:
   - smoke
   - overfit
   - memory_envelope
   - resume
   - stability
3. Inspect `summary.json` and metrics for failures/regressions.

#### Verification
- `artifacts/mock_suite/summary.json` exists.
- `status == "ok"`.
- All five checks present and successful.

#### Exit condition
- Mock suite passes with no torch/runtime crash.

---

### Phase 5: Training-Ready Handoff

#### Deliverables
1. A concise runbook containing:
   - verified environment commands,
   - dataset build command,
   - tokenizer command,
   - mock suite command,
   - day/night training start commands.
2. A short readiness summary with:
   - torch version,
   - device availability,
   - dataset counts,
   - tokenizer artifact paths,
   - mock suite result.

#### Exit condition
- Another engineer/agent can start real training without making additional decisions.

---

## File/Artifact Targets
- `data/sources.yaml` (real corpus manifest)
- `artifacts/dataset/*`
- `artifacts/tokenizer/*`
- `artifacts/mock_suite/summary.json`
- `requirements.txt` (if torch version pin requires adjustment)

---

## Risks and Mitigations

Risk 1: Torch remains unstable in recreated venv
- Mitigation: try alternate known-good torch wheel for Apple Silicon, re-verify preflight.

Risk 2: Real corpus has license ambiguity
- Mitigation: enforce manifest-only ingestion with explicit license tags and strict validation.

Risk 3: Dataset too small or imbalanced
- Mitigation: expand source list before tokenizer/training stage.

Risk 4: Mock suite passes only on CPU fallback
- Mitigation: document fallback profile and lower initial real-training config if MPS unavailable.

---

## Acceptance Checklist
- [ ] Torch imports cleanly in `venv`.
- [ ] Preflight runs and reports usable device path.
- [ ] Real dataset built with non-empty train/val/test.
- [ ] Tokenizer artifacts trained and verified.
- [ ] Mock suite full pass with summary `ok`.
- [ ] Training runbook generated for next sprint.

