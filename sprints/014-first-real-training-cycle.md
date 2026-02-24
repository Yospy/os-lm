# Sprint 014: First Real Training Cycle

## Scope
Wire true dataset/tokenizer training path, then run day/night profiles and produce usable checkpoints with ETA/epoch visibility.

## Tasks
1. Replace synthetic `RandomTokenDataset` path with real JSONL + tokenizer-backed token blocks for real training entrypoint.
2. Add real training CLI (`oslm.train.run_real`) reading train/model configs.
3. Add time-targeted checkpoint scheduling with step fallback.
4. Log ETA, tokens seen, and epoch progress in training metrics.
5. Execute day profile run.
6. Execute night profile run.
7. Collect throughput/loss/checkpoint metrics and summarize ETA accuracy.

## Verification
- Training progresses and checkpoints are produced.
- `metrics.json` includes `epoch_float`, `eta_run_sec`, and `eta_next_checkpoint_sec`.
- No stability regressions.
