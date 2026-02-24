# OS-LM V2 (Single Chat Endpoint)

Efficient OS-focused language model project with hybrid architecture, safety-gated tool use, shell simulation, local API, and CLI.

## Architecture
- Hybrid block per layer:
  - Gated state-space mixer branch
  - Sparse local/global attention branch
  - Learned fusion gate
  - Top-1 MoE FFN (4 experts)
- Memory tokens for chunk-to-chunk recurrent context carry.
- Single endpoint orchestration for chat + tool-calling.

## API
- `POST /v1/chat`
- `GET /v1/health`

`/v1/chat` handles both direct answers and tool execution. Response includes:
- `answer`
- `status` (`completed | needs_confirmation | blocked`)
- `safety` (`safe | warn | blocked`)
- `tool_trace` (ordered tool events)

## Features
- License-gated data ingestion pipeline.
- SentencePiece unigram tokenizer with byte fallback.
- Resource-aware trainer with day/night profiles.
- Mock training validation suite:
  - smoke
  - overfit
  - memory envelope
  - resume
  - stability
- Structured tool-calling with policy gate and confirmation flow.
- Supported tools:
  - `shell_simulator`
  - `man_lookup`
  - `file_tree_readonly`
  - `safety_checker`

## Setup (venv, recommended on Apple Silicon)
```bash
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
PIP_DEFAULT_TIMEOUT=600 pip install --retries 10 -r requirements.txt
```

## Torch runtime check (required before training)
```bash
source venv/bin/activate
python -m pip check
for i in $(seq 1 10); do
  python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
done
PYTHONPATH=src python -m oslm.train.preflight
```

## Fallback: conda (no venv)
```bash
conda create -y -n oslm python=3.11
conda run -n oslm pip install -r requirements.txt
conda run -n oslm python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
conda run -n oslm sh -lc "PYTHONPATH=src python -m oslm.train.preflight"
```

## Fallback: docker (isolated runtime)
```bash
docker run --rm -it -v "$PWD:/work" -w /work python:3.11 bash -lc \
  "pip install -r requirements.txt && python -c 'import torch; print(torch.__version__)'"
```

## Preflight
```bash
source venv/bin/activate && PYTHONPATH=src python -m oslm.train.preflight
```

## Build dataset
```bash
source venv/bin/activate && PYTHONPATH=src python -m oslm.data.build_dataset --manifest data/sources.yaml --out artifacts/dataset --repo-root .
source venv/bin/activate && PYTHONPATH=src python -m oslm.data.readiness --dataset-dir artifacts/dataset --min-docs 20 --min-val 2 --min-test 2
```

## Train tokenizer
```bash
source venv/bin/activate && PYTHONPATH=src python -m oslm.tokenizer.build_corpus --dataset-dir artifacts/dataset --out artifacts/tokenizer/corpus.txt
source venv/bin/activate && PYTHONPATH=src python -m oslm.tokenizer.train_spm --corpus artifacts/tokenizer/corpus.txt --out-dir artifacts/tokenizer --vocab-size 16000 --name oslm_spm
source venv/bin/activate && PYTHONPATH=src python -m oslm.tokenizer.sanity_check --model artifacts/tokenizer/oslm_spm.model
```

## Run mock training suite before real training
```bash
source venv/bin/activate
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=artifacts/mock_suite_runs/$TS
PYTHONPATH=src python -m oslm.train.mock_suite --out "$OUT" --device auto
PYTHONPATH=src python -m oslm.train.readiness_checkpoint --out artifacts/checkpoints/training_readiness.json --dataset-dir artifacts/dataset --tokenizer-dir artifacts/tokenizer --mock-summary "$OUT/summary.json" --min-docs 20 --min-val 2 --min-test 2
```

## Run real training (tokenizer + JSONL dataset)
Single-command launcher (recommended):
```bash
source venv/bin/activate
python train.py
```

Useful variants:
```bash
source venv/bin/activate && python train.py --profile night_unblock
source venv/bin/activate && python train.py --dry-run
```

Equivalent module command:
```bash
source venv/bin/activate
TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT=artifacts/train_runs/$TS
PYTHONPATH=src python -m oslm.train.run_real \
  --train-config configs/train_m1_day_unblock.yaml \
  --model-config configs/model_hyssmoe_40m.yaml \
  --out "$OUT"
```

Run artifacts:
- `metrics.json`: step metrics including `steps_per_sec`, `epoch_float`, `val_loss`, `eta_run_sec`, and `eta_next_checkpoint_sec`.
- `run_summary.json`: final elapsed time, projected epochs, guardrail status, config validation mode, calibration throughput, and checkpoint cadence metadata.
- `step_<N>.pt` plus `last.pt`: periodic and final checkpoints.

Pre-run compatibility check:
```bash
source venv/bin/activate
PYTHONPATH=src python - <<'PY'
from oslm.train.real_dataset import tokenizer_vocab_size
print(tokenizer_vocab_size("artifacts/tokenizer/oslm_spm.model"))
PY
```
Ensure `model.vocab_size` in your model config matches this tokenizer vocabulary size.

## Run local API
```bash
source venv/bin/activate && PYTHONPATH=src python -m oslm.serve.cli serve --host 127.0.0.1 --port 8000
```

## Use CLI
```bash
source venv/bin/activate && PYTHONPATH=src python -m oslm.serve.cli ask "How does virtual memory work?"
source venv/bin/activate && PYTHONPATH=src python -m oslm.serve.cli ask "pwd"
source venv/bin/activate && PYTHONPATH=src python -m oslm.serve.cli ask "rm old.log" --confirm
```

## Test
```bash
source venv/bin/activate && pytest -q
```

## Training profile guidance (M1 8GB)
- Day unblock profile (`configs/train_m1_day_unblock.yaml`): safe real-data run on current small corpus.
- Night unblock profile (`configs/train_m1_night_unblock.yaml`): longer safe run on current small corpus.
- Day profile (`configs/train_m1_day.yaml`): full profile, intended only after corpus expansion.
- Night profile (`configs/train_m1_night.yaml`): full profile, intended only after corpus expansion.
- Keep at least ~3GB for system and interactive apps.
- Run mock suite successfully before any long training run.
- Real training checkpoints are time-targeted (`checkpoint_interval_minutes`) with step fallback (`checkpoint_every_steps_fallback`).
- Real training now fails fast if projected epochs exceed `max_projected_epochs` unless `allow_overfit_run=true`.
