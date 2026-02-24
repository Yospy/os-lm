from __future__ import annotations

import json
from pathlib import Path

import sentencepiece as spm

from oslm.model.hyssmoe_lm import HySSMoEConfig
from oslm.train.loop import TrainConfig, run_real_training


def _write_jsonl(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"source_name": f"s{i}", "text": text, "license": "MIT"}, ensure_ascii=True) + "\n")


def _train_tiny_spm(tmp_path: Path, vocab_size: int = 80) -> str:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "process lifecycle and signals on unix",
                "socket basics and dns resolution",
                "shell quoting and file descriptors",
                "safe file operations and logging",
                "path resolution and filesystem layout",
            ]
        ),
        encoding="utf-8",
    )
    prefix = tmp_path / "tiny_spm"
    spm.SentencePieceTrainer.Train(
        input=str(corpus),
        model_prefix=str(prefix),
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=False,
        hard_vocab_limit=False,
    )
    return str(prefix) + ".model"


def _small_model_cfg(vocab_size: int = 256, seq_len: int = 8) -> HySSMoEConfig:
    return HySSMoEConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=seq_len,
        memory_tokens=2,
        local_window=4,
        global_tokens=2,
    )


def _base_train_cfg(train_jsonl: Path, sp_model: str, seq_len: int = 8) -> TrainConfig:
    return TrainConfig(
        vocab_size=256,
        seq_len=seq_len,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=2,
        checkpoint_every=1,
        checkpoint_every_steps_fallback=1,
        checkpoint_interval_minutes=0.0,
        calibration_steps=1,
        log_every=1,
        device="cpu",
        precision="fp16",
        memory_cap_gb=64.0,
        reserve_for_system_gb=0.1,
        train_jsonl_path=str(train_jsonl),
        tokenizer_model_path=sp_model,
    )


def _train_texts() -> list[str]:
    return [
        "Process lifecycle on Unix starts with fork and exec.",
        "Job control uses process groups and terminal signals.",
        "Sockets provide stream and datagram communication paths.",
        "Shell quoting controls expansion and splitting behavior.",
        "Logging practices improve debugging and operations.",
        "Safe file operations reduce destructive mistakes.",
    ]


def test_run_real_training_smoke(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    _write_jsonl(train_jsonl, _train_texts())
    sp_model = _train_tiny_spm(tmp_path)
    tokenizer_vocab = int(spm.SentencePieceProcessor(model_file=sp_model).get_piece_size())

    train_cfg = _base_train_cfg(train_jsonl=train_jsonl, sp_model=sp_model, seq_len=8)
    model_cfg = _small_model_cfg(vocab_size=tokenizer_vocab, seq_len=8)

    out = run_real_training(str(tmp_path / "run"), train_cfg, model_cfg)

    run_dir = tmp_path / "run"
    assert out["status"] == "ok"
    assert Path(out["final_checkpoint"]).exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "step_1.pt").exists()
    assert (run_dir / "step_2.pt").exists()


def test_run_real_training_blocks_extreme_projected_epochs(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    _write_jsonl(train_jsonl, _train_texts())
    sp_model = _train_tiny_spm(tmp_path)
    tokenizer_vocab = int(spm.SentencePieceProcessor(model_file=sp_model).get_piece_size())

    train_cfg = _base_train_cfg(train_jsonl=train_jsonl, sp_model=sp_model, seq_len=8)
    train_cfg.max_steps = 50
    train_cfg.max_projected_epochs = 0.5
    train_cfg.allow_overfit_run = False

    model_cfg = _small_model_cfg(vocab_size=tokenizer_vocab, seq_len=8)

    try:
        run_real_training(str(tmp_path / "run_blocked"), train_cfg, model_cfg)
    except ValueError as exc:
        assert "projected epochs exceed safety limit" in str(exc)
    else:
        raise AssertionError("expected projected-epochs guardrail failure")


def test_run_real_training_allows_overfit_override(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    _write_jsonl(train_jsonl, _train_texts())
    sp_model = _train_tiny_spm(tmp_path)
    tokenizer_vocab = int(spm.SentencePieceProcessor(model_file=sp_model).get_piece_size())

    train_cfg = _base_train_cfg(train_jsonl=train_jsonl, sp_model=sp_model, seq_len=8)
    train_cfg.max_projected_epochs = 0.01
    train_cfg.allow_overfit_run = True

    model_cfg = _small_model_cfg(vocab_size=tokenizer_vocab, seq_len=8)
    out = run_real_training(str(tmp_path / "run_override"), train_cfg, model_cfg)
    assert out["guardrail_status"] == "warn_overfit_override"


def test_run_real_training_rejects_vocab_mismatch(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    _write_jsonl(train_jsonl, _train_texts())
    sp_model = _train_tiny_spm(tmp_path, vocab_size=80)

    train_cfg = _base_train_cfg(train_jsonl=train_jsonl, sp_model=sp_model, seq_len=8)
    model_cfg = _small_model_cfg(vocab_size=128, seq_len=8)

    try:
        run_real_training(str(tmp_path / "run_mismatch"), train_cfg, model_cfg)
    except ValueError as exc:
        assert "tokenizer/model vocab mismatch" in str(exc)
    else:
        raise AssertionError("expected vocab mismatch failure")


def test_run_real_training_logs_validation_loss(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    _write_jsonl(train_jsonl, _train_texts())
    _write_jsonl(
        val_jsonl,
        [
            "Exit status indicates success and failure conditions.",
            "Service supervision uses restart policies and readiness checks.",
            "Environment variables configure runtime behavior safely.",
        ],
    )
    sp_model = _train_tiny_spm(tmp_path)
    tokenizer_vocab = int(spm.SentencePieceProcessor(model_file=sp_model).get_piece_size())

    train_cfg = _base_train_cfg(train_jsonl=train_jsonl, sp_model=sp_model, seq_len=8)
    train_cfg.val_jsonl_path = str(val_jsonl)
    train_cfg.eval_every_steps = 1
    train_cfg.eval_batches = 1

    model_cfg = _small_model_cfg(vocab_size=tokenizer_vocab, seq_len=8)
    out = run_real_training(str(tmp_path / "run_val"), train_cfg, model_cfg)

    metrics = json.loads((tmp_path / "run_val" / "metrics.json").read_text(encoding="utf-8"))
    assert any(m.get("val_loss") is not None for m in metrics)
    assert out["val_eval_points"] >= 1
