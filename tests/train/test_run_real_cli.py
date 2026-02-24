from __future__ import annotations

from pathlib import Path

from oslm.train.run_real import _build_model_cfg, _build_train_cfg


def test_build_model_cfg_rejects_unknown_keys_in_strict_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "model.yaml"
    cfg.write_text(
        """
model:
  vocab_size: 128
  d_model: 32
  n_layers: 1
  n_heads: 4
  n_kv_heads: 2
  max_seq_len: 16
  local_window: 8
  global_tokens: 2
  memory_tokens: 2
  unknown_knob: 123
""".strip()
        + "\n",
        encoding="utf-8",
    )
    try:
        _build_model_cfg(str(cfg), strict=True)
    except ValueError as exc:
        assert "unknown keys in model config" in str(exc)
    else:
        raise AssertionError("expected strict unknown-key validation failure")


def test_build_model_cfg_allows_unknown_keys_in_permissive_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "model.yaml"
    cfg.write_text(
        """
model:
  vocab_size: 128
  d_model: 32
  n_layers: 1
  n_heads: 4
  n_kv_heads: 2
  max_seq_len: 16
  local_window: 8
  global_tokens: 2
  memory_tokens: 2
  unknown_knob: 123
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model = _build_model_cfg(str(cfg), strict=False)
    assert model.vocab_size == 128
    assert model.d_model == 32


def test_build_train_cfg_reads_train_section(tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        """
train:
  profile: day
  seq_len: 64
  max_steps: 10
  checkpoint_interval_minutes: 15
  train_jsonl_path: artifacts/dataset/train.jsonl
  tokenizer_model_path: artifacts/tokenizer/oslm_spm.model
""".strip()
        + "\n",
        encoding="utf-8",
    )
    train = _build_train_cfg(str(cfg), strict=True)
    assert train.seq_len == 64
    assert train.max_steps == 10
    assert train.checkpoint_interval_minutes == 15


def test_build_train_cfg_rejects_unknown_keys_in_strict_mode(tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        """
train:
  seq_len: 64
  max_steps: 10
  train_jsonl_path: artifacts/dataset/train.jsonl
  tokenizer_model_path: artifacts/tokenizer/oslm_spm.model
  unknown_knob: 1
""".strip()
        + "\n",
        encoding="utf-8",
    )
    try:
        _build_train_cfg(str(cfg), strict=True)
    except ValueError as exc:
        assert "unknown keys in train config" in str(exc)
    else:
        raise AssertionError("expected strict unknown-key validation failure")
