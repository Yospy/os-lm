from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_launcher():
    root = Path(__file__).resolve().parents[2]
    launcher_path = root / "train.py"
    spec = importlib.util.spec_from_file_location("train_launcher", launcher_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load launcher module from {launcher_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_mapping_contains_day_unblock() -> None:
    launcher = _load_launcher()
    path = launcher.PROFILE_TO_CONFIG["day_unblock"]
    assert path.endswith("train_m1_day_unblock.yaml")


def test_build_run_command_includes_resume_and_flag(tmp_path: Path) -> None:
    launcher = _load_launcher()
    cmd = launcher._build_run_command(
        python_bin="python",
        train_config_path=tmp_path / "train.yaml",
        model_config_path=tmp_path / "model.yaml",
        out_dir=tmp_path / "out",
        resume="checkpoints/last.pt",
        allow_unknown_config_keys=True,
    )
    rendered = " ".join(cmd)
    assert "-m oslm.train.run_real" in rendered
    assert "--resume checkpoints/last.pt" in rendered
    assert "--allow-unknown-config-keys" in rendered


def test_run_precheck_rejects_vocab_mismatch(tmp_path: Path, monkeypatch) -> None:
    launcher = _load_launcher()
    root = tmp_path
    (root / "configs").mkdir()
    (root / "artifacts" / "dataset").mkdir(parents=True)
    (root / "artifacts" / "tokenizer").mkdir(parents=True)

    train_cfg = root / "configs" / "train.yaml"
    model_cfg = root / "configs" / "model.yaml"
    train_cfg.write_text(
        """
train:
  train_jsonl_path: artifacts/dataset/train.jsonl
  tokenizer_model_path: artifacts/tokenizer/oslm_spm.model
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model_cfg.write_text(
        """
model:
  vocab_size: 100
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "dataset" / "train.jsonl").write_text('{"text":"hello"}\n', encoding="utf-8")
    (root / "artifacts" / "tokenizer" / "oslm_spm.model").write_text("dummy", encoding="utf-8")

    monkeypatch.setattr(launcher, "_tokenizer_vocab_size", lambda model_path, repo_root: 99)

    try:
        launcher._run_precheck(root, train_cfg, model_cfg)
    except ValueError as exc:
        assert "tokenizer/model vocab mismatch" in str(exc)
    else:
        raise AssertionError("expected vocab mismatch")


def test_run_precheck_accepts_matching_vocab(tmp_path: Path, monkeypatch) -> None:
    launcher = _load_launcher()
    root = tmp_path
    (root / "configs").mkdir()
    (root / "artifacts" / "dataset").mkdir(parents=True)
    (root / "artifacts" / "tokenizer").mkdir(parents=True)

    train_cfg = root / "configs" / "train.yaml"
    model_cfg = root / "configs" / "model.yaml"
    train_cfg.write_text(
        """
train:
  train_jsonl_path: artifacts/dataset/train.jsonl
  tokenizer_model_path: artifacts/tokenizer/oslm_spm.model
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model_cfg.write_text(
        """
model:
  vocab_size: 100
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "dataset" / "train.jsonl").write_text('{"text":"hello"}\n', encoding="utf-8")
    (root / "artifacts" / "tokenizer" / "oslm_spm.model").write_text("dummy", encoding="utf-8")

    monkeypatch.setattr(launcher, "_tokenizer_vocab_size", lambda model_path, repo_root: 100)
    out = launcher._run_precheck(root, train_cfg, model_cfg)
    assert out["model_vocab"] == 100
    assert out["tokenizer_vocab"] == 100
