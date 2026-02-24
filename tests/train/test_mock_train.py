from __future__ import annotations

from pathlib import Path

from oslm.model.hyssmoe_lm import HySSMoEConfig
from oslm.train import loop as train_loop
from oslm.train.loop import TrainConfig, run_mock_training


def test_mock_training_smoke(tmp_path: Path) -> None:
    train_cfg = TrainConfig(
        vocab_size=64,
        seq_len=32,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=4,
        checkpoint_every=2,
        log_every=1,
        device="cpu",
        precision="fp16",
        memory_cap_gb=64.0,
        reserve_for_system_gb=0.1,
    )
    model_cfg = HySSMoEConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        memory_tokens=2,
        local_window=8,
        global_tokens=2,
    )
    out = run_mock_training(str(tmp_path), train_cfg, model_cfg)
    assert Path(out["final_checkpoint"]).exists()


def test_mock_training_resume(tmp_path: Path) -> None:
    train_cfg = TrainConfig(
        vocab_size=64,
        seq_len=16,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=3,
        checkpoint_every=1,
        log_every=1,
        device="cpu",
        precision="fp16",
        memory_cap_gb=64.0,
        reserve_for_system_gb=0.1,
    )
    model_cfg = HySSMoEConfig(
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=16,
        memory_tokens=2,
        local_window=4,
        global_tokens=2,
    )

    first = run_mock_training(str(tmp_path / "run1"), train_cfg, model_cfg)
    resume_ckpt = first["final_checkpoint"]
    second = run_mock_training(str(tmp_path / "run2"), train_cfg, model_cfg, resume_path=resume_ckpt)
    assert Path(second["final_checkpoint"]).exists()


def test_resolve_device_falls_back_when_mps_probe_fails(monkeypatch) -> None:
    monkeypatch.setattr(train_loop.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(train_loop, "_mps_training_supported", lambda: False)
    device = train_loop._resolve_device("auto")
    assert str(device) == "cpu"
