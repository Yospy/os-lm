from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from oslm.model.hyssmoe_lm import HySSMoEConfig
from oslm.train.loop import TrainConfig, run_mock_training


def _base_model_cfg(vocab_size: int, seq_len: int) -> HySSMoEConfig:
    return HySSMoEConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=seq_len,
        memory_tokens=4,
        local_window=16,
        global_tokens=4,
    )


def run_mock_suite(out_dir: str, device: str = "auto", quick: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    max_steps = 6 if quick else 20
    vocab_size = 256
    seq_len = 64
    model_cfg = _base_model_cfg(vocab_size=vocab_size, seq_len=seq_len)

    results: dict[str, dict] = {}

    # 1) Smoke run
    smoke_cfg = TrainConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=max_steps,
        checkpoint_every=max(2, max_steps // 2),
        log_every=2,
        device=device,
        precision="fp16",
        memory_cap_gb=4.5,
        reserve_for_system_gb=3.0,
        safety_buffer_gb=0.5,
    )
    results["smoke"] = run_mock_training(str(out / "smoke"), smoke_cfg, model_cfg)

    # 2) Overfit-ish run on short sequence to validate quick convergence behavior.
    overfit_cfg = TrainConfig(
        vocab_size=vocab_size,
        seq_len=32,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=max_steps,
        checkpoint_every=max(2, max_steps // 2),
        log_every=1,
        device=device,
        precision="fp16",
        memory_cap_gb=4.5,
        reserve_for_system_gb=3.0,
        safety_buffer_gb=0.5,
    )
    overfit_model_cfg = _base_model_cfg(vocab_size=vocab_size, seq_len=32)
    results["overfit"] = run_mock_training(str(out / "overfit"), overfit_cfg, overfit_model_cfg)

    # 3) Memory envelope run with stricter cap.
    envelope_cfg = TrainConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        micro_batch_size=1,
        grad_accum_steps=2,
        max_steps=max_steps,
        checkpoint_every=max(2, max_steps // 2),
        log_every=2,
        device=device,
        precision="fp16",
        memory_cap_gb=4.0,
        reserve_for_system_gb=3.0,
        safety_buffer_gb=0.5,
    )
    results["memory_envelope"] = run_mock_training(str(out / "memory_envelope"), envelope_cfg, model_cfg)

    # 4) Resume run
    resume_cfg = TrainConfig(
        vocab_size=vocab_size,
        seq_len=48,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=max(4, max_steps // 2),
        checkpoint_every=2,
        log_every=1,
        device=device,
        precision="fp16",
        memory_cap_gb=4.5,
        reserve_for_system_gb=3.0,
        safety_buffer_gb=0.5,
    )
    resume_model_cfg = _base_model_cfg(vocab_size=vocab_size, seq_len=48)
    first = run_mock_training(str(out / "resume_a"), resume_cfg, resume_model_cfg)
    resumed_cfg = TrainConfig(
        vocab_size=resume_cfg.vocab_size,
        seq_len=resume_cfg.seq_len,
        micro_batch_size=resume_cfg.micro_batch_size,
        grad_accum_steps=resume_cfg.grad_accum_steps,
        max_steps=resume_cfg.max_steps + 2,
        checkpoint_every=resume_cfg.checkpoint_every,
        log_every=resume_cfg.log_every,
        clip_grad_norm=resume_cfg.clip_grad_norm,
        memory_cap_gb=resume_cfg.memory_cap_gb,
        reserve_for_system_gb=resume_cfg.reserve_for_system_gb,
        safety_buffer_gb=resume_cfg.safety_buffer_gb,
        device=resume_cfg.device,
        precision=resume_cfg.precision,
    )
    resumed = run_mock_training(
        str(out / "resume_b"),
        resumed_cfg,
        resume_model_cfg,
        resume_path=first["final_checkpoint"],
    )
    results["resume"] = {
        "first": first,
        "resumed": resumed,
    }

    # 5) Stability pilot (time-boxed short loop in quick mode).
    stability_cfg = TrainConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=max_steps if quick else 60,
        checkpoint_every=10,
        log_every=5,
        device=device,
        precision="fp16",
        memory_cap_gb=4.5,
        reserve_for_system_gb=3.0,
        safety_buffer_gb=0.5,
    )
    t0 = time.time()
    stability = run_mock_training(str(out / "stability"), stability_cfg, model_cfg)
    results["stability"] = {
        **stability,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    summary = {
        "status": "ok",
        "quick": quick,
        "device": results["smoke"]["device"],
        "checks": list(results.keys()),
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mock training validation suite")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    summary = run_mock_suite(args.out, device=args.device, quick=args.quick)
    print(json.dumps({"status": summary["status"], "checks": summary["checks"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
