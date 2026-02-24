from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader, Dataset

from oslm.model.hyssmoe_lm import HySSMoEConfig, HySSMoELM
from oslm.train.checkpoint import load_checkpoint, save_checkpoint
from oslm.train.real_dataset import (
    PackedTokenDataset,
    build_token_dataset,
    tokenizer_vocab_size,
)
from oslm.train.resource_guard import ResourceGuard
from oslm.train.scheduler import cosine_lr


@dataclass
class TrainConfig:
    vocab_size: int = 16000
    seq_len: int = 256
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    max_steps: int = 500
    checkpoint_every: int = 100
    log_every: int = 10
    clip_grad_norm: float = 1.0
    memory_cap_gb: float = 4.5
    reserve_for_system_gb: float = 3.0
    safety_buffer_gb: float = 0.5
    device: str = "auto"
    precision: str = "fp16"
    profile: str = ""
    checkpoint_interval_minutes: float = 0.0
    checkpoint_every_steps_fallback: int = 0
    calibration_steps: int = 50
    train_jsonl_path: str = ""
    val_jsonl_path: str = ""
    tokenizer_model_path: str = ""
    num_workers: int = 0
    persistent_workers: bool = False
    prefetch_factor: int = 2
    max_projected_epochs: float = 30.0
    allow_overfit_run: bool = False
    eval_every_steps: int = 0
    eval_batches: int = 1


class RandomTokenDataset(Dataset):
    def __init__(self, vocab_size: int, seq_len: int, size: int = 4096, seed: int = 1234) -> None:
        g = torch.Generator().manual_seed(seed)
        self.samples = torch.randint(0, vocab_size, (size, seq_len), generator=g)

    def __len__(self) -> int:
        return self.samples.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.samples[idx]


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available() and _mps_training_supported():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _mps_training_supported() -> bool:
    try:
        from oslm.model.layers.state_space import StateSpaceMixer

        mixer = StateSpaceMixer(d_model=64, kernel_size=5, dropout=0.0).to("mps")
        x = torch.randn(1, 68, 64, device="mps", requires_grad=True)
        y = mixer(x)
        loss = y.float().mean()
        loss.backward()
        return True
    except RuntimeError:
        return False


def _autocast_device_type(device: torch.device) -> str:
    if device.type == "cuda":
        return "cuda"
    if device.type == "mps":
        return "mps"
    return "cpu"


def _build_loader(dataset: Dataset, train_cfg: TrainConfig, device: torch.device) -> DataLoader:
    kwargs: dict = {
        "batch_size": train_cfg.micro_batch_size,
        "shuffle": True,
        "drop_last": True,
        "num_workers": max(0, int(train_cfg.num_workers)),
        "pin_memory": device.type == "cuda",
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = bool(train_cfg.persistent_workers)
        kwargs["prefetch_factor"] = max(2, int(train_cfg.prefetch_factor))
    return DataLoader(dataset, **kwargs)


def _build_eval_loader(dataset: Dataset, train_cfg: TrainConfig, device: torch.device) -> DataLoader:
    kwargs: dict = {
        "batch_size": train_cfg.micro_batch_size,
        "shuffle": False,
        "drop_last": False,
        "num_workers": max(0, int(train_cfg.num_workers)),
        "pin_memory": device.type == "cuda",
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = bool(train_cfg.persistent_workers)
        kwargs["prefetch_factor"] = max(2, int(train_cfg.prefetch_factor))
    return DataLoader(dataset, **kwargs)


def _evaluate_val_loss(
    model: HySSMoELM,
    loader: DataLoader,
    device: torch.device,
    batches: int,
) -> float | None:
    if batches <= 0:
        return None

    losses: list[float] = []
    iterator = iter(loader)

    model.eval()
    with torch.no_grad():
        for _ in range(max(1, batches)):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = batch.to(device)
            out = model(batch, labels=batch)
            losses.append(float(out["loss"].detach().cpu()))
    model.train()
    return mean(losses) if losses else None


def _eta_to_next_checkpoint_sec(
    step: int,
    last_checkpoint_step: int,
    last_checkpoint_ts: float,
    checkpoint_interval_sec: float,
    checkpoint_every_fallback: int,
    steps_per_sec_ema: float | None,
) -> float | None:
    eta_candidates: list[float] = []
    if checkpoint_interval_sec > 0:
        elapsed = time.monotonic() - last_checkpoint_ts
        eta_candidates.append(max(0.0, checkpoint_interval_sec - elapsed))

    if checkpoint_every_fallback > 0 and steps_per_sec_ema and steps_per_sec_ema > 0:
        remaining_steps = checkpoint_every_fallback - ((step - last_checkpoint_step) % checkpoint_every_fallback)
        if remaining_steps == checkpoint_every_fallback:
            remaining_steps = 0
        eta_candidates.append(float(remaining_steps) / float(steps_per_sec_ema))

    if not eta_candidates:
        return None
    return min(eta_candidates)


def _run_training_loop(
    out_dir: str,
    train_cfg: TrainConfig,
    model_cfg: HySSMoEConfig,
    dataset: Dataset,
    total_train_tokens: int,
    resume_path: str | None = None,
    val_loader: DataLoader | None = None,
    effective_tokens_per_step: int = 0,
    projected_epochs: float | None = None,
    guardrail_status: str = "ok",
    config_validation_mode: str = "unknown",
    notes: list[str] | None = None,
) -> dict:
    if len(dataset) < max(1, train_cfg.micro_batch_size):
        raise ValueError(
            "dataset too small for configured micro_batch_size; "
            f"dataset_blocks={len(dataset)} micro_batch_size={train_cfg.micro_batch_size}"
        )

    device = _resolve_device(train_cfg.device)
    model = HySSMoELM(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    loader = _build_loader(dataset, train_cfg, device)
    iterator = iter(loader)

    guard = ResourceGuard(
        memory_cap_gb=train_cfg.memory_cap_gb,
        reserve_for_system_gb=train_cfg.reserve_for_system_gb,
        safety_buffer_gb=train_cfg.safety_buffer_gb,
    )

    # MPS fp16 autocast can trigger unstable backward paths on some kernels.
    autocast_enabled = train_cfg.precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(train_cfg.precision == "fp16" and device.type == "cuda"))

    checkpoint_every_fallback = (
        train_cfg.checkpoint_every_steps_fallback
        if train_cfg.checkpoint_every_steps_fallback > 0
        else train_cfg.checkpoint_every
    )
    checkpoint_interval_sec = max(0.0, train_cfg.checkpoint_interval_minutes * 60.0)
    calibration_end_step = min(train_cfg.max_steps, max(0, train_cfg.calibration_steps))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics: list[dict] = []
    calibration_speeds: list[float] = []

    start_step = 0
    tokens_seen = 0
    if resume_path:
        payload = load_checkpoint(resume_path, model, optimizer=optimizer, map_location=device)
        start_step = int(payload["step"])
        extra = payload.get("extra", {}) or {}
        tokens_seen = int(extra.get("tokens_seen", 0))

    last_checkpoint_step = start_step
    last_checkpoint_ts = time.monotonic()
    run_start_ts = time.monotonic()
    step_window_start_ts = run_start_ts
    running_loss = 0.0
    steps_per_sec_ema: float | None = None
    val_eval_points = 0

    model.train()
    for step in range(start_step, train_cfg.max_steps):
        if guard.should_throttle():
            time.sleep(0.1)

        optimizer.zero_grad(set_to_none=True)
        for _ in range(train_cfg.grad_accum_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            batch = batch.to(device)
            tokens_seen += int(batch.numel())
            with torch.autocast(device_type=_autocast_device_type(device), enabled=autocast_enabled):
                out = model(batch, labels=batch)
                loss = out["loss"] / train_cfg.grad_accum_steps

            if autocast_enabled and device.type == "cuda":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.detach().cpu())

        current_step = step + 1
        lr = cosine_lr(
            step=step,
            max_steps=train_cfg.max_steps,
            warmup_steps=train_cfg.warmup_steps,
            base_lr=train_cfg.learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.clip_grad_norm)

        if autocast_enabled and device.type == "cuda":
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        val_loss: float | None = None
        if (
            val_loader is not None
            and train_cfg.eval_every_steps > 0
            and current_step % train_cfg.eval_every_steps == 0
        ):
            val_loss = _evaluate_val_loss(
                model=model,
                loader=val_loader,
                device=device,
                batches=train_cfg.eval_batches,
            )
            val_eval_points += 1

        if current_step % train_cfg.log_every == 0:
            elapsed = time.monotonic() - step_window_start_ts
            steps_per_sec = train_cfg.log_every / max(elapsed, 1e-6)
            steps_per_sec_ema = steps_per_sec if steps_per_sec_ema is None else (0.2 * steps_per_sec + 0.8 * steps_per_sec_ema)
            if current_step <= calibration_end_step:
                calibration_speeds.append(steps_per_sec)

            eta_run_sec = (train_cfg.max_steps - current_step) / max(steps_per_sec_ema, 1e-6)
            eta_next_ckpt = _eta_to_next_checkpoint_sec(
                step=current_step,
                last_checkpoint_step=last_checkpoint_step,
                last_checkpoint_ts=last_checkpoint_ts,
                checkpoint_interval_sec=checkpoint_interval_sec,
                checkpoint_every_fallback=checkpoint_every_fallback,
                steps_per_sec_ema=steps_per_sec_ema,
            )
            epoch_float = float(tokens_seen) / float(max(1, total_train_tokens))
            metric = {
                "step": current_step,
                "loss": running_loss / train_cfg.log_every,
                "val_loss": val_loss,
                "lr": lr,
                "steps_per_sec": steps_per_sec,
                "steps_per_sec_ema": steps_per_sec_ema,
                "tokens_seen": tokens_seen,
                "epoch_float": epoch_float,
                "eta_run_sec": eta_run_sec,
                "eta_next_checkpoint_sec": eta_next_ckpt,
            }
            metrics.append(metric)
            running_loss = 0.0
            step_window_start_ts = time.monotonic()

        due_by_time = checkpoint_interval_sec > 0 and (time.monotonic() - last_checkpoint_ts) >= checkpoint_interval_sec
        due_by_step = checkpoint_every_fallback > 0 and (current_step - last_checkpoint_step) >= checkpoint_every_fallback
        if due_by_time or due_by_step:
            ckpt = out_path / f"step_{current_step}.pt"
            save_checkpoint(
                str(ckpt),
                model,
                optimizer,
                current_step,
                extra={
                    "tokens_seen": tokens_seen,
                    "epoch_float": float(tokens_seen) / float(max(1, total_train_tokens)),
                    "elapsed_sec": time.monotonic() - run_start_ts,
                },
            )
            last_checkpoint_step = current_step
            last_checkpoint_ts = time.monotonic()

    final_ckpt = out_path / "last.pt"
    total_elapsed = time.monotonic() - run_start_ts
    save_checkpoint(
        str(final_ckpt),
        model,
        optimizer,
        train_cfg.max_steps,
        extra={
            "tokens_seen": tokens_seen,
            "epoch_float": float(tokens_seen) / float(max(1, total_train_tokens)),
            "elapsed_sec": total_elapsed,
        },
    )
    (out_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    calibration_steps_per_sec = mean(calibration_speeds) if calibration_speeds else None
    avg_steps_per_sec = mean([float(m["steps_per_sec"]) for m in metrics]) if metrics else None

    run_summary = {
        "status": "ok",
        "device": str(device),
        "steps_completed": train_cfg.max_steps,
        "total_train_tokens": int(total_train_tokens),
        "tokens_seen": int(tokens_seen),
        "epochs_completed": float(tokens_seen) / float(max(1, total_train_tokens)),
        "effective_tokens_per_step": int(effective_tokens_per_step),
        "projected_epochs": projected_epochs,
        "guardrail_status": guardrail_status,
        "config_validation_mode": config_validation_mode,
        "elapsed_sec": total_elapsed,
        "avg_steps_per_sec": avg_steps_per_sec,
        "calibration_steps": int(calibration_end_step),
        "calibration_steps_per_sec": calibration_steps_per_sec,
        "checkpoint_interval_minutes": train_cfg.checkpoint_interval_minutes,
        "checkpoint_every_steps_fallback": checkpoint_every_fallback,
        "val_eval_points": val_eval_points,
        "final_checkpoint": str(final_ckpt),
        "metrics_points": len(metrics),
        "notes": notes or [],
    }
    (out_path / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    return run_summary


def run_mock_training(
    out_dir: str,
    train_cfg: TrainConfig,
    model_cfg: HySSMoEConfig,
    resume_path: str | None = None,
) -> dict:
    dataset = RandomTokenDataset(
        vocab_size=train_cfg.vocab_size,
        seq_len=train_cfg.seq_len,
        size=max(train_cfg.max_steps * train_cfg.micro_batch_size, 128),
    )
    tokens_per_step = train_cfg.seq_len * train_cfg.micro_batch_size * train_cfg.grad_accum_steps
    projected_epochs = (
        float(train_cfg.max_steps * tokens_per_step) / float(max(1, int(dataset.samples.numel())))
    )
    return _run_training_loop(
        out_dir=out_dir,
        train_cfg=train_cfg,
        model_cfg=model_cfg,
        dataset=dataset,
        total_train_tokens=int(dataset.samples.numel()),
        resume_path=resume_path,
        effective_tokens_per_step=tokens_per_step,
        projected_epochs=projected_epochs,
        guardrail_status="mock",
        config_validation_mode="mock",
    )


def run_real_training(
    out_dir: str,
    train_cfg: TrainConfig,
    model_cfg: HySSMoEConfig,
    resume_path: str | None = None,
    config_validation_mode: str = "unknown",
) -> dict:
    if not train_cfg.train_jsonl_path:
        raise ValueError("train_jsonl_path is required for real training")
    if not train_cfg.tokenizer_model_path:
        raise ValueError("tokenizer_model_path is required for real training")

    tokenizer_vocab = tokenizer_vocab_size(train_cfg.tokenizer_model_path)
    if int(model_cfg.vocab_size) != tokenizer_vocab:
        raise ValueError(
            "tokenizer/model vocab mismatch: "
            f"tokenizer_vocab={tokenizer_vocab} model_vocab={model_cfg.vocab_size}"
        )

    dataset: PackedTokenDataset = build_token_dataset(
        jsonl_path=train_cfg.train_jsonl_path,
        tokenizer_model_path=train_cfg.tokenizer_model_path,
        seq_len=train_cfg.seq_len,
    )
    if dataset.total_tokens < train_cfg.seq_len:
        raise ValueError(
            "insufficient train tokens for configured seq_len; "
            f"tokens={dataset.total_tokens} seq_len={train_cfg.seq_len}"
        )

    effective_tokens_per_step = train_cfg.seq_len * train_cfg.micro_batch_size * train_cfg.grad_accum_steps
    projected_epochs = (
        float(train_cfg.max_steps * effective_tokens_per_step) / float(max(1, dataset.total_tokens))
    )
    if projected_epochs > train_cfg.max_projected_epochs and not train_cfg.allow_overfit_run:
        raise ValueError(
            "projected epochs exceed safety limit; "
            f"projected_epochs={projected_epochs:.2f} max_projected_epochs={train_cfg.max_projected_epochs:.2f} "
            "(set allow_overfit_run=true to override)"
        )
    guardrail_status = "warn_overfit_override" if projected_epochs > train_cfg.max_projected_epochs else "ok"

    val_loader: DataLoader | None = None
    notes: list[str] = []
    if train_cfg.val_jsonl_path and train_cfg.eval_every_steps > 0:
        try:
            val_dataset = build_token_dataset(
                jsonl_path=train_cfg.val_jsonl_path,
                tokenizer_model_path=train_cfg.tokenizer_model_path,
                seq_len=train_cfg.seq_len,
            )
            device_for_loader = _resolve_device(train_cfg.device)
            val_loader = _build_eval_loader(val_dataset, train_cfg, device_for_loader)
        except (FileNotFoundError, ValueError) as exc:
            notes.append(f"val_eval_disabled:{exc}")

    out = _run_training_loop(
        out_dir=out_dir,
        train_cfg=train_cfg,
        model_cfg=model_cfg,
        dataset=dataset,
        total_train_tokens=dataset.total_tokens,
        resume_path=resume_path,
        val_loader=val_loader,
        effective_tokens_per_step=effective_tokens_per_step,
        projected_epochs=projected_epochs,
        guardrail_status=guardrail_status,
        config_validation_mode=config_validation_mode,
        notes=notes,
    )
    out["dataset_blocks"] = len(dataset)
    out["dataset_total_tokens"] = dataset.total_tokens
    return out
