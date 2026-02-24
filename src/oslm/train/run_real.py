from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from oslm.model.hyssmoe_lm import HySSMoEConfig
from oslm.train.loop import TrainConfig, run_real_training


def _load_yaml(path: str) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"yaml root must be a mapping: {path}")
    return payload


def _filter_dataclass_kwargs(cls: type, payload: dict[str, Any], strict: bool, section_name: str) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(k for k in payload.keys() if k not in allowed)
    if strict and unknown:
        raise ValueError(f"unknown keys in {section_name} config: {', '.join(unknown)}")
    return {k: v for k, v in payload.items() if k in allowed}


def _build_train_cfg(path: str, strict: bool = True) -> TrainConfig:
    raw = _load_yaml(path)
    train_payload = raw.get("train", raw)
    if not isinstance(train_payload, dict):
        raise ValueError(f"train config must be a mapping under 'train': {path}")
    return TrainConfig(**_filter_dataclass_kwargs(TrainConfig, train_payload, strict=strict, section_name="train"))


def _build_model_cfg(path: str, strict: bool = True) -> HySSMoEConfig:
    raw = _load_yaml(path)
    model_payload = raw.get("model", raw)
    if not isinstance(model_payload, dict):
        raise ValueError(f"model config must be a mapping under 'model': {path}")
    return HySSMoEConfig(
        **_filter_dataclass_kwargs(HySSMoEConfig, model_payload, strict=strict, section_name="model")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-data training with tokenizer-backed dataset")
    parser.add_argument("--train-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--allow-unknown-config-keys", action="store_true")
    args = parser.parse_args()

    strict = not bool(args.allow_unknown_config_keys)
    train_cfg = _build_train_cfg(args.train_config, strict=strict)
    model_cfg = _build_model_cfg(args.model_config, strict=strict)

    result = run_real_training(
        out_dir=args.out,
        train_cfg=train_cfg,
        model_cfg=model_cfg,
        resume_path=args.resume,
        config_validation_mode="strict" if strict else "permissive",
    )
    print(json.dumps({"status": result["status"], "final_checkpoint": result["final_checkpoint"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
