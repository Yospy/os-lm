from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROFILE_TO_CONFIG = {
    "day_unblock": "configs/train_m1_day_unblock.yaml",
    "night_unblock": "configs/train_m1_night_unblock.yaml",
    "day": "configs/train_m1_day.yaml",
    "night": "configs/train_m1_night.yaml",
}
DEFAULT_MODEL_CONFIG = "configs/model_hyssmoe_40m.yaml"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _to_repo_path(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"yaml root must be a mapping: {path}")
    return payload


def _read_train_section(path: Path) -> dict[str, Any]:
    payload = _load_yaml(path)
    train = payload.get("train", payload)
    if not isinstance(train, dict):
        raise ValueError(f"train config must be a mapping under 'train': {path}")
    return train


def _model_vocab_size(path: Path) -> int:
    payload = _load_yaml(path)
    model = payload.get("model", payload)
    if not isinstance(model, dict):
        raise ValueError(f"model config must be a mapping under 'model': {path}")
    value = model.get("vocab_size")
    if value is None:
        raise ValueError(f"model config missing vocab_size: {path}")
    return int(value)


def _tokenizer_vocab_size(model_path: Path, root: Path) -> int:
    src_path = str(root / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from oslm.train.real_dataset import tokenizer_vocab_size

    return int(tokenizer_vocab_size(str(model_path)))


def _resolve_output_dir(root: Path, out: str | None) -> Path:
    if out:
        return _to_repo_path(root, out)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return root / "artifacts" / "train_runs" / ts


def _prepare_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(root / "src")
    old = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = src_path if not old else f"{src_path}:{old}"
    return env


def _build_run_command(
    python_bin: str,
    train_config_path: Path,
    model_config_path: Path,
    out_dir: Path,
    resume: str | None,
    allow_unknown_config_keys: bool,
) -> list[str]:
    cmd = [
        python_bin,
        "-u",
        "-m",
        "oslm.train.run_real",
        "--train-config",
        str(train_config_path),
        "--model-config",
        str(model_config_path),
        "--out",
        str(out_dir),
    ]
    if resume:
        cmd.extend(["--resume", resume])
    if allow_unknown_config_keys:
        cmd.append("--allow-unknown-config-keys")
    return cmd


def _run_precheck(root: Path, train_config_path: Path, model_config_path: Path) -> dict[str, Any]:
    if not train_config_path.exists():
        raise FileNotFoundError(f"missing train config: {train_config_path}")
    if not model_config_path.exists():
        raise FileNotFoundError(f"missing model config: {model_config_path}")

    train = _read_train_section(train_config_path)
    train_jsonl = str(train.get("train_jsonl_path", "")).strip()
    tokenizer_model = str(train.get("tokenizer_model_path", "")).strip()

    if not train_jsonl:
        raise ValueError(f"train config missing train_jsonl_path: {train_config_path}")
    if not tokenizer_model:
        raise ValueError(f"train config missing tokenizer_model_path: {train_config_path}")

    train_jsonl_path = _to_repo_path(root, train_jsonl)
    tokenizer_model_path = _to_repo_path(root, tokenizer_model)

    if not train_jsonl_path.exists():
        raise FileNotFoundError(f"missing dataset file: {train_jsonl_path}")
    if not tokenizer_model_path.exists():
        raise FileNotFoundError(f"missing tokenizer model: {tokenizer_model_path}")

    model_vocab = _model_vocab_size(model_config_path)
    tokenizer_vocab = _tokenizer_vocab_size(tokenizer_model_path, root)
    if model_vocab != tokenizer_vocab:
        raise ValueError(
            "tokenizer/model vocab mismatch before launch: "
            f"tokenizer_vocab={tokenizer_vocab} model_vocab={model_vocab}. "
            "Align model config vocab_size or retrain tokenizer."
        )

    return {
        "train_jsonl_path": str(train_jsonl_path),
        "tokenizer_model_path": str(tokenizer_model_path),
        "model_vocab": model_vocab,
        "tokenizer_vocab": tokenizer_vocab,
    }


def _run_and_tee(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> int:
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
            log_fh.flush()
        return int(proc.wait())


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-command local real-training launcher")
    parser.add_argument(
        "--profile",
        default="day_unblock",
        choices=sorted(PROFILE_TO_CONFIG.keys()),
        help="training profile alias",
    )
    parser.add_argument("--out", default=None, help="output directory for this run")
    parser.add_argument("--resume", default=None, help="resume checkpoint path")
    parser.add_argument("--model-config", default=DEFAULT_MODEL_CONFIG, help="model config path")
    parser.add_argument("--allow-unknown-config-keys", action="store_true")
    parser.add_argument("--skip-precheck", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = _repo_root()
    train_config_path = _to_repo_path(root, PROFILE_TO_CONFIG[args.profile])
    model_config_path = _to_repo_path(root, args.model_config)
    out_dir = _resolve_output_dir(root, args.out)

    print(f"root={root}")
    print(f"profile={args.profile}")
    print(f"train_config={train_config_path}")
    print(f"model_config={model_config_path}")
    print(f"out_dir={out_dir}")

    if not args.skip_precheck:
        pre = _run_precheck(root, train_config_path, model_config_path)
        print(
            "precheck=ok "
            f"dataset={pre['train_jsonl_path']} tokenizer={pre['tokenizer_model_path']} "
            f"vocab={pre['tokenizer_vocab']}"
        )
    else:
        print("precheck=skipped")

    cmd = _build_run_command(
        python_bin=sys.executable,
        train_config_path=train_config_path,
        model_config_path=model_config_path,
        out_dir=out_dir,
        resume=args.resume,
        allow_unknown_config_keys=args.allow_unknown_config_keys,
    )
    print("command=" + shlex.join(cmd))

    if args.dry_run:
        print("dry_run=true")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    print(f"log={log_path}")

    env = _prepare_env(root)
    code = _run_and_tee(cmd, cwd=root, env=env, log_path=log_path)
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
