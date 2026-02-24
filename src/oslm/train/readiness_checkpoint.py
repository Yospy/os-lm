from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from oslm.data.readiness import check_dataset_readiness
from oslm.train.preflight import run_preflight


def _find_tokenizer_files(tokenizer_dir: Path) -> tuple[str | None, str | None]:
    models = sorted(tokenizer_dir.glob("*.model"))
    vocabs = sorted(tokenizer_dir.glob("*.vocab"))
    model = str(models[0]) if models else None
    vocab = str(vocabs[0]) if vocabs else None
    return model, vocab


def write_readiness_checkpoint(
    out_path: str,
    dataset_dir: str,
    tokenizer_dir: str,
    mock_summary_path: str,
    min_docs: int = 20,
    min_val: int = 2,
    min_test: int = 2,
) -> dict:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    preflight = run_preflight()
    dataset_gate = check_dataset_readiness(
        dataset_dir=dataset_dir,
        min_docs=min_docs,
        min_val=min_val,
        min_test=min_test,
    )

    tokenizer_root = Path(tokenizer_dir)
    model, vocab = _find_tokenizer_files(tokenizer_root)

    summary_payload = json.loads(Path(mock_summary_path).read_text(encoding="utf-8"))
    checks = list(summary_payload.get("checks", []))

    tokenizer_ok = bool(model and vocab)
    mock_ok = (
        summary_payload.get("status") == "ok"
        and summary_payload.get("quick") is False
        and {"smoke", "overfit", "memory_envelope", "resume", "stability"}.issubset(set(checks))
    )

    checkpoint = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok" if dataset_gate["status"] == "ok" and tokenizer_ok and mock_ok else "error",
        "preflight": preflight,
        "dataset": dataset_gate,
        "tokenizer": {
            "dir": str(tokenizer_root),
            "model": model,
            "vocab": vocab,
            "status": "ok" if tokenizer_ok else "error",
        },
        "mock_suite": {
            "summary_path": mock_summary_path,
            "status": summary_payload.get("status"),
            "quick": summary_payload.get("quick"),
            "device": summary_payload.get("device"),
            "checks": checks,
            "status_gate": "ok" if mock_ok else "error",
        },
    }
    out.write_text(json.dumps(checkpoint, indent=2, ensure_ascii=True), encoding="utf-8")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Write training readiness checkpoint summary")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--mock-summary", required=True)
    parser.add_argument("--min-docs", type=int, default=20)
    parser.add_argument("--min-val", type=int, default=2)
    parser.add_argument("--min-test", type=int, default=2)
    args = parser.parse_args()

    checkpoint = write_readiness_checkpoint(
        out_path=args.out,
        dataset_dir=args.dataset_dir,
        tokenizer_dir=args.tokenizer_dir,
        mock_summary_path=args.mock_summary,
        min_docs=args.min_docs,
        min_val=args.min_val,
        min_test=args.min_test,
    )
    print(json.dumps({"status": checkpoint["status"], "out": args.out}, ensure_ascii=True))
    if checkpoint["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
