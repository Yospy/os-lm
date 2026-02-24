from __future__ import annotations

import argparse
import json
from pathlib import Path

from oslm.data.licensing import is_allowed_license


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def check_dataset_readiness(
    dataset_dir: str,
    min_docs: int = 20,
    min_val: int = 2,
    min_test: int = 2,
) -> dict:
    root = Path(dataset_dir)
    train_path = root / "train.jsonl"
    val_path = root / "val.jsonl"
    test_path = root / "test.jsonl"
    report_path = root / "licenses_report.json"

    train_count = _count_jsonl_rows(train_path)
    val_count = _count_jsonl_rows(val_path)
    test_count = _count_jsonl_rows(test_path)
    docs = train_count + val_count + test_count

    errors: list[str] = []
    if docs < min_docs:
        errors.append(f"docs_below_min:{docs}<{min_docs}")
    if val_count < min_val:
        errors.append(f"val_below_min:{val_count}<{min_val}")
    if test_count < min_test:
        errors.append(f"test_below_min:{test_count}<{min_test}")
    if not report_path.exists():
        errors.append("missing_licenses_report")
        sources: list[dict] = []
    else:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        sources = payload.get("sources", [])
        for source in sources:
            name = str(source.get("name", "unknown"))
            value = str(source.get("license", ""))
            if not is_allowed_license(value):
                errors.append(f"license_not_allowed:{name}:{value}")

    return {
        "status": "ok" if not errors else "error",
        "dataset_dir": str(root),
        "thresholds": {
            "min_docs": min_docs,
            "min_val": min_val,
            "min_test": min_test,
        },
        "counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "docs": docs,
        },
        "license_sources": len(sources),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset readiness thresholds")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--min-docs", type=int, default=20)
    parser.add_argument("--min-val", type=int, default=2)
    parser.add_argument("--min-test", type=int, default=2)
    args = parser.parse_args()

    result = check_dataset_readiness(
        dataset_dir=args.dataset_dir,
        min_docs=args.min_docs,
        min_val=args.min_val,
        min_test=args.min_test,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
