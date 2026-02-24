from __future__ import annotations

import argparse
import json
from pathlib import Path


def _iter_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_tokenizer_corpus(dataset_dir: str, out_path: str) -> dict:
    root = Path(dataset_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    texts: list[str] = []
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        for row in _iter_jsonl_rows(root / f"{split}.jsonl"):
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            key = str(row.get("content_hash") or text)
            if key in seen:
                continue
            seen.add(key)
            texts.append(text)

    out.write_text("\n\n".join(texts) + ("\n" if texts else ""), encoding="utf-8")
    return {
        "status": "ok",
        "dataset_dir": str(root),
        "out_path": str(out),
        "documents": len(texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tokenizer corpus from dataset JSONL")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = build_tokenizer_corpus(args.dataset_dir, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
