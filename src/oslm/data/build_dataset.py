from __future__ import annotations

import argparse
import json
import pathlib
import random
from dataclasses import asdict

from oslm.data.ingest import ingest_local_sources, load_sources_manifest
from oslm.data.normalize import normalize_documents


def split_documents(items: list[dict], seed: int = 1337) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, int(0.8 * n_total)) if n_total > 1 else 1
    n_val = max(1, int(0.1 * n_total)) if n_total > 2 else 0

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def build_dataset(manifest_path: str, out_dir: str, repo_root: str = ".") -> dict:
    sources = load_sources_manifest(manifest_path)
    docs = ingest_local_sources(sources, repo_root=repo_root)
    normalized = normalize_documents(docs)

    rows = [asdict(item) for item in normalized]
    train, val, test = split_documents(rows)

    out_path = pathlib.Path(out_dir)
    write_jsonl(out_path / "train.jsonl", train)
    write_jsonl(out_path / "val.jsonl", val)
    write_jsonl(out_path / "test.jsonl", test)

    licenses_report = {
        "count": len(sources),
        "sources": [
            {"name": src.get("name"), "license": src.get("license")} for src in sources
        ],
    }
    (out_path / "licenses_report.json").write_text(
        json.dumps(licenses_report, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    return {
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "docs": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OS-LM dataset")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    stats = build_dataset(args.manifest, args.out, repo_root=args.repo_root)
    print(json.dumps(stats, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
