from __future__ import annotations

import json
from pathlib import Path

from oslm.tokenizer.build_corpus import build_tokenizer_corpus


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    payload = "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else "")
    path.write_text(payload, encoding="utf-8")


def test_build_tokenizer_corpus_deduplicates_by_hash(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "alpha", "content_hash": "h1"},
            {"text": "alpha duplicate", "content_hash": "h1"},
        ],
    )
    _write_jsonl(tmp_path / "val.jsonl", [{"text": "beta", "content_hash": "h2"}])
    _write_jsonl(tmp_path / "test.jsonl", [{"text": "gamma", "content_hash": "h3"}])

    out_path = tmp_path / "tokenizer" / "corpus.txt"
    out = build_tokenizer_corpus(str(tmp_path), str(out_path))
    text = out_path.read_text(encoding="utf-8")

    assert out["status"] == "ok"
    assert out["documents"] == 3
    assert "alpha\n\nbeta\n\ngamma" in text


def test_build_tokenizer_corpus_handles_missing_splits(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "train.jsonl", [{"text": "only train"}])
    out_path = tmp_path / "corpus.txt"

    out = build_tokenizer_corpus(str(tmp_path), str(out_path))
    assert out["documents"] == 1
    assert out_path.exists()
