from __future__ import annotations

import json
from pathlib import Path

import sentencepiece as spm

from oslm.train.real_dataset import build_token_dataset


def _write_jsonl(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"source_name": f"s{i}", "text": text, "license": "MIT"}, ensure_ascii=True) + "\n")


def _train_tiny_spm(tmp_path: Path) -> str:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "process lifecycle and signals on unix",
                "socket basics and dns resolution",
                "shell quoting and file descriptors",
                "safe file operations and logging",
            ]
        ),
        encoding="utf-8",
    )
    prefix = tmp_path / "tiny_spm"
    spm.SentencePieceTrainer.Train(
        input=str(corpus),
        model_prefix=str(prefix),
        model_type="unigram",
        vocab_size=64,
        character_coverage=1.0,
        byte_fallback=False,
        hard_vocab_limit=False,
    )
    return str(prefix) + ".model"


def test_build_token_dataset_smoke(tmp_path: Path) -> None:
    train_jsonl = tmp_path / "train.jsonl"
    _write_jsonl(
        train_jsonl,
        [
            "Process lifecycle uses fork and exec.",
            "Shell quoting affects expansion and word splitting.",
            "Sockets provide IPC over networks.",
        ],
    )
    sp_model = _train_tiny_spm(tmp_path)

    dataset = build_token_dataset(
        jsonl_path=str(train_jsonl),
        tokenizer_model_path=sp_model,
        seq_len=8,
    )

    assert len(dataset) >= 1
    assert dataset.total_tokens >= 8
    assert tuple(dataset[0].shape) == (8,)


def test_build_token_dataset_rejects_missing_file(tmp_path: Path) -> None:
    sp_model = _train_tiny_spm(tmp_path)
    missing = tmp_path / "missing.jsonl"
    try:
        build_token_dataset(str(missing), sp_model, seq_len=8)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")
