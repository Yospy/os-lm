from __future__ import annotations

import json
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import Dataset


class PackedTokenDataset(Dataset):
    def __init__(self, tokens: list[int], seq_len: int) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if len(tokens) < seq_len:
            raise ValueError(f"not enough tokens for one training block: tokens={len(tokens)} seq_len={seq_len}")

        usable = (len(tokens) // seq_len) * seq_len
        if usable < seq_len:
            raise ValueError(f"not enough usable tokens for one training block: usable={usable} seq_len={seq_len}")

        tensor = torch.tensor(tokens[:usable], dtype=torch.long)
        self.samples = tensor.reshape(-1, seq_len).contiguous()
        self.seq_len = seq_len
        self.total_tokens = int(self.samples.numel())

    def __len__(self) -> int:
        return int(self.samples.size(0))

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.samples[idx]


def _read_jsonl_texts(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"missing dataset file: {path}")

    texts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        if text:
            texts.append(text)
    if not texts:
        raise ValueError(f"dataset file has no non-empty text rows: {path}")
    return texts


def _encode_texts(texts: list[str], tokenizer_model_path: str) -> list[int]:
    sp = spm.SentencePieceProcessor(model_file=tokenizer_model_path)
    eos_id = int(sp.eos_id())
    has_eos = eos_id >= 0

    tokens: list[int] = []
    for text in texts:
        ids = sp.encode(text, out_type=int)
        if not ids:
            continue
        tokens.extend(int(i) for i in ids)
        if has_eos:
            tokens.append(eos_id)

    if not tokens:
        raise ValueError("tokenization produced zero tokens")
    return tokens


def build_token_dataset(jsonl_path: str, tokenizer_model_path: str, seq_len: int) -> PackedTokenDataset:
    texts = _read_jsonl_texts(Path(jsonl_path))
    tokens = _encode_texts(texts, tokenizer_model_path=tokenizer_model_path)
    return PackedTokenDataset(tokens=tokens, seq_len=seq_len)


def tokenizer_vocab_size(tokenizer_model_path: str) -> int:
    sp = spm.SentencePieceProcessor(model_file=tokenizer_model_path)
    return int(sp.get_piece_size())
