from __future__ import annotations

import argparse
from pathlib import Path

import sentencepiece as spm

DEFAULT_SYMBOLS = [
    "<bos>",
    "<eos>",
    "<pad>",
    "<cmd>",
    "<explain>",
    "<simulate>",
    "<safe>",
    "<unsafe>",
]


def train_sentencepiece(corpus_path: str, model_prefix: str, vocab_size: int = 16000) -> None:
    command = (
        f"--input={corpus_path} "
        f"--model_prefix={model_prefix} "
        "--model_type=unigram "
        f"--vocab_size={vocab_size} "
        "--hard_vocab_limit=false "
        "--character_coverage=1.0 "
        "--byte_fallback=true "
        f"--user_defined_symbols={','.join(DEFAULT_SYMBOLS)} "
        "--unk_piece=<unk> "
        "--bos_piece=<bos> "
        "--eos_piece=<eos> "
        "--pad_piece=<pad>"
    )
    spm.SentencePieceTrainer.Train(command)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SentencePiece tokenizer")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--name", default="oslm_spm")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(out_dir / args.name)
    train_sentencepiece(args.corpus, prefix, vocab_size=args.vocab_size)
    print(prefix + ".model")


if __name__ == "__main__":
    main()
