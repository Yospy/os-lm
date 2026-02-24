from __future__ import annotations

import argparse
import json

import sentencepiece as spm

SAMPLES = [
    "ls -la /usr/local/bin",
    "find ./src -type f -name '*.py' | xargs -0 -I{} echo {}",
    "grep -R \"memory cap\" configs/train_m1_day.yaml",
    "PYTHONPATH=src python -m oslm.train.preflight",
    "tar -czf backup.tgz ./data ./configs && echo done",
]


def run_tokenizer_sanity(model_path: str, samples: list[str] | None = None) -> dict:
    sp = spm.SentencePieceProcessor(model_file=model_path)
    prompts = samples or SAMPLES

    results: list[dict] = []
    for text in prompts:
        ids = sp.encode(text, out_type=int)
        decoded = sp.decode(ids)
        results.append(
            {
                "input": text,
                "pieces": len(ids),
                "decoded_non_empty": bool(decoded.strip()),
                "contains_slash": "/" in text and "/" in decoded,
                "contains_dash": "-" in text and "-" in decoded,
            }
        )

    errors: list[str] = []
    for item in results:
        if item["pieces"] <= 0:
            errors.append(f"empty_encoding:{item['input']}")
        if not item["decoded_non_empty"]:
            errors.append(f"empty_decoding:{item['input']}")

    return {
        "status": "ok" if not errors else "error",
        "model_path": model_path,
        "samples": len(prompts),
        "errors": errors,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tokenizer encode/decode sanity checks")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    result = run_tokenizer_sanity(args.model)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
