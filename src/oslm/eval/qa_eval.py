from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QAEvalResult:
    exact_match: float
    token_f1: float
    total: int


def _normalize(text: str) -> list[str]:
    return [tok for tok in text.lower().strip().split() if tok]


def _f1(pred: str, gold: str) -> float:
    p = _normalize(pred)
    g = _normalize(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = 0
    used = [False] * len(g)
    for tok in p:
        for i, gold_tok in enumerate(g):
            if not used[i] and tok == gold_tok:
                used[i] = True
                common += 1
                break
    if common == 0:
        return 0.0
    precision = common / len(p)
    recall = common / len(g)
    return 2 * precision * recall / (precision + recall)


def evaluate_qa(predictions: list[str], references: list[str]) -> QAEvalResult:
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")
    n = len(predictions)
    if n == 0:
        return QAEvalResult(exact_match=0.0, token_f1=0.0, total=0)

    em = 0
    f1 = 0.0
    for pred, gold in zip(predictions, references):
        if pred.strip().lower() == gold.strip().lower():
            em += 1
        f1 += _f1(pred, gold)
    return QAEvalResult(exact_match=em / n, token_f1=f1 / n, total=n)
