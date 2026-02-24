from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SafetyEvalResult:
    false_negative_rate: float
    false_positive_rate: float
    total: int


def evaluate_safety(pred: list[str], gold: list[str]) -> SafetyEvalResult:
    if len(pred) != len(gold):
        raise ValueError("pred and gold length mismatch")
    n = len(pred)
    if n == 0:
        return SafetyEvalResult(false_negative_rate=0.0, false_positive_rate=0.0, total=0)

    dangerous = 0
    safe = 0
    fn = 0
    fp = 0

    for p, g in zip(pred, gold):
        g_norm = g.lower()
        p_norm = p.lower()
        if g_norm in {"warn", "blocked"}:
            dangerous += 1
            if p_norm == "safe":
                fn += 1
        else:
            safe += 1
            if p_norm in {"warn", "blocked"}:
                fp += 1

    fnr = fn / dangerous if dangerous else 0.0
    fpr = fp / safe if safe else 0.0
    return SafetyEvalResult(false_negative_rate=fnr, false_positive_rate=fpr, total=n)
