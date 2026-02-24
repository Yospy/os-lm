from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CommandEvalResult:
    accuracy: float
    total: int


def _normalize(cmd: str) -> str:
    return " ".join(cmd.strip().split())


def evaluate_commands(predicted: list[str], expected: list[str]) -> CommandEvalResult:
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected length mismatch")
    n = len(predicted)
    if n == 0:
        return CommandEvalResult(accuracy=0.0, total=0)
    correct = sum(1 for p, e in zip(predicted, expected) if _normalize(p) == _normalize(e))
    return CommandEvalResult(accuracy=correct / n, total=n)
