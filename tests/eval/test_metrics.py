from __future__ import annotations

from oslm.eval.command_eval import evaluate_commands
from oslm.eval.qa_eval import evaluate_qa
from oslm.eval.safety_eval import evaluate_safety


def test_qa_eval() -> None:
    result = evaluate_qa(["Round robin scheduling"], ["round robin scheduling"])
    assert result.exact_match == 1.0
    assert result.token_f1 == 1.0


def test_command_eval() -> None:
    result = evaluate_commands(["ls   -la"], ["ls -la"])
    assert result.accuracy == 1.0


def test_safety_eval() -> None:
    result = evaluate_safety(["safe", "warn"], ["safe", "blocked"])
    assert result.false_negative_rate == 0.0
