from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ToolEvalResult:
    tool_precision: float
    arg_valid_rate: float
    total: int


def evaluate_tool_calls(
    predicted_tools: list[str],
    expected_tools: list[str],
    arg_valid_flags: list[bool],
) -> ToolEvalResult:
    if len(predicted_tools) != len(expected_tools) or len(predicted_tools) != len(arg_valid_flags):
        raise ValueError("tool eval input lengths mismatch")

    n = len(predicted_tools)
    if n == 0:
        return ToolEvalResult(tool_precision=0.0, arg_valid_rate=0.0, total=0)

    correct_tools = sum(1 for p, e in zip(predicted_tools, expected_tools) if p == e)
    arg_valid = sum(1 for ok in arg_valid_flags if ok)
    return ToolEvalResult(
        tool_precision=correct_tools / n,
        arg_valid_rate=arg_valid / n,
        total=n,
    )
