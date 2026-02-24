from __future__ import annotations

from oslm.eval.tool_eval import evaluate_tool_calls


def test_tool_eval_metrics() -> None:
    out = evaluate_tool_calls(
        predicted_tools=["shell_simulator", "man_lookup"],
        expected_tools=["shell_simulator", "shell_simulator"],
        arg_valid_flags=[True, False],
    )
    assert out.tool_precision == 0.5
    assert out.arg_valid_rate == 0.5
