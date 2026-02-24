from __future__ import annotations

from oslm.tools.router import ToolCall, ToolRouter


def test_router_requires_confirmation_for_warn() -> None:
    router = ToolRouter()
    call = ToolCall(tool_name="shell_simulator", arguments={"command": "rm x.txt"})
    out = router.route(call, confirmed=False)
    assert not out.ok
    assert out.safety == "warn"
    assert out.output["error"] == "confirmation_required"
    assert out.output["needs_confirmation"] is True


def test_router_simulate_when_confirmed() -> None:
    router = ToolRouter()
    call = ToolCall(tool_name="shell_simulator", arguments={"command": "touch x.txt"})
    out = router.route(call, confirmed=True)
    assert out.safety in {"warn", "safe"}
    assert "reason" in out.output
