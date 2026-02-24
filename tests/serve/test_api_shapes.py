from __future__ import annotations

from oslm.serve.api import ChatRequest, chat
from oslm.serve.runtime import LocalRuntime


def test_runtime_chat_answer() -> None:
    runtime = LocalRuntime()
    out = runtime.chat("How does virtual memory work?")
    assert out.safety == "safe"
    assert out.status == "completed"
    assert out.answer


def test_runtime_tool_path() -> None:
    runtime = LocalRuntime()
    out = runtime.chat("pwd")
    assert out.status == "completed"
    assert out.tool_trace


def test_runtime_confirmation_required() -> None:
    runtime = LocalRuntime()
    out = runtime.chat("rm file.txt", confirmed=False)
    assert out.status == "needs_confirmation"
    assert out.safety == "warn"


def test_api_single_chat_endpoint_for_tool_calls() -> None:
    resp = chat(ChatRequest(message="pwd"))
    assert resp.status == "completed"
    assert resp.safety in {"safe", "warn"}
    assert isinstance(resp.tool_trace, list)


def test_api_confirmation_status() -> None:
    resp = chat(ChatRequest(message="rm x.txt"))
    assert resp.status == "needs_confirmation"
    assert resp.safety == "warn"
