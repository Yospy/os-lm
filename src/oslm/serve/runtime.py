from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import shlex
import time

from oslm.tools.router import ToolCall, ToolRouter


@dataclass
class ToolEvent:
    tool_name: str
    arguments: dict
    policy_decision: str
    result: dict
    timestamp: str


@dataclass
class ChatResult:
    answer: str
    status: str
    safety: str
    tool_trace: list[ToolEvent]


class LocalRuntime:
    """A lightweight runtime scaffold until the trained model is plugged in."""

    def __init__(self) -> None:
        self.router = ToolRouter()
        self.supported_shell_cmds = {
            "pwd",
            "ls",
            "cd",
            "mkdir",
            "touch",
            "cat",
            "grep",
            "find",
            "cp",
            "mv",
            "rm",
        }

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _should_use_shell_simulator(self, message: str) -> bool:
        stripped = message.strip()
        if not stripped:
            return False
        try:
            head = shlex.split(stripped)[0]
        except (ValueError, IndexError):
            return False
        return head in self.supported_shell_cmds

    def _tool_event(
        self,
        call: ToolCall,
        policy_decision: str,
        result: dict,
    ) -> ToolEvent:
        return ToolEvent(
            tool_name=call.tool_name,
            arguments=call.arguments,
            policy_decision=policy_decision,
            result=result,
            timestamp=self._now(),
        )

    def chat(
        self,
        message: str,
        confirmed: bool = False,
        max_tool_hops: int = 2,
        tool_timeout_sec: float = 5.0,
    ) -> ChatResult:
        message = message.strip()
        if max_tool_hops < 1:
            return ChatResult(
                answer="Tool hop limit must be at least 1.",
                status="blocked",
                safety="blocked",
                tool_trace=[],
            )

        tool_trace: list[ToolEvent] = []
        if message.startswith("man "):
            topic = message.split(maxsplit=1)[1]
            call = ToolCall(tool_name="man_lookup", arguments={"topic": topic}, reason="manual_query")
            start = time.monotonic()
            try:
                result = self.router.route(call, confirmed=confirmed)
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                tool_trace.append(
                    self._tool_event(
                        call,
                        "blocked",
                        {"error": "tool_runtime_error", "detail": str(exc)},
                    )
                )
                return ChatResult(
                    answer="Tool execution failed. Please retry.",
                    status="blocked",
                    safety="blocked",
                    tool_trace=tool_trace,
                )
            if time.monotonic() - start > tool_timeout_sec:
                tool_trace.append(
                    self._tool_event(call, "blocked", {"error": "tool_timeout"})
                )
                return ChatResult(
                    answer="Tool timed out. Please retry.",
                    status="blocked",
                    safety="blocked",
                    tool_trace=tool_trace,
                )
            tool_trace.append(
                self._tool_event(call, result.safety, result.output)
            )
            answer = result.output.get("text", "no entry")
            return ChatResult(
                answer=answer,
                status="completed" if result.ok else "blocked",
                safety=result.safety,
                tool_trace=tool_trace,
            )

        if self._should_use_shell_simulator(message):
            call = ToolCall(
                tool_name="shell_simulator",
                arguments={"command": message},
                reason="command_request",
                safety_level="safe",
            )
            start = time.monotonic()
            try:
                result = self.router.route(call, confirmed=confirmed)
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                tool_trace.append(
                    self._tool_event(
                        call,
                        "blocked",
                        {"error": "tool_runtime_error", "detail": str(exc)},
                    )
                )
                return ChatResult(
                    answer="Tool execution failed. Please retry.",
                    status="blocked",
                    safety="blocked",
                    tool_trace=tool_trace,
                )
            if time.monotonic() - start > tool_timeout_sec:
                tool_trace.append(self._tool_event(call, "blocked", {"error": "tool_timeout"}))
                return ChatResult(
                    answer="Tool timed out. Please retry.",
                    status="blocked",
                    safety="blocked",
                    tool_trace=tool_trace,
                )

            tool_trace.append(self._tool_event(call, result.safety, result.output))

            if result.safety == "warn" and result.output.get("error") == "confirmation_required":
                return ChatResult(
                    answer="This command can modify state and requires confirmation. Resend with confirmed=true.",
                    status="needs_confirmation",
                    safety="warn",
                    tool_trace=tool_trace,
                )
            if result.safety == "blocked":
                reason = str(result.output.get("reason", result.output.get("error", "blocked")))
                return ChatResult(
                    answer=f"Command blocked by safety policy: {reason}",
                    status="blocked",
                    safety="blocked",
                    tool_trace=tool_trace,
                )

            output = result.output
            answer = output.get("simulated_stdout") or output.get("simulated_stderr") or "ok"
            return ChatResult(
                answer=answer.strip(),
                status="completed" if result.ok else "blocked",
                safety=result.safety,
                tool_trace=tool_trace,
            )

        answer = (
            "OS-LM runtime scaffold active. Ask an OS question or send a POSIX command. "
            "Commands are handled via policy-gated simulation."
        )
        return ChatResult(
            answer=answer,
            status="completed",
            safety="safe",
            tool_trace=[],
        )
