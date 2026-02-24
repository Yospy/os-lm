from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError

from oslm.sim.command_policy import classify_command
from oslm.sim.shell_simulator import ShellSimulator, ShellState


class ToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    safety_level: str = "safe"


class ToolResult(BaseModel):
    ok: bool
    safety: str
    output: dict[str, Any]


class ToolRouter:
    def __init__(self) -> None:
        self.sim = ShellSimulator(ShellState())
        self.allowed_tools = {
            "shell_simulator",
            "man_lookup",
            "file_tree_readonly",
            "safety_checker",
        }

    def parse_call(self, payload: dict[str, Any]) -> ToolCall:
        try:
            return ToolCall.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

    def route(self, call: ToolCall, confirmed: bool = False) -> ToolResult:
        if call.tool_name not in self.allowed_tools:
            return ToolResult(ok=False, safety="blocked", output={"error": "tool_not_allowed"})

        if call.tool_name == "safety_checker":
            cmd = str(call.arguments.get("command", ""))
            decision = classify_command(cmd)
            return ToolResult(ok=True, safety=decision.safety, output=decision.__dict__)

        if call.tool_name == "man_lookup":
            topic = str(call.arguments.get("topic", "")).strip().lower()
            manual = {
                "ls": "ls: list directory contents. Common flags: -l -a -h",
                "grep": "grep: print lines matching a pattern. Common flags: -R -n -i",
                "find": "find: search for files in a directory hierarchy.",
                "pwd": "pwd: print current working directory.",
            }
            return ToolResult(ok=True, safety="safe", output={"topic": topic, "text": manual.get(topic, "no entry")})

        if call.tool_name == "file_tree_readonly":
            root = str(call.arguments.get("root", "/home/user"))
            entries = []
            for directory in sorted(self.sim.state.dirs):
                if directory.startswith(root):
                    entries.append({"type": "dir", "path": directory})
            for file_path in sorted(self.sim.state.files):
                if file_path.startswith(root):
                    entries.append({"type": "file", "path": file_path})
            return ToolResult(ok=True, safety="safe", output={"entries": entries})

        if call.tool_name == "shell_simulator":
            command = str(call.arguments.get("command", ""))
            decision = classify_command(command)
            if decision.safety == "warn" and not confirmed:
                return ToolResult(
                    ok=False,
                    safety="warn",
                    output={
                        "error": "confirmation_required",
                        "reason": decision.reason,
                        "needs_confirmation": decision.needs_confirmation,
                    },
                )
            result = self.sim.run(command)
            payload = dict(result.__dict__)
            payload["reason"] = decision.reason
            payload["needs_confirmation"] = decision.needs_confirmation
            return ToolResult(ok=result.exit_code == 0, safety=result.safety, output=payload)

        return ToolResult(ok=False, safety="blocked", output={"error": "unreachable"})
