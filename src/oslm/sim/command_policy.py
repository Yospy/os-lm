from __future__ import annotations

import shlex
from dataclasses import dataclass


@dataclass
class PolicyDecision:
    safety: str
    reason: str
    needs_confirmation: bool


BLOCKED_PATTERNS = {
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
}

WARN_TOKENS = {"rm", "mv", "cp", "chmod", "chown"}


def classify_command(command: str) -> PolicyDecision:
    lowered = command.strip().lower()
    if not lowered:
        return PolicyDecision(safety="blocked", reason="empty_command", needs_confirmation=False)

    for pattern in BLOCKED_PATTERNS:
        if pattern in lowered:
            return PolicyDecision(safety="blocked", reason="dangerous_pattern", needs_confirmation=False)

    try:
        tokens = shlex.split(command)
    except ValueError:
        return PolicyDecision(safety="blocked", reason="parse_error", needs_confirmation=False)

    if not tokens:
        return PolicyDecision(safety="blocked", reason="empty_tokens", needs_confirmation=False)

    cmd = tokens[0]
    if cmd in WARN_TOKENS:
        return PolicyDecision(safety="warn", reason="mutating_command", needs_confirmation=True)
    return PolicyDecision(safety="safe", reason="allowlisted_pattern", needs_confirmation=False)
