from __future__ import annotations

from oslm.sim.command_policy import classify_command
from oslm.sim.shell_simulator import ShellSimulator


def test_policy_blocks_dangerous_pattern() -> None:
    d = classify_command("rm -rf /")
    assert d.safety == "blocked"


def test_policy_warns_mutating_command() -> None:
    d = classify_command("rm file.txt")
    assert d.safety == "warn"
    assert d.needs_confirmation


def test_simulator_basic_flow() -> None:
    sim = ShellSimulator()
    assert sim.run("mkdir logs").exit_code == 0
    assert sim.run("touch logs/app.log").exit_code == 0
    res = sim.run("ls logs")
    assert "app.log" in res.simulated_stdout
