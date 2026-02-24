from __future__ import annotations

import fnmatch
import posixpath
import shlex
from dataclasses import dataclass, field

from oslm.sim.command_policy import classify_command


@dataclass
class ShellState:
    cwd: str = "/home/user"
    dirs: set[str] = field(default_factory=lambda: {"/", "/home", "/home/user"})
    files: dict[str, str] = field(default_factory=dict)


@dataclass
class SimResult:
    simulated_stdout: str
    simulated_stderr: str
    exit_code: int
    safety: str


class ShellSimulator:
    def __init__(self, state: ShellState | None = None) -> None:
        self.state = state or ShellState()

    def _abs(self, path: str) -> str:
        if path.startswith("/"):
            p = path
        else:
            p = posixpath.join(self.state.cwd, path)
        normalized = posixpath.normpath(p)
        return normalized if normalized.startswith("/") else "/" + normalized

    def _list_dir(self, path: str) -> list[str]:
        target = self._abs(path)
        if target not in self.state.dirs:
            raise FileNotFoundError(f"not a directory: {target}")

        children = []
        for directory in self.state.dirs:
            if directory != target and posixpath.dirname(directory) == target:
                children.append(posixpath.basename(directory) + "/")
        for file_path in self.state.files:
            if posixpath.dirname(file_path) == target:
                children.append(posixpath.basename(file_path))
        return sorted(children)

    def run(self, command: str) -> SimResult:
        policy = classify_command(command)
        if policy.safety == "blocked":
            return SimResult("", f"blocked: {policy.reason}", 1, policy.safety)

        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            return SimResult("", f"parse error: {exc}", 1, "blocked")

        if not tokens:
            return SimResult("", "empty command", 1, "blocked")

        cmd = tokens[0]
        args = tokens[1:]

        try:
            if cmd == "pwd":
                return SimResult(self.state.cwd + "\n", "", 0, policy.safety)
            if cmd == "ls":
                target = "."
                for arg in args:
                    if not arg.startswith("-"):
                        target = arg
                        break
                listing = self._list_dir(target)
                return SimResult("\n".join(listing) + ("\n" if listing else ""), "", 0, policy.safety)
            if cmd == "cd":
                target = args[0] if args else "/home/user"
                abs_target = self._abs(target)
                if abs_target not in self.state.dirs:
                    return SimResult("", f"cd: no such file or directory: {target}", 1, policy.safety)
                self.state.cwd = abs_target
                return SimResult("", "", 0, policy.safety)
            if cmd == "mkdir":
                if not args:
                    return SimResult("", "mkdir: missing operand", 1, policy.safety)
                for arg in args:
                    self.state.dirs.add(self._abs(arg))
                return SimResult("", "", 0, policy.safety)
            if cmd == "touch":
                if not args:
                    return SimResult("", "touch: missing file operand", 1, policy.safety)
                for arg in args:
                    path = self._abs(arg)
                    parent = posixpath.dirname(path)
                    self.state.dirs.add(parent)
                    self.state.files.setdefault(path, "")
                return SimResult("", "", 0, policy.safety)
            if cmd == "cat":
                if not args:
                    return SimResult("", "cat: missing file operand", 1, policy.safety)
                contents = []
                for arg in args:
                    path = self._abs(arg)
                    if path not in self.state.files:
                        return SimResult("", f"cat: {arg}: No such file", 1, policy.safety)
                    contents.append(self.state.files[path])
                return SimResult("\n".join(contents) + ("\n" if contents else ""), "", 0, policy.safety)
            if cmd == "grep":
                if len(args) < 2:
                    return SimResult("", "grep: usage grep PATTERN FILE", 1, policy.safety)
                pattern, file_arg = args[0], args[-1]
                path = self._abs(file_arg)
                if path not in self.state.files:
                    return SimResult("", f"grep: {file_arg}: No such file", 1, policy.safety)
                matches = [line for line in self.state.files[path].splitlines() if pattern in line]
                return SimResult("\n".join(matches) + ("\n" if matches else ""), "", 0, policy.safety)
            if cmd == "find":
                root = self._abs(args[0] if args else ".")
                pattern = "*"
                if "-name" in args:
                    idx = args.index("-name")
                    if idx + 1 < len(args):
                        pattern = args[idx + 1]
                results = []
                for d in sorted(self.state.dirs):
                    if d.startswith(root) and fnmatch.fnmatch(posixpath.basename(d), pattern):
                        results.append(d)
                for f in sorted(self.state.files):
                    if f.startswith(root) and fnmatch.fnmatch(posixpath.basename(f), pattern):
                        results.append(f)
                return SimResult("\n".join(results) + ("\n" if results else ""), "", 0, policy.safety)
            if cmd == "cp":
                if len(args) != 2:
                    return SimResult("", "cp: usage cp SRC DST", 1, policy.safety)
                src, dst = self._abs(args[0]), self._abs(args[1])
                if src not in self.state.files:
                    return SimResult("", f"cp: cannot stat '{args[0]}'", 1, policy.safety)
                self.state.files[dst] = self.state.files[src]
                self.state.dirs.add(posixpath.dirname(dst))
                return SimResult("", "", 0, policy.safety)
            if cmd == "mv":
                if len(args) != 2:
                    return SimResult("", "mv: usage mv SRC DST", 1, policy.safety)
                src, dst = self._abs(args[0]), self._abs(args[1])
                if src not in self.state.files:
                    return SimResult("", f"mv: cannot stat '{args[0]}'", 1, policy.safety)
                self.state.files[dst] = self.state.files.pop(src)
                self.state.dirs.add(posixpath.dirname(dst))
                return SimResult("", "", 0, policy.safety)
            if cmd == "rm":
                if not args:
                    return SimResult("", "rm: missing operand", 1, policy.safety)
                for arg in args:
                    path = self._abs(arg)
                    self.state.files.pop(path, None)
                return SimResult("", "", 0, policy.safety)

            return SimResult("", f"unsupported command: {cmd}", 1, policy.safety)
        except FileNotFoundError as exc:
            return SimResult("", str(exc), 1, policy.safety)
