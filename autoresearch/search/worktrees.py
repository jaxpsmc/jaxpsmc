"""Git operations for one candidate. The original checkout may contain local edits."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import subprocess
from uuid import uuid4

from ..contracts import _revision


def _git(directory: Path, *args: str, message: str | None = None) -> str:
    # An inherited Git hook/IDE environment can silently redirect the index or HEAD.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    result = subprocess.run(
        ["git", "-C", str(directory), *args], env=env, input=message,
        text=True, encoding="utf-8", errors="replace", capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"Git failed in {directory}: {result.stderr.strip()}")
    return result.stdout


@dataclass(frozen=True, slots=True)
class Worktree:
    path: Path
    branch: str
    parent: str

    @classmethod
    def create(cls, repository: Path, directory: Path, parent: str) -> Worktree:
        """Allocate a fresh checkout and durable local branch at the exact parent."""
        _revision(parent)
        root = Path(_git(repository, "rev-parse", "--show-toplevel").strip()).resolve()
        directory = directory.resolve()
        if directory.is_relative_to(root):
            raise ValueError("place candidate worktrees outside the source checkout")
        if _git(root, "cat-file", "-t", parent).strip() != "commit":
            raise ValueError("parent must identify a commit")
        directory.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        path = directory / token
        branch = f"autoresearch/{token}"
        _git(root, "worktree", "add", "-b", branch, str(path), parent)
        return cls(path, branch, parent)

    def verify(self, expected: str, *, clean: bool = True) -> None:
        """Detect role-side commits, branch switches, and unexpected worktree edits."""
        _revision(expected)
        if _git(self.path, "symbolic-ref", "HEAD").strip() != f"refs/heads/{self.branch}":
            raise RuntimeError("candidate worktree switched branches")
        if _git(self.path, "rev-parse", "HEAD").strip() != expected:
            raise RuntimeError("candidate revision changed outside the controller")
        if clean and _git(self.path, "status", "--porcelain=v1", "--untracked-files=all"):
            raise RuntimeError("candidate worktree contains unexpected changes")

    def snapshot(self, expected: str, message: str) -> str:
        """Record all nonignored edits. Refuse empty changes and a return to the parent tree."""
        self.verify(expected, clean=False)
        _git(self.path, "add", "--all", "--", ".")
        tree = _git(self.path, "write-tree").strip()
        for revision in (expected, self.parent):
            if tree == _git(self.path, "rev-parse", f"{revision}^{{tree}}").strip():
                raise ValueError("candidate or repair produced no effective change")
        commit = _git(self.path, "commit-tree", tree, "-p", expected, message=message).strip()
        _git(self.path, "update-ref", f"refs/heads/{self.branch}", commit, expected)
        self.verify(commit)
        return commit

    def diff(self, revision: str) -> str:
        """Return the cumulative patch against the selected research parent, including repairs."""
        self.verify(revision)
        return _git(self.path, "diff", "--no-ext-diff", "--no-textconv", "--binary",
                    "--no-color", self.parent, revision, "--")
