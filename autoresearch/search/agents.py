"""Invoke one locally authenticated, unmodified provider CLI per role session."""

import json
from pathlib import Path
import shutil
import subprocess

from ..config import AgentModels


def _launcher(provider: str) -> list[str]:
    name = "codex" if provider == "chatgpt" else "claude"
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"Install {name} and sign in before running this role.")
    path = Path(executable)
    if path.suffix.lower() in {".cmd", ".bat"}:
        # Windows npm installs generate a shell shim. Invoke its JS entry directly.
        package = "@openai/codex" if name == "codex" else "@anthropic-ai/claude-code"
        root = path.parent / "node_modules" / package
        manifest = root / "package.json"
        node = shutil.which("node")
        if manifest.is_file() and node:
            entry = json.loads(manifest.read_text(encoding="utf-8"))["bin"]
            script = root / (entry if isinstance(entry, str) else entry[name])
            if script.is_file():
                return [node, str(script)]
        raise RuntimeError(f"Cannot resolve {name}'s launcher. Install the official native CLI.")
    return [executable]


def run_role(roles: AgentModels, role: str, prompt: str, worktree: Path, *, timeout: float) -> str:
    """Run after the controller selects a candidate worktree; return final response text."""
    if role not in ("planner", "coder", "reviewer"):
        raise ValueError(f"unknown role: {role}")
    if not prompt.strip() or timeout <= 0:
        raise ValueError("supply a nonempty prompt and positive timeout")
    choice = getattr(roles, role)
    cli = _launcher(choice.provider)
    kw = dict(cwd=worktree, capture_output=True, encoding="utf-8", errors="replace")
    if choice.provider == "chatgpt":
        status = subprocess.run([*cli, "login", "status"], timeout=30, **kw)
        signed_in = "logged in using chatgpt" in (status.stdout + status.stderr).lower()
        sandbox = "workspace-write" if role == "coder" else "read-only"
        args = ["exec", "-c", 'forced_login_method="chatgpt"', "--sandbox", sandbox]
        login = "codex login"
    else:
        status = subprocess.run([*cli, "auth", "status"], timeout=30, **kw)
        try:
            auth = json.loads(status.stdout)
        except ValueError:
            auth = {}
        signed_in = isinstance(auth, dict) and auth.get("authMethod") == "claude.ai"
        tools = "Read,Glob,Grep,Edit,Write" if role == "coder" else "Read,Glob,Grep"
        args = ["-p", "--output-format", "text", "--tools", tools, "--allowedTools", tools,
                "--disallowedTools", "mcp__*"]
        login = "claude auth login"
    if status.returncode or not signed_in:
        raise RuntimeError(f"Account login for {role} was not verified. Run {login}.")
    if choice.model:
        args.extend(["--model", choice.model])
    if choice.provider == "chatgpt":
        args.append("-")
    result = subprocess.run([*cli, *args], input=prompt, timeout=timeout, **kw)
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(f"{role}: {choice.provider} CLI failed (exit {result.returncode}).")
    return result.stdout.strip()
