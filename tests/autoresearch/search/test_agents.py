"""Provider login checks and role-specific CLI arguments without external calls."""

import json
import subprocess

import pytest

from autoresearch.config import AgentChoice, AgentModels
from autoresearch.search import agents


@pytest.mark.parametrize(
    ("provider", "cli"), [("chatgpt", "codex"), ("claude", "claude")]
)
@pytest.mark.parametrize("role", ["planner", "coder", "reviewer"])
def test_role_dispatch_authentication_and_permissions(
    tmp_path, monkeypatch, provider, cli, role
):
    calls = []
    roles = AgentModels(
        *(AgentChoice(provider, "chosen" if role != "planner" else None),) * 3
    )
    monkeypatch.setattr(agents.shutil, "which", lambda name: str(tmp_path / name))
    launcher = str(tmp_path / cli)

    def invoke(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 1:
            if provider == "chatgpt":
                return subprocess.CompletedProcess(
                    command, 0, "", "Logged in using ChatGPT"
                )
            return subprocess.CompletedProcess(
                command, 0, '{"authMethod":"claude.ai"}', ""
            )
        return subprocess.CompletedProcess(command, 0, "  output\n", "")

    monkeypatch.setattr(agents.subprocess, "run", invoke)
    assert (
        agents.run_role(roles, role, "research prompt", tmp_path, timeout=41)
        == "output"
    )
    login, execution = calls
    assert login[0] == [
        launcher,
        *("login status" if cli == "codex" else "auth status").split(),
    ]
    common = dict(cwd=tmp_path, capture_output=True, encoding="utf-8", errors="replace")
    assert login[1] == dict(common, timeout=30)
    assert execution[1] == dict(common, timeout=41, input="research prompt")
    model = [] if role == "planner" else ["--model", "chosen"]
    if cli == "codex":
        sandbox = "workspace-write" if role == "coder" else "read-only"
        assert execution[0] == [
            launcher,
            "exec",
            "-c",
            'forced_login_method="chatgpt"',
            "--sandbox",
            sandbox,
            *model,
            "-",
        ]
    else:
        tools = "Read,Glob,Grep,Edit,Write" if role == "coder" else "Read,Glob,Grep"
        assert execution[0] == [
            launcher,
            "-p",
            "--output-format",
            "text",
            "--tools",
            tools,
            "--allowedTools",
            tools,
            "--disallowedTools",
            "mcp__*",
            *model,
        ]


@pytest.mark.parametrize(
    ("provider", "code", "stdout"),
    [
        ("chatgpt", 0, "API credentials"),
        ("chatgpt", 1, "Logged in using ChatGPT"),
        ("claude", 0, "malformed JSON"),
        ("claude", 0, "[]"),
        ("claude", 0, '{"authMethod":"api_key"}'),
        ("claude", 1, '{"authMethod":"claude.ai"}'),
    ],
)
def test_role_does_not_execute_without_verified_account(
    tmp_path, monkeypatch, provider, code, stdout
):
    calls = []

    def invoke(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, code, stdout, "")

    monkeypatch.setattr(agents, "_launcher", lambda _: ["cli"])
    monkeypatch.setattr(agents.subprocess, "run", invoke)
    choice = AgentChoice(provider)
    with pytest.raises(RuntimeError, match="Account login for coder was not verified"):
        agents.run_role(
            AgentModels(choice, choice, choice), "coder", "prompt", tmp_path, timeout=10
        )
    assert len(calls) == 1


@pytest.mark.parametrize(("code", "stdout"), [(5, "partial output"), (0, " \n")])
def test_role_rejects_failed_or_empty_response(tmp_path, monkeypatch, code, stdout):
    results = iter([(0, "Logged in using ChatGPT"), (code, stdout)])

    def invoke(command, **kwargs):
        exit_code, output = next(results)
        return subprocess.CompletedProcess(command, exit_code, output, "")

    monkeypatch.setattr(agents, "_launcher", lambda _: ["codex"])
    monkeypatch.setattr(agents.subprocess, "run", invoke)
    choice = AgentChoice("chatgpt")
    with pytest.raises(
        RuntimeError, match=f"reviewer: chatgpt CLI failed \\(exit {code}\\)"
    ):
        agents.run_role(
            AgentModels(choice, choice, choice),
            "reviewer",
            "prompt",
            tmp_path,
            timeout=10,
        )


@pytest.mark.parametrize(
    ("role", "prompt", "timeout", "error"),
    [
        ("other", "prompt", 10, "unknown role"),
        ("planner", " ", 10, "nonempty prompt"),
        ("coder", "prompt", 0, "positive timeout"),
    ],
)
def test_role_checks_inputs_before_launch(
    tmp_path, monkeypatch, role, prompt, timeout, error
):
    monkeypatch.setattr(agents, "_launcher", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match=error):
        agents.run_role(None, role, prompt, tmp_path, timeout=timeout)


@pytest.mark.parametrize(
    ("provider", "program", "package", "bin_map"),
    [
        ("chatgpt", "codex", "@openai/codex", {"codex": "bin/cli.js"}),
        ("claude", "claude", "@anthropic-ai/claude-code", "bin/cli.js"),
    ],
)
def test_windows_shim_uses_node_and_manifest_entry(
    tmp_path, monkeypatch, provider, program, package, bin_map
):
    shim = tmp_path / f"{program}.CMD"
    node = tmp_path / "node.exe"
    locations = {program: str(shim), "node": str(node)}
    monkeypatch.setattr(agents.shutil, "which", locations.get)
    package_root = tmp_path / "node_modules" / package
    script = package_root / "bin" / "cli.js"
    script.parent.mkdir(parents=True)
    (package_root / "package.json").write_text(
        json.dumps({"bin": bin_map}), encoding="utf-8"
    )
    script.touch()
    assert agents._launcher(provider) == [str(node), str(script)]
    locations.pop("node")
    with pytest.raises(RuntimeError, match="Cannot resolve"):
        agents._launcher(provider)
    locations["node"] = str(node)
    script.unlink()
    with pytest.raises(RuntimeError, match="Cannot resolve"):
        agents._launcher(provider)


def test_missing_cli_fails_with_installation_hint(monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Install codex and sign in"):
        agents._launcher("chatgpt")
