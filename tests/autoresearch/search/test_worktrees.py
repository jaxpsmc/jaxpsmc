"""Integration tests against disposable Git repositories and linked worktrees."""

import os
import shutil
import subprocess

import pytest

from autoresearch.search.worktrees import Worktree


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("Git is required")
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    root = tmp_path / "source"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Test Author")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "core.autocrlf", "false")
    git(root, "config", "core.hooksPath", str(tmp_path / "no-hooks"))
    for name, data in {
        "tracked.txt": b"original\n",
        "remove.txt": b"remove\n",
        ".gitignore": b"ignored.txt\n",
    }.items():
        (root / name).write_bytes(data)
    git(root, "add", ".")
    git(root, "commit", "-qm", "root")
    parent = git(root, "rev-parse", "HEAD")
    return root, tmp_path / "worktrees", parent


def test_isolated_worktree_snapshots_and_cumulative_repairs(repo, monkeypatch):
    root, directory, parent = repo
    (root / "tracked.txt").write_bytes(b"staged source\n")
    git(root, "add", "tracked.txt")
    (root / "tracked.txt").write_bytes(b"unstaged source\n")
    (root / "local.txt").touch()
    original_status = git(root, "status", "--porcelain")
    original_index = git(root, "diff", "--cached")

    with monkeypatch.context() as environment:
        environment.setenv("GIT_INDEX_FILE", str(directory.parent / "wrong-index"))
        environment.setenv("GIT_DIR", str(directory.parent / "wrong-repository"))
        worktree = Worktree.create(root, directory, parent)
    sibling = Worktree.create(root, directory, parent)
    assert worktree.path != sibling.path
    assert worktree.branch != sibling.branch
    assert (worktree.path / "tracked.txt").read_bytes() == b"original\n"
    worktree.verify(parent)
    (worktree.path / "tracked.txt").write_bytes(b"candidate\n")
    (worktree.path / "remove.txt").unlink()
    (worktree.path / "new.bin").write_bytes(b"\0\xff")
    (worktree.path / "ignored.txt").touch()
    first = worktree.snapshot(parent, "candidate snapshot")
    (worktree.path / "tracked.txt").write_bytes(b"repaired\n")
    second = worktree.snapshot(first, "repair snapshot")

    assert git(worktree.path, "rev-parse", f"{first}^") == parent
    assert git(worktree.path, "rev-parse", f"{second}^") == first
    assert git(root, "rev-parse", worktree.branch) == second
    assert git(worktree.path, "log", "-1", "--format=%s") == "repair snapshot"
    patch = worktree.diff(second)
    assert "-original" in patch
    assert "+repaired" in patch
    assert "+candidate" not in patch
    assert "deleted file mode" in patch
    assert "GIT binary patch" in patch
    assert "ignored.txt" not in patch
    sibling.verify(parent)
    assert git(root, "rev-parse", "HEAD") == parent
    assert git(root, "status", "--porcelain") == original_status
    assert git(root, "diff", "--cached") == original_index


def test_create_rejects_inside_checkout_invalid_revision_and_noncommit(repo):
    root, directory, parent = repo
    with pytest.raises(ValueError, match="outside the source checkout"):
        Worktree.create(root, root / "nested", parent)
    with pytest.raises(ValueError, match="Git commit ID"):
        Worktree.create(root, directory, "HEAD")
    with pytest.raises(ValueError, match="must identify a commit"):
        Worktree.create(root, directory, git(root, "rev-parse", "HEAD^{tree}"))
    with pytest.raises(RuntimeError, match="Git failed"):
        Worktree.create(root, directory, "0" * len(parent))
    assert not directory.exists()


@pytest.mark.parametrize("mutation", ["untracked", "tracked", "revision", "branch"])
def test_verify_rejects_role_side_changes(repo, mutation):
    wt = Worktree.create(*repo)
    if mutation == "untracked":
        (wt.path / "surprise.txt").touch()
    elif mutation == "tracked":
        (wt.path / "tracked.txt").write_bytes(b"dirty\n")
    elif mutation == "revision":
        git(wt.path, "commit", "--allow-empty", "-qm", "role made commit")
    else:
        git(wt.path, "checkout", "-qb", "role-switched-branch")
    messages = dict(
        untracked="unexpected changes",
        tracked="unexpected changes",
        revision="revision changed",
        branch="switched branches",
    )
    with pytest.raises(RuntimeError, match=messages[mutation]):
        wt.verify(wt.parent)
    if mutation in {"untracked", "tracked"}:
        wt.verify(wt.parent, clean=False)
    else:
        with pytest.raises(RuntimeError, match=messages[mutation]):
            wt.snapshot(wt.parent, "cannot adopt role commit")


def test_snapshot_rejects_empty_change_and_repair_equal_to_research_parent(repo):
    wt = Worktree.create(*repo)
    with pytest.raises(ValueError, match="no effective change"):
        wt.snapshot(wt.parent, "empty")
    path = wt.path / "tracked.txt"
    path.write_bytes(b"changed\n")
    first = wt.snapshot(wt.parent, "change")
    with pytest.raises(ValueError, match="no effective change"):
        wt.snapshot(first, "empty repair")
    path.write_bytes(b"original\n")
    with pytest.raises(ValueError, match="no effective change"):
        wt.snapshot(first, "revert")
    assert git(wt.path, "rev-parse", "HEAD") == first


def test_developed_repair_is_persisted_at_the_reviewed_git_revision(repo, monkeypatch):
    import json
    from types import SimpleNamespace

    from autoresearch.config import Evaluation
    from autoresearch.contracts import Candidate
    from autoresearch.search import workflow
    from autoresearch.search.tree import ResearchTree

    root, directory, parent_revision = repo
    wt = Worktree.create(root, directory, parent_revision)
    parent = Candidate("baseline", parent_revision, None)
    cfg = SimpleNamespace(
        prompt="",
        literature=(),
        gaussian_json="{}",
        sampler_json="{}",
        device="cpu",
        timing="cold",
        evaluation=Evaluation(0.05, 2, 1, 1, ()),
        agents=object(),
        search=SimpleNamespace(max_review_repairs=1),
    )
    attempts = 0

    def role(roles, name, prompt, path, *, timeout):
        nonlocal attempts
        assert path == wt.path
        if name == "planner":
            return json.dumps(
                dict(
                    method_family="cache",
                    mechanism="reuse weights",
                    sources=["paper §2"],
                    smc_justification="same weights",
                    expected_saving="fewer calls",
                    falsification="compare paired samples",
                )
            )
        if name == "coder":
            attempts += 1
            if attempts == 2:
                assert "fix correction" in prompt
            (path / "tracked.txt").write_bytes(
                f"candidate attempt {attempts}\n".encode()
            )
            return "implemented"
        assert name == "reviewer"
        assert "+candidate attempt " + str(attempts) in prompt
        return json.dumps(
            dict(
                method_family="verified cache",
                approved=attempts == 2,
                rationale="fix correction" if attempts == 1 else "correction verified",
            )
        )

    monkeypatch.setattr(workflow, "run_role", role)
    node, reviews = workflow.develop_candidate(
        cfg, parent, "child", wt, history="[]", timeout=10
    )
    db = directory / "tree.sqlite"
    digest = "f" * 64
    ResearchTree(db, parent, digest).add_candidate(node, reviews)
    reopened = ResearchTree(db, parent, digest)
    assert reopened.candidates() == (parent, node)
    assert reopened.reviews("child") == reviews
    assert not reviews[0].approved
    assert reviews[1].approves(node)
    assert git(wt.path, "rev-parse", "HEAD") == node.revision
    assert git(wt.path, "rev-parse", "HEAD^") == reviews[0].revision
    assert git(root, "rev-parse", "HEAD") == parent_revision
