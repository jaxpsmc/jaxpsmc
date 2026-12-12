"""Proposal validation and revision-bound review and repair orchestration."""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from autoresearch.config import Evaluation
from autoresearch.contracts import Candidate
from autoresearch.search import workflow

ROOT = Candidate("baseline", "a" * 40, None)
PLAN = dict(
    method_family="cache",
    mechanism="reuse weights",
    sources=["paper §2"],
    smc_justification="same weights",
    expected_saving="fewer calls",
    falsification="compare paired samples",
)


@dataclass
class FakeWorktree:
    path: object
    events: list
    parent: str = ROOT.revision
    current: str = ROOT.revision
    dirty: bool = False
    commits: int = 0

    def verify(self, expected):
        self.events.append(("verify", expected))
        if self.dirty or self.current != expected:
            raise RuntimeError("worktree integrity check failed")

    def snapshot(self, expected, message):
        assert self.current == expected
        assert self.dirty
        self.commits += 1
        self.current = f"{self.commits:040x}"
        self.dirty = False
        self.events.append(("snapshot", expected, self.current, message))
        return self.current

    def diff(self, revision):
        assert revision == self.current
        return f"diff from {self.parent} to {revision}"


@pytest.fixture
def development(tmp_path, monkeypatch):
    paper = tmp_path / "paper.md"
    paper.write_bytes("\ufeff  Results §2  \n".encode())
    cfg = SimpleNamespace(
        prompt="Research brief",
        literature=((paper, hashlib.sha256(paper.read_bytes()).hexdigest()),),
        gaussian_json='{"dimension":2}',
        sampler_json='{"particles":32}',
        device="cpu",
        timing="warm",
        evaluation=Evaluation(0.05, 2, 1.2, 0.9, ()),
        agents=object(),
        search=SimpleNamespace(max_review_repairs=1),
    )
    worktree = FakeWorktree(tmp_path, [])
    state = SimpleNamespace(
        cfg=cfg,
        worktree=worktree,
        paper=paper,
        planner=json.dumps(PLAN),
        reviews=[],
        prompts=[],
        mutate_role=None,
        coder_error=None,
    )

    def role(roles, name, prompt, path, *, timeout):
        assert roles is cfg.agents
        assert path == tmp_path
        assert timeout == 20
        state.prompts.append((name, prompt))
        worktree.events.append((name, worktree.current))
        if name == state.mutate_role:
            worktree.dirty = True
        if name == "planner":
            return state.planner
        if name == "coder":
            worktree.dirty = True
            if state.coder_error:
                raise state.coder_error
            return "implemented"
        return state.reviews.pop(0)

    monkeypatch.setattr(workflow, "run_role", role)
    state.run = lambda name="child": workflow.develop_candidate(
        cfg,
        ROOT,
        name,
        worktree,
        history='[{"score":0.2}]',
        timeout=20,
    )
    return state


def review(approved, rationale="verified correction"):
    return json.dumps(
        dict(approved=approved, rationale=rationale, method_family="verified cache")
    )


@pytest.mark.parametrize(
    ("approved", "budget", "attempts"),
    [
        ([True], 2, 1),
        ([False, True], 1, 2),
        ([False, False], 1, 2),
        ([False], 0, 1),
    ],
)
def test_review_controls_repairs_and_binds_final_revision(
    development, approved, budget, attempts
):
    state = development
    state.cfg.search.max_review_repairs = budget
    if budget == 0:
        state.cfg.prompt = ""
    state.reviews = [review(ok, f"reason {i}") for i, ok in enumerate(approved)]
    node, reviews = state.run()
    assert node.proposal.parent_id == ROOT.candidate_id
    assert node.proposal.sources == ("paper §2",)
    assert node.revision == reviews[-1].revision == state.worktree.current
    assert [r.approves(node) for r in reviews] == [False] * (attempts - 1) + [
        approved[-1]
    ]
    assert [r.method_family for r in reviews] == ["verified cache"] * attempts
    assert [name for name, _ in state.prompts] == [
        "planner",
        *(["coder", "reviewer"] * attempts),
    ]
    events = state.worktree.events
    assert events[:3] == [
        ("verify", ROOT.revision),
        ("planner", ROOT.revision),
        ("verify", ROOT.revision),
    ]
    for i, r in enumerate(reviews):
        offset = 3 + i * 4
        previous = ROOT.revision if i == 0 else reviews[i - 1].revision
        assert events[offset : offset + 4] == [
            ("coder", previous),
            ("snapshot", previous, r.revision, f"Autoresearch child, revision {i + 1}"),
            ("reviewer", r.revision),
            ("verify", r.revision),
        ]
        reviewer_prompt = state.prompts[2 + 2 * i][1]
        assert f"diff from {ROOT.revision} to {r.revision}" in reviewer_prompt
        assert '"text": "Results §2"' in reviewer_prompt
    planner_prompt = state.prompts[0][1]
    assert planner_prompt.startswith("Research brief\n\n" if budget else "Inspect")
    assert '"candidate_id": "child"' in planner_prompt
    assert '"gaussian": {"dimension": 2}' in planner_prompt
    assert '"sampler": {"particles": 32}' in planner_prompt
    assert '"text": "Results §2"' in planner_prompt
    assert state.cfg.literature[0][1] in planner_prompt
    assert "Review to address" not in state.prompts[1][1]
    if attempts == 2:
        assert "\nReview to address:\nreason 0" in state.prompts[3][1]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("[]", "one JSON object"),
        ('{"method_family":"a","method_family":"b"}', "duplicate key"),
        ("markdown", "Expecting value"),
        (json.dumps({**PLAN, "unknown": 1}), "with fields"),
        (json.dumps({**PLAN, "method_family": None}), "method_family"),
        (json.dumps({**PLAN, "method_family": " "}), "method_family"),
        (json.dumps({**PLAN, "sources": "paper"}), "JSON array"),
        (json.dumps({**PLAN, "sources": []}), "source citations"),
    ],
)
def test_invalid_planner_response_stops_before_coding(development, payload, message):
    development.planner = payload
    with pytest.raises(ValueError, match=message):
        development.run()
    assert [role for role, _ in development.prompts] == ["planner"]
    assert development.worktree.commits == 0


@pytest.mark.parametrize("value", [1, "true", None])
def test_review_requires_boolean_approval(development, value):
    development.reviews = [review(value)]
    with pytest.raises(ValueError, match="approved must be boolean"):
        development.run()
    assert development.worktree.commits == 1
    assert len(development.prompts) == 3


@pytest.mark.parametrize("role", ["planner", "reviewer"])
def test_read_only_role_mutation_is_detected_before_response_is_used(development, role):
    development.mutate_role = role
    development.reviews = ["invalid JSON"]
    with pytest.raises(RuntimeError, match="integrity check failed"):
        development.run()
    assert development.prompts[-1][0] == role
    assert development.worktree.dirty
    assert development.worktree.commits == (0 if role == "planner" else 1)


def test_coder_failure_preserves_worktree_without_commit_or_review(development):
    development.coder_error = TimeoutError("coder deadline")
    with pytest.raises(TimeoutError, match="coder deadline"):
        development.run()
    assert [name for name, _ in development.prompts] == ["planner", "coder"]
    assert development.worktree.dirty
    assert development.worktree.current == ROOT.revision


@pytest.mark.parametrize("name", ["", "  ", "baseline", None])
def test_candidate_id_validated_before_worktree_or_agent(development, name):
    with pytest.raises(ValueError, match="distinct nonempty candidate ID"):
        development.run(name)
    assert development.worktree.events == []


def test_wrong_parent_rejected_before_agent(development):
    development.worktree.parent = "b" * 40
    with pytest.raises(ValueError, match="worktree parent"):
        development.run()
    assert development.worktree.events == []


@pytest.mark.parametrize("changed", [True, False])
def test_changed_or_empty_literature_stops_before_agent(development, changed):
    paper = development.paper
    paper.write_bytes(b"  \n")
    if not changed:
        development.cfg.literature = (
            (paper, hashlib.sha256(paper.read_bytes()).hexdigest()),
        )
    with pytest.raises(
        ValueError, match="literature changed" if changed else "no extractable text"
    ):
        development.run()
    assert development.prompts == []


@pytest.mark.parametrize("poppler_available", [True, False])
def test_pdf_extraction_command_and_missing_poppler(
    development, monkeypatch, poppler_available
):
    paper = development.paper.with_suffix(".PDF")
    data = b"%PDF fixture"
    paper.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    development.cfg.literature = ((paper, digest),)

    def convert(command, *, input, capture_output, check):
        assert command == ["pdftotext", "-enc", "UTF-8", "-", "-"]
        assert input == data
        assert capture_output
        assert check
        if not poppler_available:
            raise FileNotFoundError("pdftotext")
        return subprocess.CompletedProcess(command, 0, "Extracted §2".encode())

    monkeypatch.setattr(workflow.subprocess, "run", convert)
    if poppler_available:
        development.reviews = [review(True)]
        development.run()
        assert '"text": "Extracted §2"' in development.prompts[0][1]
    else:
        with pytest.raises(RuntimeError, match="requires Poppler"):
            development.run()
        assert development.prompts == []
