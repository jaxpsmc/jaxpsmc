"""SQLite campaign identity, transaction rollback, and immutable history."""

import sqlite3
from dataclasses import replace

import pytest

from autoresearch.contracts import (
    Candidate,
    Decision,
    Proposal,
    Review,
    RunRequest,
    RunResult,
    RunStatus,
    Verdict,
)
from autoresearch.search.tree import ResearchTree

ROOT = Candidate("baseline", "a" * 40, None)
DIGEST = "f" * 64
PROPOSAL = Proposal(
    "baseline",
    "reuse weights",
    ("paper §2",),
    "same weights",
    "fewer calls",
    "compare paired samples",
    "cache",
)
CHILD = Candidate("child", "c" * 40, PROPOSAL)
REPAIR = Review("child", "b" * 40, False, "fix correction", "cache")
APPROVE = Review("child", CHILD.revision, True, "verified", "verified cache")


@pytest.fixture
def tree(tmp_path):
    return ResearchTree(tmp_path / "results" / "tree.sqlite", ROOT, DIGEST)


def result(node=CHILD, *, seed=7, status=RunStatus.COMPLETED):
    req = RunRequest(
        node.candidate_id, node.revision, "e" * 40, DIGEST, DIGEST, DIGEST, seed
    )
    if status is RunStatus.COMPLETED:
        return RunResult(req, status, 1.0, 1.0, DIGEST)
    return RunResult(req, status, None, None, None, "terminated")


def test_reopen_round_trips_order_and_replays_identical_writes(tree):
    failed = Candidate("failed", "d" * 40, replace(PROPOSAL, parent_id="child"))
    rejection = Review("failed", failed.revision, False, "still incorrect")
    tree.add_candidate(CHILD, (REPAIR, APPROVE))
    tree.add_candidate(failed, (rejection,))
    runs = (result(seed=11), result(seed=7, status=RunStatus.TIMEOUT))
    for run in runs:
        tree.record_run(run)
    baseline_run = result(ROOT)
    tree.record_run(baseline_run)
    decisions = (
        Decision("child", "baseline", Verdict.QUALIFIED, "passes"),
        Decision("failed", "child", Verdict.REJECTED, "fails"),
        Decision("failed", "baseline", Verdict.INCONCLUSIVE, "uncertain"),
    )
    for decision in decisions:
        tree.record_decision(decision)

    reopened = ResearchTree(tree.path, ROOT, DIGEST)
    reopened.add_candidate(CHILD, (REPAIR, APPROVE))
    reopened.add_candidate(failed, (rejection,))
    for run in (baseline_run, *runs):
        reopened.record_run(run)
    for decision in decisions:
        reopened.record_decision(decision)

    assert reopened.candidates() == (ROOT, CHILD, failed)
    assert reopened.reviews("baseline") == ()
    assert reopened.reviews("child") == (REPAIR, APPROVE)
    assert reopened.reviews("failed") == (rejection,)
    assert reopened.runs("baseline") == (baseline_run,)
    assert reopened.runs("child") == runs
    assert reopened.runs("child")[1].status is RunStatus.TIMEOUT
    assert reopened.decisions("failed") == decisions[1:]
    assert reopened.decisions("child")[0].verdict is Verdict.QUALIFIED


def test_reopen_rejects_changed_identity_without_changing_tree(tree):
    for baseline, digest in [
        (replace(ROOT, revision="b" * 40), DIGEST),
        (ROOT, "e" * 64),
    ]:
        with pytest.raises(ValueError, match="differs from the saved tree"):
            ResearchTree(tree.path, baseline, digest)
    assert ResearchTree(tree.path, ROOT, DIGEST).candidates() == (ROOT,)


def test_initialization_validates_root_and_digest(tmp_path):
    path = tmp_path / "tree.sqlite"
    with pytest.raises(ValueError, match="must be a root"):
        ResearchTree(path, CHILD, DIGEST)
    with pytest.raises(ValueError, match="SHA-256"):
        ResearchTree(path, ROOT, "bad")
    assert not path.exists()


@pytest.mark.parametrize(
    ("node", "reviews", "message"),
    [
        (ROOT, (APPROVE,), "needs its proposal"),
        (CHILD, (), "revision history"),
        (CHILD, (replace(APPROVE, candidate_id="sibling"),), "another candidate"),
        (CHILD, (REPAIR,), "final candidate revision"),
        (CHILD, (replace(REPAIR, approved=True), APPROVE), "final candidate revision"),
        (
            CHILD,
            (replace(REPAIR, revision=CHILD.revision), APPROVE),
            "duplicate revision",
        ),
        (
            replace(CHILD, proposal=replace(PROPOSAL, parent_id="absent")),
            (APPROVE,),
            "unknown parent",
        ),
    ],
)
def test_invalid_candidate_history_is_never_persisted(tree, node, reviews, message):
    with pytest.raises(ValueError, match=message):
        tree.add_candidate(node, reviews)
    assert tree.candidates() == (ROOT,)
    tree.add_candidate(CHILD, (REPAIR, APPROVE))
    assert tree.reviews("child") == (REPAIR, APPROVE)


def test_conflicting_candidate_run_and_decision_replays_preserve_originals(tree):
    tree.add_candidate(CHILD, (APPROVE,))
    with pytest.raises(ValueError, match="different history"):
        tree.add_candidate(CHILD, (replace(APPROVE, rationale="changed"),))
    run = result()
    tree.record_run(run)
    with pytest.raises(ValueError, match="different result"):
        tree.record_run(replace(run, sampling_seconds=9))
    decision = Decision("child", "baseline", Verdict.QUALIFIED, "passes")
    tree.record_decision(decision)
    with pytest.raises(ValueError, match="different final decision"):
        tree.record_decision(replace(decision, verdict=Verdict.REJECTED))
    assert tree.reviews("child") == (APPROVE,)
    assert tree.runs("child") == (run,)
    assert tree.decisions("child") == (decision,)


@pytest.mark.parametrize(
    "scenario", ["configuration", "revision", "unapproved", "unknown"]
)
def test_run_requires_approved_current_revision_and_campaign(tree, scenario):
    run = result()
    if scenario != "unknown":
        tree.add_candidate(
            CHILD, (replace(APPROVE, approved=scenario != "unapproved"),)
        )
    if scenario == "configuration":
        run = replace(run, request=replace(run.request, config_digest="e" * 64))
    if scenario == "revision":
        run = replace(run, request=replace(run.request, revision=REPAIR.revision))
    if scenario == "unknown":
        with pytest.raises(KeyError, match="child"):
            tree.record_run(run)
    else:
        with pytest.raises(
            ValueError, match=r"another configuration|evaluable revision"
        ):
            tree.record_run(run)
        assert tree.runs("child") == ()


def test_decision_foreign_key_failure_rolls_back_and_unknown_lookups_raise(tree):
    decision = Decision("child", "baseline", Verdict.QUALIFIED, "verified")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        tree.record_decision(decision)
    for lookup in (tree.reviews, tree.runs, tree.decisions):
        with pytest.raises(KeyError, match="child"):
            lookup("child")
    tree.add_candidate(CHILD, (APPROVE,))
    assert tree.decisions("child") == ()
    tree.record_decision(decision)
    assert tree.decisions("child") == (decision,)
