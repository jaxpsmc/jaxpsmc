"""Validation and identity tests for host-side research records."""

import hashlib
from dataclasses import replace

import pytest

from autoresearch.contracts import (
    Candidate,
    Comparison,
    Decision,
    Proposal,
    Review,
    RunRequest,
    RunResult,
    RunStatus,
    Verdict,
    fingerprint,
)

REVISION = "a" * 40
DIGEST = "b" * 64
PROPOSAL = Proposal(
    "baseline",
    "cache weights",
    ("paper §2",),
    "same weights",
    "fewer calls",
    "compare paired samples",
)
REQUEST = RunRequest("child", REVISION, "c" * 64, DIGEST, DIGEST, DIGEST, 0)
COMPLETED = RunResult(REQUEST, RunStatus.COMPLETED, 2.0, 1.0, DIGEST)
ROW = Comparison("child", "baseline", "speedup", 2, 1.0, 2.0, 2.0, 0.05, 1.0, 3.0)


def test_fingerprint_matches_canonical_utf8_json():
    expected = hashlib.sha256(b'{"a":{"x":1,"y":2},"z":[3,4]}').hexdigest()
    assert fingerprint({"z": [3, 4], "a": {"y": 2, "x": 1}}) == expected
    assert fingerprint({"a": {"x": 1, "y": 2}, "z": [4, 3]}) != expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_fingerprint_rejects_nonfinite_nested_numbers(value):
    with pytest.raises(ValueError):
        fingerprint({"values": [value]})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("parent_id", "", "parent_id"),
        ("mechanism", " ", "mechanism"),
        ("sources", (), "source citations"),
        ("sources", ["paper"], "source citations"),
        ("sources", (" ",), "source"),
        ("smc_justification", "", "smc_justification"),
        ("expected_saving", "", "expected_saving"),
        ("falsification", "", "falsification"),
        ("method_family", "", "method_family"),
    ],
)
def test_proposal_validation(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(PROPOSAL, **{field: value})


@pytest.mark.parametrize("revision", ["a" * 39, "a" * 41, "A" * 40, "g" * 64, None])
def test_candidate_requires_full_lowercase_commit(revision):
    with pytest.raises(ValueError, match="Git commit ID"):
        Candidate("baseline", revision, None)


@pytest.mark.parametrize("proposal", [PROPOSAL, {"parent_id": "root"}])
def test_candidate_rejects_self_parent_and_nonproposal(proposal):
    with pytest.raises(ValueError, match="distinct parent"):
        Candidate("baseline", REVISION, proposal)


def test_review_only_approves_the_bound_candidate_and_revision():
    child = Candidate("child", "c" * 64, PROPOSAL)
    review = Review("child", child.revision, True, "preserves weights")
    assert replace(review, method_family="weight reuse").approves(child)
    assert review.approves(child)
    assert not review.approves(replace(child, revision=REVISION))
    assert not review.approves(replace(child, candidate_id="sibling"))
    assert not replace(review, approved=False).approves(child)
    with pytest.raises(ValueError, match="boolean"):
        replace(review, approved=1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_id", "sibling"),
        ("revision", "d" * 40),
        ("examples_revision", "d" * 64),
        ("config_digest", "d" * 64),
        ("benchmark_digest", "d" * 64),
        ("environment_digest", "d" * 64),
        ("seed", 2**32 - 1),
    ],
)
def test_run_id_binds_every_request_field(field, value):
    assert replace(REQUEST).run_id == REQUEST.run_id
    assert replace(REQUEST, **{field: value}).run_id != REQUEST.run_id


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.0, "7"])
def test_run_seed_rejects_invalid_values(seed):
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        replace(REQUEST, seed=seed)


@pytest.mark.parametrize(
    "field", ["config_digest", "benchmark_digest", "environment_digest"]
)
def test_run_request_rejects_noncanonical_digest(field):
    with pytest.raises(ValueError, match="SHA-256"):
        replace(REQUEST, **{field: DIGEST.upper()})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("request", None, "invalid request"),
        ("status", "completed", "invalid request or run status"),
        ("sampling_seconds", 0, "positive"),
        ("sampling_seconds", -1, "positive"),
        ("sampling_seconds", float("inf"), "finite"),
        ("sampling_seconds", True, "finite"),
        ("final_beta", -0.01, "final_beta"),
        ("final_beta", 1.01, "final_beta"),
        ("final_beta", float("nan"), "finite"),
        ("output_digest", "abc", "SHA-256"),
        ("sampling_seconds", None, "completed run requires"),
        ("final_beta", None, "completed run requires"),
        ("output_digest", None, "completed run requires"),
    ],
)
def test_completed_run_validation(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(COMPLETED, **{field: value})


@pytest.mark.parametrize(
    "status", [RunStatus.CAP_REACHED, RunStatus.FAILED, RunStatus.TIMEOUT]
)
def test_incomplete_run_requires_reason_and_allows_missing_observations(status):
    result = RunResult(REQUEST, status, None, None, None, "worker stopped")
    assert (result.sampling_seconds, result.final_beta, result.output_digest) == (
        None,
        None,
        None,
    )
    with pytest.raises(ValueError, match="reason for incomplete run"):
        replace(result, detail=" ")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"comparator_id": "child"}, "must differ"),
        ({"paired_runs": True}, "nonnegative integer"),
        ({"paired_runs": -1}, "nonnegative integer"),
        ({"paired_runs": 0}, "effect requires"),
        ({"paired_runs": 1}, "at least two pairs"),
        ({"effect": None}, "requires an effect"),
        ({"p_value": -0.01}, "p_value"),
        ({"p_value": 1.01}, "p_value"),
        ({"lower_bound": 4.0}, "bounds are reversed"),
        ({"candidate_value": float("inf")}, "finite"),
    ],
)
def test_comparison_rejects_invalid_inference(overrides, message):
    with pytest.raises(ValueError, match=message):
        replace(ROW, **overrides)


def test_comparison_supports_missing_and_boundary_inference():
    empty = Comparison(
        "child", "baseline", "speedup", 0, None, None, None, None, None, None
    )
    assert replace(empty, paired_runs=1, effect=0.0).effect == 0.0
    assert replace(ROW, p_value=0.0, upper_bound=ROW.lower_bound).p_value == 0.0
    assert replace(ROW, p_value=1.0, upper_bound=None).p_value == 1.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"comparator_id": "child"}, "invalid comparator"),
        ({"verdict": "qualified"}, "invalid comparator or verdict"),
        ({"reason": ""}, "reason"),
    ],
)
def test_decision_validation(changes, message):
    decision = Decision("child", "baseline", Verdict.QUALIFIED, "passes thresholds")
    with pytest.raises(ValueError, match=message):
        replace(decision, **changes)
