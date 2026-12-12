"""Paired inference, terminal decisions, and diagnostic integrity."""

import json
import math
import statistics
from dataclasses import replace
from types import SimpleNamespace

import pytest

from autoresearch.config import Evaluation, QualityLimit
from autoresearch.contracts import (
    Candidate,
    RunRequest,
    RunResult,
    RunStatus,
    Verdict,
    fingerprint,
)
from autoresearch.evaluation.comparison import compare, read_metrics, validate_metrics

BASE = Candidate("baseline", "a" * 40, None)
CHILD = Candidate("candidate", "b" * 40, None)
DIGEST = "c" * 64
METRICS = {
    "mean_error": [-0.1, 0.2],
    "second_moment_error": [0.2, -0.3],
    "mode_mass_error": 1.0,
    "sliced_w2": 0.1,
}


def write_run(node, seed, folder, seconds, metrics, status=RunStatus.COMPLETED):
    req = RunRequest(
        node.candidate_id, node.revision, "d" * 40, DIGEST, DIGEST, DIGEST, seed
    )
    if status is not RunStatus.COMPLETED:
        return RunResult(req, status, None, None, None, "worker stopped")
    record = {"run_id": req.run_id, "metrics": metrics}
    digest = fingerprint(record)
    destination = folder / "sampler_diagnostics" / f"seed_{seed}" / f"{digest}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record), encoding="utf-8")
    return RunResult(req, status, seconds, 1.0, digest)


@pytest.fixture
def paired(tmp_path):
    limits = {
        "mean_error": 0.6,
        "second_moment_error": 0.7,
        "mode_mass_error": 5.0,
        "sliced_w2": 0.3,
    }
    cfg = SimpleNamespace(
        digest=DIGEST,
        sampler_seeds=(7, 11, 19, 23),
        evaluation=Evaluation(
            0.05,
            2,
            1.2,
            0.75,
            tuple(QualityLimit(name, limit, 0.0) for name, limit in limits.items()),
        ),
    )
    child_folder, base_folder = tmp_path / "candidate", tmp_path / "baseline"

    def runs(
        node,
        folder,
        ratios=(2, 2.1, 2.2, 2.3),
        statuses=None,
        *,
        constant=False,
        bad_quality=False,
        one_coordinate=False,
    ):
        result = []
        for i, seed in enumerate(cfg.sampler_seeds):
            k = 0 if constant else i
            sign = (-1) ** i
            metrics = {
                "mean_error": [sign * (0.1 + 0.02 * k), 0.16 + 0.02 * k],
                "second_moment_error": [0.2 + 0.02 * k, -0.3 - 0.01 * k],
                "mode_mass_error": (10.0 if bad_quality else 1.0) + 0.2 * k,
                "sliced_w2": 0.10 + 0.01 * k,
            }
            if one_coordinate:
                metrics["mean_error"] = metrics["mean_error"][:1]
                metrics["second_moment_error"] = metrics["second_moment_error"][:1]
            seconds = (i + 1) if node == CHILD else (i + 1) * ratios[i]
            status = (statuses or {}).get(seed, RunStatus.COMPLETED)
            result.append(write_run(node, seed, folder, seconds, metrics, status))
        return result

    def execute(child=None, base=None):
        if child is None:
            child = runs(CHILD, child_folder)
        if base is None:
            base = runs(BASE, base_folder)
        return compare(cfg, CHILD, child, child_folder, BASE, base, base_folder)

    return SimpleNamespace(
        cfg=cfg,
        child_folder=child_folder,
        base_folder=base_folder,
        runs=runs,
        execute=execute,
    )


def test_diagnostics_accept_signed_coordinates_and_scalar_boundaries():
    validate_metrics({**METRICS, "mode_mass_error": 100, "sliced_w2": 0})
    validate_metrics(METRICS)


@pytest.mark.parametrize(
    ("metrics", "message"),
    [
        ([], "missing mathematical"),
        ({"mean_error": [1]}, "missing mathematical"),
        ({**METRICS, "mean_error": []}, "coordinate vector"),
        ({**METRICS, "mean_error": [[0.1, 0.2]]}, "coordinate vector"),
        ({**METRICS, "mean_error": 0.1}, "coordinate vector"),
        ({**METRICS, "mean_error": [0.1]}, "inconsistent diagnostic"),
        ({**METRICS, "mode_mass_error": 100.01}, "inconsistent diagnostic"),
        ({**METRICS, "mode_mass_error": -0.01}, "nonnegative scalar"),
        ({**METRICS, "sliced_w2": [0.1]}, "nonnegative scalar"),
        ({**METRICS, "sliced_w2": True}, "finite real"),
        ({**METRICS, "sliced_w2": float("inf")}, "finite real"),
        ({**METRICS, "second_moment_error": [0.2, float("nan")]}, "finite real"),
        ({**METRICS, "mean_error": ["0.1", "0.2"]}, "finite real"),
    ],
)
def test_invalid_diagnostics(metrics, message):
    with pytest.raises(ValueError, match=message):
        validate_metrics(metrics)


def test_read_metrics_rejects_tampering_and_cross_run_reuse(tmp_path):
    run = write_run(CHILD, 7, tmp_path, 1.0, METRICS)
    assert read_metrics(run, tmp_path) == METRICS
    wrong_request = replace(run.request, benchmark_digest="f" * 64)
    with pytest.raises(ValueError, match="artifact does not match"):
        read_metrics(replace(run, request=wrong_request), tmp_path)
    path = tmp_path / "sampler_diagnostics" / "seed_7" / f"{run.output_digest}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["metrics"]["sliced_w2"] = 0.11
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact does not match"):
        read_metrics(run, tmp_path)


def test_read_metrics_validates_even_a_correctly_hashed_record(tmp_path):
    run = write_run(CHILD, 7, tmp_path, 1.0, {**METRICS, "sliced_w2": -1})
    with pytest.raises(ValueError, match="nonnegative scalar"):
        read_metrics(run, tmp_path)


def test_read_metrics_propagates_missing_artifact(tmp_path):
    run = write_run(CHILD, 7, tmp_path / "present", 1.0, METRICS)
    with pytest.raises(FileNotFoundError):
        read_metrics(run, tmp_path / "missing")


def test_paired_statistics_use_seed_alignment_log_ratios_and_coordinate_rmse(paired):
    a = paired.runs(CHILD, paired.child_folder)
    b = paired.runs(BASE, paired.base_folder)
    rows, decision = paired.execute(list(reversed(a)), [b[i] for i in (2, 0, 3, 1)])
    assert decision.verdict is Verdict.QUALIFIED
    assert "completed 4/4 vs 4/4, paired 4" in decision.reason
    assert [r.metric for r in rows] == [
        "speedup",
        "mean_error[1]",
        "mean_error[2]",
        "second_moment_error[1]",
        "second_moment_error[2]",
        "mode_mass_error",
        "sliced_w2",
    ]
    assert all(r.paired_runs == 4 for r in rows)
    # One-sided 0.95 quantile for Student t with three degrees of freedom.
    critical = 2.3533634348018264
    speed = rows[0]
    logs = [math.log(x) for x in (2, 2.1, 2.2, 2.3)]
    center = statistics.mean(logs)
    se = statistics.stdev(logs) / 2
    assert speed.effect == pytest.approx(math.exp(center))
    assert speed.lower_bound == pytest.approx(math.exp(center - critical * se))
    assert speed.upper_bound == pytest.approx(math.exp(center + critical * se))
    assert speed.candidate_value == pytest.approx(2.5)
    assert speed.comparator_value == pytest.approx(5.5)
    assert speed.p_value == pytest.approx(0.00015085435245121005, rel=1e-4)

    moment = rows[1]
    squares = [x**2 for x in (0.1, -0.12, 0.14, -0.16)]
    mean_square = statistics.mean(squares)
    radius = critical * statistics.stdev(squares) / 2
    assert (
        moment.effect == moment.candidate_value == pytest.approx(math.sqrt(mean_square))
    )
    assert moment.lower_bound == pytest.approx(math.sqrt(mean_square - radius))
    assert moment.upper_bound == pytest.approx(math.sqrt(mean_square + radius))
    assert 0 < moment.p_value < 0.05
    assert rows[-1].effect == pytest.approx(0.115)


@pytest.mark.parametrize(
    ("scenario", "verdict", "reason", "pairs"),
    [
        ("missing", Verdict.INCONCLUSIVE, "scheduled results missing", 2),
        (
            "low_candidate",
            Verdict.REJECTED,
            "candidate below observed completion floor",
            2,
        ),
        ("low_comparator", Verdict.INCONCLUSIVE, "insufficient comparator", 2),
        ("disjoint", Verdict.INCONCLUSIVE, "matched seeds", 0),
        ("slow", Verdict.REJECTED, "opposite bound beyond margin: speedup", 4),
        (
            "quality",
            Verdict.REJECTED,
            "opposite bound beyond margin: mode_mass_error",
            4,
        ),
        ("constant", Verdict.INCONCLUSIVE, "margin unresolved", 4),
        ("crossing", Verdict.INCONCLUSIVE, "margin unresolved: speedup", 4),
        ("at_floor", Verdict.QUALIFIED, "all development criteria met", 3),
    ],
)
def test_decision_paths(paired, scenario, verdict, reason, pairs):
    a_options, b_options = {}, {}
    failed = RunStatus.FAILED
    if scenario in {"low_candidate", "disjoint", "at_floor"}:
        a_options["statuses"] = (
            {7: failed} if scenario == "at_floor" else {7: failed, 11: failed}
        )
    if scenario == "low_comparator":
        b_options["statuses"] = {7: failed, 11: failed}
    if scenario == "disjoint":
        b_options["statuses"] = {19: failed, 23: failed}
        paired.cfg.evaluation = replace(paired.cfg.evaluation, min_completion_rate=0.5)
    if scenario == "slow":
        b_options["ratios"] = (0.8, 0.81, 0.82, 0.83)
    if scenario == "crossing":
        b_options["ratios"] = (0.9, 1.1, 1.3, 1.5)
    if scenario == "quality":
        a_options["bad_quality"] = True
    if scenario == "constant":
        a_options["constant"] = True
    a = paired.runs(CHILD, paired.child_folder, **a_options)
    b = paired.runs(BASE, paired.base_folder, **b_options)
    if scenario == "missing":
        a = a[:2]
    rows, decision = paired.execute(a, b)
    assert decision.verdict is verdict
    assert reason in decision.reason
    assert f"paired {pairs}" in decision.reason
    assert bool(rows) == bool(pairs)
    assert all(row.paired_runs == pairs for row in rows)
    if scenario == "constant":
        row = rows[-1]
        assert (row.p_value, row.lower_bound, row.upper_bound) == (None, None, None)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("candidate_id", "wrong", "candidate, revision"),
        ("revision", "f" * 40, "candidate, revision"),
        ("config_digest", "f" * 64, "configuration mismatch"),
        ("seed", 100, "unscheduled seed"),
        ("benchmark_digest", "f" * 64, "different target"),
        ("environment_digest", "f" * 64, "environment"),
        ("examples_revision", "f" * 40, "examples revision"),
    ],
)
def test_comparison_rejects_mismatched_run_requests(paired, field, value, message):
    runs = paired.runs(CHILD, paired.child_folder)
    runs[0] = replace(runs[0], request=replace(runs[0].request, **{field: value}))
    with pytest.raises(ValueError, match=message):
        paired.execute(runs)


def test_comparison_rejects_duplicate_seeds(paired):
    runs = paired.runs(CHILD, paired.child_folder)
    with pytest.raises(ValueError, match="duplicate or unscheduled"):
        paired.execute(runs + runs[:1])


def test_comparison_requires_distinct_candidates_and_exact_quality_schema(paired):
    with pytest.raises(ValueError, match="distinct candidates"):
        compare(
            paired.cfg, CHILD, [], paired.child_folder, CHILD, [], paired.child_folder
        )
    ev = paired.cfg.evaluation
    for quality in (ev.quality[:-1], (*ev.quality, QualityLimit("extra", 1, 0))):
        paired.cfg.evaluation = replace(ev, quality=quality)
        with pytest.raises(ValueError, match="requires quality tables"):
            paired.execute([], [])


def test_comparison_rejects_different_coordinate_dimensions_across_arms(paired):
    a = paired.runs(CHILD, paired.child_folder, one_coordinate=True)
    with pytest.raises(ValueError, match="coordinate dimensions differ"):
        paired.execute(a)


def test_quality_uses_candidate_absolute_limit_and_reports_comparator_separately(
    paired,
):
    b = paired.runs(BASE, paired.base_folder, bad_quality=True)
    rows, decision = paired.execute(base=b)
    assert decision.verdict is Verdict.QUALIFIED
    mode = next(row for row in rows if row.metric == "mode_mass_error")
    assert mode.candidate_value == mode.effect == pytest.approx(1.3)
    assert mode.comparator_value == pytest.approx(10.3)
    assert mode.upper_bound < 5.0


def test_one_complete_pair_has_point_estimates_without_inference(paired):
    a = paired.runs(
        CHILD,
        paired.child_folder,
        statuses=dict.fromkeys((11, 19, 23), RunStatus.FAILED),
    )
    paired.cfg.evaluation = replace(paired.cfg.evaluation, min_completion_rate=0.25)
    rows, decision = paired.execute(child=a)
    assert decision.verdict is Verdict.INCONCLUSIVE
    assert "matched seeds" in decision.reason
    assert rows[0].effect == pytest.approx(2.0)
    assert all(row.paired_runs == 1 for row in rows)
    assert all(
        (row.p_value, row.lower_bound, row.upper_bound) == (None, None, None)
        for row in rows
    )


def test_negative_squared_error_lower_bound_is_clamped_before_rmse_display(paired):
    a = [
        write_run(
            CHILD,
            seed,
            paired.child_folder,
            1.0,
            {**METRICS, "mean_error": [value, 0.1]},
        )
        for seed, value in zip(
            paired.cfg.sampler_seeds, (0.0, 0.0, 0.0, 0.5), strict=True
        )
    ]
    rows, _ = paired.execute(child=a)
    row = next(row for row in rows if row.metric == "mean_error[1]")
    assert row.effect == pytest.approx(0.25)
    assert row.lower_bound == 0.0
    assert row.upper_bound > row.effect


def test_underflowed_standard_error_yields_no_inference(paired):
    a = [
        write_run(
            CHILD, seed, paired.child_folder, 1.0, {**METRICS, "sliced_w2": value}
        )
        for seed, value in zip(
            paired.cfg.sampler_seeds, (0.0, 1e-200, 2e-200, 3e-200), strict=True
        )
    ]
    rows, _ = paired.execute(child=a)
    row = next(row for row in rows if row.metric == "sliced_w2")
    assert row.effect == pytest.approx(1.5e-200, abs=0)
    assert (row.p_value, row.lower_bound, row.upper_bound) == (None, None, None)
