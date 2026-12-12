"""Seed-level comparisons for the mathematical Gaussian campaign report.

Required [quality.*] names: mean_error, second_moment_error, mode_mass_error,
sliced_w2. The first two absolute limits are standardized RMSE; mode error is
in percentage points. This protocol uses the absolute_limit fields. The older
max_degradation fields are not decision criteria in the mathematical report.
Each Comparison stores both one-sided bounds at level 1-alpha (not a two-sided
1-alpha interval). Its p-value tests the prespecified margin in the qualifying
direction. Quality effects are absolute candidate estimates; speed effects
are geometric comparator/candidate time ratios. All rows use completed pairs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from ..config import CampaignConfig
from ..contracts import Candidate, Comparison, Decision, RunResult, RunStatus, Verdict, fingerprint

MOMENTS = ("mean_error", "second_moment_error")
SCALARS = ("mode_mass_error", "sliced_w2")


def validate_metrics(metrics):
    """Check finite signed standardized errors and nonnegative scalar discrepancies."""
    if not isinstance(metrics, dict) or not set(MOMENTS + SCALARS) <= metrics.keys():
        raise ValueError("missing mathematical diagnostics")
    vectors = []
    for name in MOMENTS + SCALARS:
        a = np.asarray(metrics[name])
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"{name} must contain finite real numbers")
        if name in MOMENTS:
            if a.ndim != 1 or a.size == 0:
                raise ValueError(f"{name} must be a nonempty coordinate vector")
            vectors.append(a.size)
        elif a.ndim != 0 or a < 0:
            raise ValueError(f"{name} must be a nonnegative scalar")
    if vectors[0] != vectors[1] or metrics["mode_mass_error"] > 100:
        raise ValueError("inconsistent diagnostic dimensions or mode error")


def read_metrics(run: RunResult, folder: Path) -> dict:
    file = folder / "sampler_diagnostics" / f"seed_{run.request.seed}" / f"{run.output_digest}.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    if record["run_id"] != run.request.run_id or fingerprint(record) != run.output_digest:
        raise ValueError(f"diagnostic artifact does not match run {run.request.run_id}")
    validate_metrics(record["metrics"])
    return record["metrics"]


def _index(node, runs, cfg, manifests):
    index = {}
    for run in runs:
        r = run.request
        if (r.candidate_id, r.revision, r.config_digest) != (node.candidate_id, node.revision, cfg.digest):
            raise ValueError("candidate, revision or configuration mismatch")
        if r.seed in index or r.seed not in cfg.sampler_seeds:
            raise ValueError("duplicate or unscheduled seed")
        index[r.seed] = run
        manifests.add((r.benchmark_digest, r.environment_digest, r.examples_revision))
    return index


def _bounds(values, margin, alpha, minimum, higher):
    """Student-t inference on per-seed losses or paired log time ratios."""
    if len(values) < minimum or np.all(values == values[0]):
        return None, None, None
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    if se == 0 or not np.isfinite(se):
        return None, None, None
    center = float(np.mean(values))
    df = len(values) - 1
    radius = float(t.isf(alpha, df)) * se
    statistic = (center - margin) / se
    p = float(t.sf(statistic, df) if higher else t.cdf(statistic, df))
    return center - radius, center + radius, p


def compare(cfg: CampaignConfig, candidate: Candidate, candidate_runs, candidate_folder: Path,
            comparator: Candidate, comparator_runs, comparator_folder: Path):
    """Return (comparison rows, decision) for one parent or baseline comparison.

    Read-only. The runner persists final decisions once every scheduled run is terminal.
    Missing runs yield an inconclusive decision and count in the schedule denominator.
    """
    if candidate.candidate_id == comparator.candidate_id:
        raise ValueError("select distinct candidates")
    ev = cfg.evaluation
    limits = {q.metric: q.absolute_limit for q in ev.quality}
    if set(limits) != set(MOMENTS + SCALARS):
        raise ValueError(f"mathematical report requires quality tables {MOMENTS + SCALARS}")
    manifests = set()
    a = _index(candidate, candidate_runs, cfg, manifests)
    b = _index(comparator, comparator_runs, cfg, manifests)
    if len(manifests) > 1:
        raise ValueError("different target, reference, environment or examples revision")
    seeds = [s for s in cfg.sampler_seeds if s in a and s in b
             and a[s].status is b[s].status is RunStatus.COMPLETED]
    n = len(seeds)
    ids = candidate.candidate_id, comparator.candidate_id
    rows, failed, uncertain = [], [], []
    def add(name, values, threshold, ca, cb, *, scale=None, higher=False):
        mean = float(np.mean(values))
        low, high, p = _bounds(values, threshold, ev.alpha, ev.min_pairs, higher)
        if p is None:
            uncertain.append(name)
        elif (high < threshold if higher else low > threshold):
            failed.append(name)
        elif not (low > threshold if higher else high < threshold):
            uncertain.append(name)
        def display(x):
            if x is None:
                return None
            if scale == "sqrt":
                return float(np.sqrt(max(0., x)))
            return float(np.exp(x)) if scale == "exp" else x
        rows.append(Comparison(*ids, name, n, ca, cb, display(mean), p, display(low), display(high)))

    if seeds:
        times = [np.array([group[s].sampling_seconds for s in seeds]) for group in (a, b)]
        add("speedup", np.log(times[1]) - np.log(times[0]), np.log(ev.min_speedup),
            float(times[0].mean()), float(times[1].mean()), scale="exp", higher=True)
        data = [[read_metrics(group[s], folder) for s in seeds]
                for group, folder in ((a, candidate_folder), (b, comparator_folder))]
        for name in MOMENTS + SCALARS:
            ca, cb = [np.asarray([m[name] for m in arm], dtype=float) for arm in data]
            if ca.shape != cb.shape:
                raise ValueError("candidate and comparator coordinate dimensions differ")
            if name in MOMENTS:
                for j, (x, y) in enumerate(zip(ca.T, cb.T), start=1):
                    add(f"{name}[{j}]", x*x, limits[name]**2,
                        float(np.sqrt(np.mean(x*x))), float(np.sqrt(np.mean(y*y))), scale="sqrt")
            else:
                add(name, ca, limits[name], float(ca.mean()), float(cb.mean()))

    total = len(cfg.sampler_seeds)
    counts = [sum(r.status is RunStatus.COMPLETED for r in group.values()) for group in (a,b)]
    summary = f"completed {counts[0]}/{total} vs {counts[1]}/{total}, paired {n}"
    if len(a) < total or len(b) < total:
        verdict, reason = Verdict.INCONCLUSIVE, "scheduled results missing"
    elif counts[0] / total < ev.min_completion_rate:
        verdict, reason = Verdict.REJECTED, "candidate below observed completion floor"
    elif counts[1] / total < ev.min_completion_rate or n < ev.min_pairs:
        verdict, reason = Verdict.INCONCLUSIVE, "insufficient comparator completions or matched seeds"
    elif failed:
        verdict, reason = Verdict.REJECTED, "opposite bound beyond margin: " + ", ".join(failed)
    elif uncertain:
        verdict, reason = Verdict.INCONCLUSIVE, "margin unresolved: " + ", ".join(uncertain)
    else:
        verdict, reason = Verdict.QUALIFIED, "all development criteria met"
    return tuple(rows), Decision(*ids, verdict, f"{summary}; {reason}")
