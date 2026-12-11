"""Offline mathematical campaign report. All inference comes from evaluation.comparison."""

from html import escape
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

from ..contracts import RunStatus
from ..evaluation.comparison import MOMENTS, SCALARS, read_metrics


def _fmt(value):
    return "—" if value is None else format(value, ".5g")


def _table(headers, rows):
    def cells(tag, items):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in items)

    body = "".join("<tr>" + cells("td", row) + "</tr>" for row in rows)
    return ('<div class="scroll"><table><thead><tr>' + cells("th", headers)
            + "</tr></thead><tbody>" + body + "</tbody></table></div>")


def _panel(title, content):
    return f"<details><summary>{escape(title)}</summary>{content}</details>"


def _family_label(verified=None, proposed=None):
    if verified:
        return verified
    if isinstance(proposed, str) and proposed.strip():
        return f"{proposed} (unverified)"
    return "—"


def write_report(cfg, tree, comparisons, failures, incumbent):
    """comparisons[(child, comparator)] contains the evaluator's (rows, decision)."""
    overview, sections = [], []
    root = tree.baseline.candidate_id
    for node in tree.candidates():
        name = node.candidate_id
        parent = node.proposal.parent_id if node.proposal else None
        runs = {r.request.seed: r for r in tree.runs(name)}
        reviews = tree.reviews(name)
        blocked = bool(reviews and not reviews[-1].approved)
        seed_rows, completed, seconds = [], [], []
        for seed in cfg.sampler_seeds:
            run = runs.get(seed)
            m = {}
            if run and run.status is RunStatus.COMPLETED:
                m = read_metrics(run, cfg.results_dir / name)
                completed.append(m)
                seconds.append(run.sampling_seconds)
            status = run.status.value if run else ("not scheduled" if blocked else "pending")
            seed_rows.append([seed, status, _fmt(run.sampling_seconds if run else None),
                              *[", ".join(map(_fmt, m[k])) if m else "—" for k in MOMENTS],
                              *[_fmt(m.get(k)) for k in SCALARS], run.detail if run else ""])
        coords, worst = [], []
        for k in MOMENTS:
            if not completed:
                worst.append("—")
                continue
            rmse = np.sqrt(np.mean(np.square([m[k] for m in completed]), axis=0))
            worst.append(f"{max(rmse):.4g} (x{rmse.argmax()+1})")
            coords.extend((k, f"x{j}", _fmt(v)) for j, v in enumerate(rmse, 1))
        speed = {}
        evidence = []
        verdict = "Reference" if parent is None else "Review rejected" if blocked else "Pending"
        for other in dict.fromkeys((parent, root)):
            pair = comparisons.get((name, other))
            if pair is None:
                continue
            rows, decision = pair
            speed[other] = next((_fmt(r.effect) for r in rows if r.metric == "speedup"), "—")
            if other == parent:
                verdict = decision.verdict.value
            evidence.append(_panel(f"{name} vs {other} · {decision.verdict.value}",
                                   "<p>" + escape(decision.reason) + "</p>" +
                                   _table(["Metric", "Pairs", "Candidate", "Comparator", "Test estimate",
                                           "Lower bound", "Upper bound", "One-sided p"],
                                          [[r.metric, r.paired_runs, *map(_fmt, (r.candidate_value,
                                            r.comparator_value, r.effect, r.lower_bound, r.upper_bound,
                                            r.p_value))] for r in rows])))
        family = _family_label(reviews[-1].method_family if reviews else None,
                               node.proposal.method_family if node.proposal else None)
        overview.append([name, parent or "—", family, f"{len(seconds)}/{len(cfg.sampler_seeds)}",
                         _fmt(fmean(seconds) if seconds else None), speed.get(parent,"—"),
                         speed.get(root,"—"), *worst,
                         *[_fmt(fmean(m[k] for m in completed) if completed else None)
                           for k in SCALARS], verdict])
        sections.append("<h3>" + escape(name) + "</h3><p>Revision <code>" +
                        escape(node.revision) + "</code></p>")
        if node.proposal:
            sections.append("<p>" + escape(node.proposal.mechanism) + "</p>")
            sections.append(_panel("Code reviews", _table(["Revision", "Approved", "Rationale"],
                            [(r.revision, r.approved, r.rationale) for r in reviews])))
        sections.extend(evidence)
        sections.append(_panel("Coordinate errors across completed runs",
                               _table(["Moment", "Coordinate", "Standardized RMSE"], coords)))
        sections.append(_panel("Scheduled seeds", _table(["Seed", "Status", "Sampling seconds",
            "Mean errors", "Second-moment errors", "Mode error (pp)", "Sliced W₂", "Detail"], seed_rows)))
    for name, entry in failures.items():
        proposal_path = cfg.results_dir / name / "proposal.json"
        proposed = None
        if proposal_path.is_file():
            try:
                proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                proposal = None
            if isinstance(proposal, dict):
                proposed = proposal.get("method_family")
        overview.append([name, entry["parent"], _family_label(proposed=proposed), "—", *(["—"]*7), "Development failed"])
        sections.append(_panel(name + " · development failed", "<p>"+escape(entry["error"])+"</p>"))
    limits = {q.metric: q.absolute_limit for q in cfg.evaluation.quality}
    content = ["<h1>Mathematical campaign report</h1><p>Accepted parent: <b>",
               escape(incumbent), "</b> · ", escape(cfg.device), " · ", escape(cfg.timing),
               " timing</p>", _table(["Candidate","Parent","Method family","Completed / configured","Mean seconds",
               "Speedup vs parent","Speedup vs baseline","Worst mean RMSE","Worst second-moment RMSE",
               "Mode error (pp)","Sliced W₂","Parent verdict"], overview),
               "<h2>Evaluation protocol</h2><p>Parent comparisons determine promotion. Quality uses "
               "the fixed target reference. Overview errors use all completed runs. Comparison panels "
               "use matched completed seeds. Each moment estimate is the square root of the mean "
               "squared standardized seed error. Speedup is the geometric mean of paired time ratios. "
               "Its candidate and comparator columns show seconds. Bounds are individual one-sided "
               "Student-t bounds. P-values are exploratory during adaptive search.</p>",
               _table(["Criterion","Threshold"], list(limits.items()) + [
                   ("Minimum speedup",cfg.evaluation.min_speedup),("Minimum completion fraction",
                   cfg.evaluation.min_completion_rate),("Minimum pairs",cfg.evaluation.min_pairs),
                   ("One-sided alpha",cfg.evaluation.alpha)]),
               _panel("Experiment configuration", "<pre>"+escape(json.dumps({
                   "gaussian":json.loads(cfg.gaussian_json),"sampler":json.loads(cfg.sampler_json),
                   "target_seed":cfg.target_seed,"reference_seed":cfg.reference_seed,
                   "sampler_seeds":cfg.sampler_seeds},indent=2))+"</pre>"),
               "<h2>Candidate and seed results</h2>", *sections]
    style = ("body{font:16px/1.5 system-ui;color:#183636;background:#fafaf7;margin:3vw}"
             "h1{border-top:5px solid #176450;padding-top:1rem}.scroll{overflow:auto}"
             "table{border-collapse:collapse;font-size:14px;width:100%;background:white}"
             "td,th{padding:.55rem;border-bottom:1px solid #ccd8d4;text-align:left}"
             "th{background:#e2eee8}summary{cursor:pointer;font-weight:600}"
             "details{padding:.7rem;background:white;margin:.4rem 0}pre{overflow:auto}")
    target = cfg.results_dir / "mathematical_campaign_report.html"
    with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf-8") as f:
        f.write('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width, initial-scale=1"><title>Mathematical campaign report'
                '</title><style>'+style+'</style><main>'+''.join(content)+'</main></html>')
    Path(f.name).replace(target)
    return target
