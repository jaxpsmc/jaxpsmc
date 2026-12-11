"""Run one Gaussian development campaign, baseline first, with parent-based promotion.

The examples entry point supplies the frozen Git revisions, benchmark digest and
worker environment digest. Use a distinct results_dir per campaign. No JAX
runtime is initialized in the controller. Run only one timed campaign per device.
"""

from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3
import subprocess
from tempfile import NamedTemporaryFile

from .config import load_config
from .contracts import Candidate, RunRequest, RunStatus, Verdict
from .evaluation.comparison import compare, read_metrics
from .evaluation.worker import _checkout, run_worker
from .reporting.report import write_report
from .search.tree import ResearchTree
from .search.workflow import develop_candidate
from .search.worktrees import Worktree


def _save(path, value):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(value, f, allow_nan=False, indent=2)
    Path(f.name).replace(path)


def run_campaign(config_path, core_root, examples_root, *, baseline_revision, examples_revision,
                 benchmark_digest, environment_digest, worker_timeout, agent_timeout):
    """Start or resume the campaign and return the HTML report path."""
    config_path, core_root, examples_root = (
        Path(p).resolve() for p in (config_path, core_root, examples_root))
    cfg = load_config(config_path)
    for timeout in (worker_timeout, agent_timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("agent and worker timeouts must be positive finite seconds")
    if len(cfg.sampler_seeds) < cfg.evaluation.min_pairs:
        raise ValueError("the configured seed count is smaller than min_pairs")
    base = Candidate("baseline", baseline_revision, None)
    root = cfg.results_dir
    root.mkdir(parents=True, exist_ok=True)
    request = RunRequest(base.candidate_id, baseline_revision, examples_revision, cfg.digest,
                         benchmark_digest, environment_digest, cfg.sampler_seeds[0])
    _checkout(examples_root, examples_revision, examples=True)
    # A separate SQLite lock is released by the OS even when the controller dies.
    with closing(sqlite3.connect(root / "controller.lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        manifest = root / "campaign.json"
        identity = asdict(request)
        del identity["seed"]
        identity.update(worker_timeout=worker_timeout, agent_timeout=agent_timeout)
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                raise ValueError("campaign identity differs from the saved campaign")
        else:
            _save(manifest, identity)
        tree = ResearchTree(root / "tree.sqlite", base, cfg.digest)
        return _search(cfg, tree, config_path, core_root, examples_root, request,
                       agent_timeout, worker_timeout)


def _search(cfg, tree, config_path, core, examples, manifest, agent_timeout, worker_timeout):
    root, base = cfg.results_dir, tree.baseline
    workspace = core.parent / ".jaxpsmc-autoresearch-worktrees"
    nodes = {n.candidate_id:n for n in tree.candidates()}
    comparisons, failures, history = {}, {}, []
    parent = base

    def report():
        return write_report(cfg, tree, comparisons, failures, parent.candidate_id)

    def evaluate(node, checkout=None):
        folder = root / node.candidate_id
        folder.mkdir(exist_ok=True)
        existing = {r.request.seed:r for r in tree.runs(node.candidate_id)}
        for seed in cfg.sampler_seeds:
            req = RunRequest(node.candidate_id, node.revision, manifest.examples_revision,
                             manifest.config_digest, manifest.benchmark_digest,
                             manifest.environment_digest, seed)
            if seed in existing:
                saved = existing[seed]
                if saved.request != req:
                    raise ValueError("saved run identity differs from requested run")
                if saved.status is RunStatus.COMPLETED:
                    read_metrics(saved, folder)
                continue
            if checkout is None:
                checkout = Worktree.create(core, workspace, node.revision).path
            tree.record_run(run_worker(req, config_path, checkout, examples, folder,
                                       timeout=worker_timeout))
        return tree.runs(node.candidate_id)

    try:
        base_runs = evaluate(base)
        completed = [r for r in base_runs if r.status is RunStatus.COMPLETED]
        history.append(dict(candidate="baseline", runs=[
            dict(seed=r.request.seed, status=r.status, seconds=r.sampling_seconds,
                 detail=r.detail, metrics=read_metrics(r, root / "baseline")
                 if r.status is RunStatus.COMPLETED else None) for r in base_runs]))
        if (len(completed) < cfg.evaluation.min_pairs or
                len(completed)/len(base_runs) < cfg.evaluation.min_completion_rate):
            raise RuntimeError("baseline has insufficient completed runs; see campaign report")

        serial = 0
        while serial < cfg.search.max_candidates:
            group_history = json.dumps(history, allow_nan=False)
            eligible = []
            for _ in range(min(cfg.search.children_per_parent, cfg.search.max_candidates - serial)):
                serial += 1
                name = f"candidate_{serial:03d}"
                folder = root / name
                folder.mkdir(exist_ok=True)
                error_file = folder / "development_failure.json"
                checkout = None
                if error_file.exists():
                    failure = json.loads(error_file.read_text(encoding="utf-8"))
                    if failure["parent"] != parent.candidate_id or name in nodes:
                        raise ValueError("inconsistent development failure history")
                    failures[name] = failure
                    history.append(failure)
                    continue
                if name not in nodes:
                    wt = Worktree.create(core, workspace, parent.revision)
                    try:
                        node, reviews = develop_candidate(cfg, parent, name, wt,
                            history=group_history, timeout=agent_timeout)
                    except (ValueError, RuntimeError, OSError, TypeError, subprocess.SubprocessError) as exc:
                        failure = dict(candidate=name, parent=parent.candidate_id,
                                       error=f"{type(exc).__name__}: {exc}", worktree=str(wt.path))
                        _save(error_file, failure)
                        failures[name] = failure
                        history.append(failure)
                        report()
                        continue
                    tree.add_candidate(node, reviews)
                    nodes[name], checkout = node, wt.path
                node = nodes[name]
                if node.proposal.parent_id != parent.candidate_id:
                    raise ValueError("saved lineage disagrees with replayed parent selection")
                reviews = tree.reviews(name)
                entry = dict(candidate=name, proposal=asdict(node.proposal),
                             reviews=[asdict(r) for r in reviews])
                history.append(entry)
                if reviews[-1].approves(node):
                    runs = evaluate(node, checkout)
                    for other in dict.fromkeys((parent, base)):
                        rows, decision = compare(cfg, node, runs, folder, other,
                            tree.runs(other.candidate_id), root / other.candidate_id)
                        comparisons[name, other.candidate_id] = rows, decision
                        tree.record_decision(decision)
                        if other == parent:
                            entry.update(decision=asdict(decision), metrics=[asdict(r) for r in rows])
                            if decision.verdict is Verdict.QUALIFIED:
                                speed = next(r for r in rows if r.metric == "speedup")
                                eligible.append((speed.lower_bound, node))
                report()
            if eligible:
                # Exact ties retain the first evaluated qualifying sibling.
                parent = max(eligible, key=lambda item:item[0])[1]
        return report()
    except BaseException:
        report()
        raise
