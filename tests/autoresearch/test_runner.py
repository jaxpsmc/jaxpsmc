"""Campaign orchestration tests with controlled worker and agent boundaries."""

import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import pytest

from autoresearch import runner
from autoresearch.config import Evaluation, SearchBudget
from autoresearch.contracts import (
    Candidate,
    Comparison,
    Decision,
    Proposal,
    Review,
    RunResult,
    RunStatus,
    Verdict,
)

BASE = "a" * 40
EXAMPLES = "b" * 40
DIGEST = "c" * 64


class MemoryTree:
    """Store campaign records across controller invocations in one test."""

    def __init__(self, base):
        self.baseline = base
        self.nodes = {base.candidate_id: base}
        self.run_records = {}
        self.review_records = {}
        self.decisions = {}

    def candidates(self):
        return list(self.nodes.values())

    def runs(self, name):
        return [
            r for (candidate, _), r in self.run_records.items() if candidate == name
        ]

    def record_run(self, result):
        request = result.request
        key = request.candidate_id, request.seed
        assert key not in self.run_records
        self.run_records[key] = result

    def add_candidate(self, node, reviews):
        assert node.candidate_id not in self.nodes
        self.nodes[node.candidate_id] = node
        self.review_records[node.candidate_id] = reviews

    def reviews(self, name):
        return self.review_records[name]

    def record_decision(self, decision):
        self.decisions[decision.candidate_id, decision.comparator_id] = decision


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        results_dir=tmp_path / "results",
        sampler_seeds=(7, 11, 19),
        evaluation=Evaluation(0.05, 2, 1.0, 1.0, ()),
        search=SearchBudget(3, 2, 0),
        digest=DIGEST,
    )
    tree = MemoryTree(Candidate("baseline", BASE, None))
    state = SimpleNamespace(
        cfg=cfg,
        tree=tree,
        events=[],
        reports=[],
        histories={},
        statuses={},
        disapproved=set(),
        bounds={},
        failure=None,
    )

    def checkout(path, revision, *, examples):
        assert (path, revision, examples) == (tmp_path / "examples", EXAMPLES, True)

    def open_tree(path, base, digest):
        assert (path, base, digest) == (
            cfg.results_dir / "tree.sqlite",
            tree.baseline,
            DIGEST,
        )
        return tree

    def create_worktree(core, workspace, revision):
        assert core == tmp_path / "core"
        assert workspace == tmp_path / ".jaxpsmc-autoresearch-worktrees"
        return SimpleNamespace(path=tmp_path / "worktrees" / revision)

    def develop(config, parent, name, worktree, *, history, timeout):
        assert config is cfg
        assert worktree.path.name == parent.revision
        assert timeout == 20
        state.events.append(("develop", name, parent.candidate_id))
        state.histories[name] = json.loads(history)
        if state.failure == name:
            raise RuntimeError("planner failed")
        proposal = Proposal(
            parent.candidate_id,
            "reuse weights",
            ("paper",),
            "same target",
            "less work",
            "compare pairs",
        )
        node = Candidate(name, f"{int(name.rsplit('_', 1)[1]):040x}", proposal)
        return node, [
            Review(name, node.revision, name not in state.disapproved, "review")
        ]

    def worker(request, config_path, checkout_path, examples, folder, *, timeout):
        assert config_path == tmp_path / "campaign.toml"
        assert examples == tmp_path / "examples"
        assert folder == cfg.results_dir / request.candidate_id
        assert timeout == 10
        assert checkout_path.is_relative_to(tmp_path / "worktrees")
        assert (
            request.examples_revision,
            request.config_digest,
            request.benchmark_digest,
            request.environment_digest,
        ) == (EXAMPLES, DIGEST, DIGEST, DIGEST)
        state.events.append(("run", request.candidate_id, request.seed))
        status = state.statuses.get(
            (request.candidate_id, request.seed), RunStatus.COMPLETED
        )
        if status is RunStatus.COMPLETED:
            return RunResult(request, status, 1.0, 1.0, DIGEST)
        return RunResult(request, status, None, None, None, "worker stopped")

    def read_metrics(result, folder):
        assert result.status is RunStatus.COMPLETED
        assert folder == cfg.results_dir / result.request.candidate_id
        state.events.append(("read", result.request.candidate_id, result.request.seed))
        return {"error": 0.1}

    def compare(config, node, runs, folder, other, other_runs, other_folder):
        assert config is cfg
        assert folder == cfg.results_dir / node.candidate_id
        assert other_folder == cfg.results_dir / other.candidate_id
        assert tuple(r.request.seed for r in runs) == cfg.sampler_seeds
        assert tuple(r.request.seed for r in other_runs) == cfg.sampler_seeds
        assert all(r.request.candidate_id == other.candidate_id for r in other_runs)
        state.events.append(("compare", node.candidate_id, other.candidate_id))
        bound = state.bounds.get((node.candidate_id, other.candidate_id), 1.0)
        verdict = Verdict.QUALIFIED if bound >= 1 else Verdict.REJECTED
        row = Comparison(
            node.candidate_id,
            other.candidate_id,
            "speedup",
            3,
            1.0,
            2.0,
            2.0,
            0.05,
            bound,
            5.0,
        )
        return [row], Decision(
            node.candidate_id, other.candidate_id, verdict, "paired result"
        )

    def report(config, stored_tree, comparisons, failures, parent):
        assert config is cfg and stored_tree is tree
        state.reports.append((parent, dict(comparisons), dict(failures)))
        return cfg.results_dir / "index.html"

    monkeypatch.setattr(runner, "load_config", lambda _: cfg)
    monkeypatch.setattr(runner, "_checkout", checkout)
    monkeypatch.setattr(runner, "ResearchTree", open_tree)
    monkeypatch.setattr(runner, "Worktree", SimpleNamespace(create=create_worktree))
    monkeypatch.setattr(runner, "develop_candidate", develop)
    monkeypatch.setattr(runner, "run_worker", worker)
    monkeypatch.setattr(runner, "read_metrics", read_metrics)
    monkeypatch.setattr(runner, "compare", compare)
    monkeypatch.setattr(runner, "write_report", report)

    def run(**overrides):
        options = dict(
            baseline_revision=BASE,
            examples_revision=EXAMPLES,
            benchmark_digest=DIGEST,
            environment_digest=DIGEST,
            worker_timeout=10,
            agent_timeout=20,
        )
        options.update(overrides)
        return runner.run_campaign(
            tmp_path / "campaign.toml",
            tmp_path / "core",
            tmp_path / "examples",
            **options,
        )

    state.run = run
    return state


@pytest.mark.parametrize(
    ("bounds", "winner"),
    [((2.0, 3.0), "candidate_002"), ((3.0, 3.0), "candidate_001")],
)
def test_baseline_first_sibling_promotion_and_parent_gate(campaign, bounds, winner):
    first, second = "candidate_001", "candidate_002"
    third = "candidate_003"
    campaign.bounds.update(
        {
            (first, "baseline"): bounds[0],
            (second, "baseline"): bounds[1],
            (third, winner): 0.9,
            (third, "baseline"): 4.0,
        }
    )
    assert campaign.run() == campaign.cfg.results_dir / "index.html"
    assert campaign.events[:3] == [("run", "baseline", seed) for seed in (7, 11, 19)]
    assert [event for event in campaign.events if event[0] == "develop"] == [
        ("develop", first, "baseline"),
        ("develop", second, "baseline"),
        ("develop", third, winner),
    ]
    assert campaign.histories[first] == campaign.histories[second]
    assert [item["candidate"] for item in campaign.histories[third]] == [
        "baseline",
        first,
        second,
    ]
    assert [event for event in campaign.events if event[0] == "compare"] == [
        ("compare", first, "baseline"),
        ("compare", second, "baseline"),
        ("compare", third, winner),
        ("compare", third, "baseline"),
    ]
    assert campaign.reports[-1][0] == winner
    assert campaign.tree.decisions[third, winner].verdict is Verdict.REJECTED


def test_rejected_review_skips_worker_and_comparison(campaign):
    campaign.cfg.search = SearchBudget(1, 1, 0)
    campaign.disapproved.add("candidate_001")
    campaign.run()
    assert [event[1] for event in campaign.events if event[0] == "run"] == [
        "baseline"
    ] * 3
    assert campaign.tree.decisions == {}
    assert campaign.reports[-1][0] == "baseline"


@pytest.mark.parametrize("min_pairs,min_rate", [(3, 0.5), (2, 1.0)])
def test_insufficient_baseline_reports_and_stops_before_development(
    campaign, min_pairs, min_rate
):
    campaign.cfg.evaluation = Evaluation(0.05, min_pairs, 1.0, min_rate, ())
    campaign.statuses["baseline", 19] = RunStatus.TIMEOUT
    with pytest.raises(RuntimeError, match="baseline has insufficient completed runs"):
        campaign.run()
    assert not any(event[0] == "develop" for event in campaign.events)
    assert ("read", "baseline", 19) not in campaign.events
    assert campaign.reports[-1][0] == "baseline"


def test_resume_reuses_runs_revalidates_outputs_and_keeps_failed_seeds(campaign):
    campaign.cfg.search = SearchBudget(1, 1, 0)
    campaign.cfg.evaluation = Evaluation(0.05, 2, 1.0, 0.6, ())
    campaign.statuses["baseline", 19] = RunStatus.TIMEOUT
    campaign.run()
    campaign.events.clear()
    campaign.run()
    assert not any(event[0] in {"run", "develop"} for event in campaign.events)
    assert ("read", "baseline", 7) in campaign.events
    assert ("read", "baseline", 19) not in campaign.events
    assert ("read", "candidate_001", 7) in campaign.events
    assert campaign.reports[-1][0] == "candidate_001"


def test_resume_rejects_mismatched_run_identity(campaign):
    campaign.run()
    key = ("baseline", 7)
    result = campaign.tree.run_records[key]
    campaign.tree.run_records[key] = replace(
        result,
        request=replace(result.request, benchmark_digest="d" * 64),
    )
    campaign.events.clear()
    with pytest.raises(ValueError, match="saved run identity"):
        campaign.run()
    assert campaign.events == []


@pytest.mark.parametrize(
    "override",
    [
        {"benchmark_digest": "d" * 64},
        {"environment_digest": "d" * 64},
        {"examples_revision": EXAMPLES, "baseline_revision": "e" * 40},
        {"worker_timeout": 11},
        {"agent_timeout": 21},
    ],
)
def test_resume_rejects_changed_manifest_without_overwriting(campaign, override):
    campaign.run()
    manifest = campaign.cfg.results_dir / "campaign.json"
    original = manifest.read_bytes()
    assert "seed" not in json.loads(original)
    campaign.events.clear()
    with pytest.raises(ValueError, match="campaign identity differs"):
        campaign.run(**override)
    assert manifest.read_bytes() == original
    assert campaign.events == []


@pytest.mark.parametrize(
    "override",
    [
        {"worker_timeout": 0},
        {"worker_timeout": float("inf")},
        {"agent_timeout": float("nan")},
    ],
)
def test_invalid_timeout_has_no_output_side_effects(campaign, override):
    with pytest.raises(ValueError, match="timeouts"):
        campaign.run(**override)
    assert not campaign.cfg.results_dir.exists()


def test_seed_count_guard_has_no_output_side_effects(campaign):
    campaign.cfg.sampler_seeds = (7,)
    with pytest.raises(ValueError, match="seed count is smaller"):
        campaign.run()
    assert not campaign.cfg.results_dir.exists()


def test_controller_lock_blocks_concurrent_controller_and_releases(campaign):
    root = campaign.cfg.results_dir
    root.mkdir()
    lock = sqlite3.connect(root / "controller.lock.sqlite")
    try:
        lock.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            campaign.run()
        assert not (root / "campaign.json").exists()
        assert campaign.events == []
    finally:
        lock.close()
    assert campaign.run() == root / "index.html"


def test_development_failure_is_recorded_and_replayed(campaign):
    campaign.failure = "candidate_001"
    campaign.run()
    root = campaign.cfg.results_dir
    path = root / campaign.failure / "development_failure.json"
    failure = {
        "candidate": campaign.failure,
        "parent": "baseline",
        "error": "RuntimeError: planner failed",
        "worktree": str(root.parent / "worktrees" / BASE),
    }
    assert json.loads(path.read_text(encoding="utf-8")) == failure
    assert campaign.failure not in campaign.tree.nodes
    assert not any(event[:2] == ("run", campaign.failure) for event in campaign.events)
    assert campaign.reports[-1][2] == {campaign.failure: failure}
    history = campaign.histories["candidate_003"]
    assert [item["candidate"] for item in history] == [
        "baseline",
        "candidate_001",
        "candidate_002",
    ]
    assert history[1] == failure

    campaign.events.clear()
    campaign.run()
    assert not any(event[0] in {"run", "develop"} for event in campaign.events)
    assert campaign.reports[-1][2] == {campaign.failure: failure}

    path.write_text(json.dumps({**failure, "parent": "wrong-parent"}), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent development failure"):
        campaign.run()


def test_json_save_replaces_target_and_rejects_nonfinite_values(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    runner._save(path, {"new": [1, 2]})
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": [1, 2]}
    with pytest.raises(ValueError):
        runner._save(path, {"bad": float("nan")})
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": [1, 2]}


def test_resume_rejects_candidate_with_wrong_parent(campaign):
    campaign.run()
    node = campaign.tree.nodes["candidate_001"]
    campaign.tree.nodes[node.candidate_id] = replace(
        node,
        proposal=replace(node.proposal, parent_id="unexpected-parent"),
    )
    campaign.events.clear()
    with pytest.raises(ValueError, match="saved lineage disagrees"):
        campaign.run()
    assert not any(
        event[0] in {"run", "develop", "compare"} for event in campaign.events
    )
