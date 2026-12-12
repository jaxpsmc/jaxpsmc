"""Rendered campaign evidence, diagnostic integrity, and report publication."""

import json
from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from autoresearch.config import Evaluation, QualityLimit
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
from autoresearch.reporting.report import write_report

DIGEST = "f" * 64
BASE = Candidate("baseline", "a" * 40, None)


def candidate(name, parent, revision, family=None, mechanism="Reuse weights"):
    return Candidate(
        name,
        revision * 40,
        Proposal(
            parent,
            mechanism,
            ("paper §2",),
            "same target",
            "less work",
            "paired check",
            family,
        ),
    )


def metrics_run(cfg, node, seed, seconds, mean, second, mode, sliced):
    req = RunRequest(
        node.candidate_id, node.revision, "e" * 40, DIGEST, DIGEST, DIGEST, seed
    )
    record = {
        "run_id": req.run_id,
        "metrics": dict(
            mean_error=mean,
            second_moment_error=second,
            mode_mass_error=mode,
            sliced_w2=sliced,
        ),
    }
    digest = fingerprint(record)
    path = cfg.results_dir / node.candidate_id / "sampler_diagnostics" / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{digest}.json").write_text(json.dumps(record), encoding="utf-8")
    return RunResult(req, RunStatus.COMPLETED, seconds, 1.0, digest)


@pytest.fixture
def cfg(tmp_path):
    return SimpleNamespace(
        results_dir=tmp_path,
        sampler_seeds=(7, 11, 19, 23),
        target_seed=101,
        reference_seed=202,
        device="cpu",
        timing="warm",
        gaussian_json='{"label":"<svg onload=alert(1)>"}',
        sampler_json='{"steps":32}',
        evaluation=Evaluation(
            0.05,
            2,
            1.2,
            0.75,
            (
                QualityLimit("mean_error", 0.6, 9.0),
                QualityLimit("second_moment_error", 0.7, 9.0),
                QualityLimit("mode_mass_error", 5.0, 9.0),
                QualityLimit("sliced_w2", 0.3, 9.0),
            ),
        ),
    )


def tree(nodes, runs=None, reviews=None):
    return SimpleNamespace(
        baseline=BASE,
        candidates=lambda: nodes,
        runs=lambda name: (runs or {}).get(name, ()),
        reviews=lambda name: (reviews or {}).get(name, ()),
    )


def parse_report(path):
    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert html.endswith("</main></html>")
    # Parse only the main fragment produced locally from controlled fixtures.
    return ElementTree.fromstring(  # noqa: S314
        "<main>" + html.split("<main>", 1)[1].removesuffix("</html>")
    )


def table(element):
    return [[cell.text or "" for cell in row] for row in element.findall(".//tbody/tr")]


def root_table(root):
    return root.find("./div/table")


def panels_by_candidate(root):
    result = {}
    current = None
    for element in root:
        if element.tag == "h3":
            current = element.text
            result[current] = {}
        if current is not None and element.tag == "details":
            result[current][element.findtext("summary")] = element
    return result


def test_overview_and_seed_tables_use_completed_runs_only(cfg):
    name = "candidate"
    node = candidate(name, "baseline", "b", "proposed family")
    finished = [
        metrics_run(cfg, node, 7, 2.0, [-3, 0], [-4, 3], 10, 0.25),
        metrics_run(cfg, node, 11, 4.0, [3, 4], [4, -3], 20, 0.75),
    ]
    failed = RunResult(
        replace(finished[0].request, seed=19),
        RunStatus.CAP_REACHED,
        99.0,
        0.8,
        None,
        "stage cap",
    )
    path = write_report(
        cfg,
        tree([BASE, node], {name: [failed, *reversed(finished)]}),
        {},
        {},
        BASE.candidate_id,
    )
    assert path == cfg.results_dir / "mathematical_campaign_report.html"
    root = parse_report(path)
    assert table(root_table(root)) == [
        ["baseline", "—", "—", "0/4", "—", "—", "—", "—", "—", "—", "—", "Reference"],
        [
            name,
            "baseline",
            "proposed family (unverified)",
            "2/4",
            "3",
            "—",
            "—",
            "3 (x1)",
            "4 (x1)",
            "15",
            "0.5",
            "Pending",
        ],
    ]
    panels = panels_by_candidate(root)
    assert table(panels[name]["Scheduled seeds"]) == [
        ["7", "completed", "2", "-3, 0", "-4, 3", "10", "0.25", ""],
        ["11", "completed", "4", "3, 4", "4, -3", "20", "0.75", ""],
        ["19", "cap_reached", "99", "—", "—", "—", "—", "stage cap"],
        ["23", "pending", "—", "—", "—", "—", "—", ""],
    ]
    coord = "Coordinate errors across completed runs"
    assert table(panels["baseline"][coord]) == []
    assert table(panels[name][coord]) == [
        ["mean_error", "x1", "3"],
        ["mean_error", "x2", "2.8284"],
        ["second_moment_error", "x1", "4"],
        ["second_moment_error", "x2", "3"],
    ]


def comparison(name, other, verdict, effect=None, reason="paired decision"):
    rows = (
        Comparison(name, other, "mean_error[1]", 2, 0.1, 0.2, 0.1, None, None, None),
    )
    if effect is not None:
        rows += (Comparison(name, other, "speedup", 2, 1, 2, effect, 0.04, 1.25, 3.5),)
    return rows, Decision(name, other, verdict, reason)


def test_parent_verdict_controls_overview_and_baseline_evidence_stays_separate(cfg):
    parent = candidate("parent", "baseline", "b", "original")
    child = candidate("child", "parent", "c", "draft")
    reviews = {
        "parent": [Review("parent", parent.revision, True, "accepted")],
        "child": [
            Review("child", child.revision, False, "first review"),
            Review("child", child.revision, True, "second review", "verified"),
        ],
    }
    pairs = {
        ("parent", "baseline"): comparison(
            "parent", "baseline", Verdict.QUALIFIED, 2.0
        ),
        ("child", "parent"): comparison(
            "child", "parent", Verdict.REJECTED, None, "parent reason"
        ),
        ("child", "baseline"): comparison("child", "baseline", Verdict.QUALIFIED, 3.0),
    }
    root = parse_report(
        write_report(
            cfg, tree([BASE, parent, child], reviews=reviews), pairs, {}, "parent"
        )
    )
    overview = table(root_table(root))
    assert overview[1][2:7] == ["original (unverified)", "0/4", "—", "2", "2"]
    assert overview[1][-1] == "qualified"
    assert overview[2][2:7] == ["verified", "0/4", "—", "—", "3"]
    assert overview[2][-1] == "rejected"
    titles = [el.text for el in root.findall(".//summary")]
    assert titles.count("parent vs baseline · qualified") == 1
    panels = panels_by_candidate(root)["child"]
    assert table(panels["Code reviews"]) == [
        [child.revision, "False", "first review"],
        [child.revision, "True", "second review"],
    ]
    parent_panel = panels["child vs parent · rejected"]
    assert parent_panel.findtext("p") == "parent reason"
    assert table(parent_panel) == [
        ["mean_error[1]", "2", "0.1", "0.2", "0.1", "—", "—", "—"]
    ]
    assert table(panels["child vs baseline · qualified"])[1] == [
        "speedup",
        "2",
        "1",
        "2",
        "3",
        "1.25",
        "3.5",
        "0.04",
    ]


def test_latest_rejected_review_marks_missing_seeds_not_scheduled(cfg):
    node = candidate("blocked", "baseline", "b")
    reviews = [
        Review("blocked", node.revision, True, "initial"),
        Review("blocked", node.revision, False, "final"),
    ]
    root = parse_report(
        write_report(
            cfg, tree([BASE, node], reviews={"blocked": reviews}), {}, {}, "baseline"
        )
    )
    assert table(root_table(root))[1][-1] == "Review rejected"
    seeds = table(panels_by_candidate(root)["blocked"]["Scheduled seeds"])
    assert [row[:2] for row in seeds] == [
        [str(seed), "not scheduled"] for seed in cfg.sampler_seeds
    ]


@pytest.mark.parametrize(
    ("payload", "family"),
    [
        (None, "—"),
        (b"{invalid JSON", "—"),
        (bytes([255]), "—"),
        (b'["not an object"]', "—"),
        (b'{"method_family": 42}', "—"),
        (b'{"method_family": "  "}', "—"),
        (b'{"method_family": "sketch"}', "sketch (unverified)"),
    ],
)
def test_development_failure_handles_optional_proposal_metadata(cfg, payload, family):
    name = "failed"
    if payload is not None:
        folder = cfg.results_dir / name
        folder.mkdir()
        (folder / "proposal.json").write_bytes(payload)
    error = 'RuntimeError: <agent> & "repair failed"'
    root = parse_report(
        write_report(
            cfg,
            tree([BASE]),
            {},
            {name: {"parent": "baseline", "error": error}},
            "baseline",
        )
    )
    row = table(root_table(root))[-1]
    assert row == [name, "baseline", family, *(["—"] * 8), "Development failed"]
    failure = next(
        el
        for el in root.findall("details")
        if el.findtext("summary") == "failed · development failed"
    )
    assert failure.findtext("p") == error
    assert failure.find(".//agent") is None


def test_report_escapes_dynamic_fields_and_embeds_exact_configuration(cfg):
    name = 'candidate <a href="x">&'
    node = candidate(
        name, "baseline", "b", "<b>family</b>", "<script>mechanism</script>"
    )
    review = Review(name, node.revision, True, "<img> & rationale")
    run = RunResult(
        RunRequest(name, node.revision, "e" * 40, DIGEST, DIGEST, DIGEST, 7),
        RunStatus.FAILED,
        None,
        None,
        None,
        "<iframe>worker error</iframe>",
    )
    pairs = {
        (name, "baseline"): comparison(
            name, "baseline", Verdict.INCONCLUSIVE, reason="<object>reason</object>"
        )
    }
    nested = tree([BASE, node], {name: (run,)}, {name: (review,)})
    root = parse_report(write_report(cfg, nested, pairs, {}, name))
    assert root.findtext("./p/b") == name
    assert root.find(".//script") is None
    assert root.find(".//img") is None
    assert root.find(".//svg") is None
    assert root.find(".//iframe") is None
    assert root.find(".//object") is None
    assert table(root_table(root))[1][:3] == [
        name,
        "baseline",
        "<b>family</b> (unverified)",
    ]
    assert "<script>mechanism</script>" in [p.text for p in root.findall("p")]
    panels = panels_by_candidate(root)[name]
    assert table(panels["Code reviews"])[0][-1] == "<img> & rationale"
    assert table(panels["Scheduled seeds"])[0][-1] == "<iframe>worker error</iframe>"
    assert (
        panels[f"{name} vs baseline · inconclusive"].findtext("p")
        == "<object>reason</object>"
    )
    assert json.loads(root.findtext("./details/pre")) == {
        "gaussian": {"label": "<svg onload=alert(1)>"},
        "sampler": {"steps": 32},
        "target_seed": 101,
        "reference_seed": 202,
        "sampler_seeds": [7, 11, 19, 23],
    }
    protocol = table(root.findall("./div/table")[1])
    assert protocol == [
        ["mean_error", "0.6"],
        ["second_moment_error", "0.7"],
        ["mode_mass_error", "5.0"],
        ["sliced_w2", "0.3"],
        ["Minimum speedup", "1.2"],
        ["Minimum completion fraction", "0.75"],
        ["Minimum pairs", "2"],
        ["One-sided alpha", "0.05"],
    ]


def test_report_replaces_existing_file_and_preserves_it_on_invalid_artifact(cfg):
    path = cfg.results_dir / "mathematical_campaign_report.html"
    path.write_text("stale report", encoding="utf-8")
    assert write_report(cfg, tree([BASE]), {}, {}, "baseline") == path
    original = path.read_bytes()
    assert original != b"stale report"
    assert list(cfg.results_dir.iterdir()) == [path]

    run = metrics_run(cfg, BASE, 7, 1.0, [0.1], [0.2], 1, 0.1)
    artifact = (
        cfg.results_dir
        / "baseline"
        / "sampler_diagnostics"
        / "seed_7"
        / f"{run.output_digest}.json"
    )
    record = json.loads(artifact.read_text(encoding="utf-8"))
    record["metrics"]["sliced_w2"] = 0.12
    artifact.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic artifact does not match"):
        write_report(cfg, tree([BASE], {"baseline": [run]}), {}, {}, "baseline")
    assert path.read_bytes() == original
    assert set(cfg.results_dir.iterdir()) == {path, cfg.results_dir / "baseline"}
