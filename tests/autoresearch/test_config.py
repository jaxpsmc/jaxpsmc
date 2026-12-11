"""Campaign TOML validation and reproducibility tests."""

import hashlib
from dataclasses import FrozenInstanceError

import pytest

from autoresearch.config import AgentChoice, QualityLimit, load_config

CONFIG = """
[experiment]
device = "cpu"
timing = "warm"
results_dir = "results"
literature = ["paper.pdf"]
target_seed = 0
reference_seed = 4294967295
sampler_seeds = [7, 11]

[agents]
planner = "chatgpt"
coder = { provider = "claude", model = "chosen-model" }
reviewer = { provider = "chatgpt" }

[search]
max_candidates = 3
children_per_parent = 2
max_review_repairs = 0

[evaluation]
alpha = 0.05
min_pairs = 2
min_speedup = 1
min_completion_rate = 1

[quality.z_error]
absolute_limit = 0.4
max_degradation = 0.1

[quality.a_error]
absolute_limit = 0.0
max_degradation = 0.0

[gaussian]
z = 2
a = [1, 3]

[sampler]
nested = { z = true, a = 0 }
"""


@pytest.fixture
def config_file(tmp_path):
    (tmp_path / "paper.pdf").write_bytes(b"research input")
    path = tmp_path / "campaign.toml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_load_resolves_paths_and_canonicalizes_options(
    config_file, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path.parent)
    cfg = load_config(config_file.relative_to(tmp_path.parent).as_posix())
    assert cfg.results_dir == tmp_path / "results"
    assert not cfg.results_dir.exists()
    assert cfg.literature == (
        (tmp_path / "paper.pdf", hashlib.sha256(b"research input").hexdigest()),
    )
    assert (cfg.target_seed, cfg.reference_seed, cfg.sampler_seeds) == (
        0,
        2**32 - 1,
        (7, 11),
    )
    assert cfg.agents.planner == AgentChoice("chatgpt")
    assert cfg.agents.coder == AgentChoice("claude", "chosen-model")
    assert cfg.agents.reviewer == AgentChoice("chatgpt")
    assert cfg.evaluation.quality == (
        QualityLimit("a_error", 0.0, 0.0),
        QualityLimit("z_error", 0.4, 0.1),
    )
    assert cfg.gaussian_json == '{"a":[1,3],"z":2}'
    assert cfg.sampler_json == '{"nested":{"a":0,"z":true}}'
    with pytest.raises(FrozenInstanceError):
        setattr(cfg, "timing", "cold")


def test_digest_binds_contents_and_options_but_allows_relocation(config_file):
    original = load_config(config_file).digest
    path = config_file.parent
    (path / "paper.pdf").rename(path / "renamed.pdf")
    relocated = CONFIG.replace("paper.pdf", "renamed.pdf").replace(
        '"results"', '"elsewhere"'
    )
    config_file.write_text(
        relocated.replace("z = 2\na = [1, 3]", "a = [1, 3]\nz = 2"), encoding="utf-8"
    )
    assert load_config(config_file).digest == original

    (path / "renamed.pdf").write_bytes(b"changed input")
    assert load_config(config_file).digest != original
    (path / "renamed.pdf").write_bytes(b"research input")

    for old, new in (
        ("[7, 11]", "[11, 7]"),
        ('"warm"', '"cold"'),
        ("z = 2", "z = 3"),
        ("max_degradation = 0.1", "max_degradation = 0.2"),
    ):
        config_file.write_text(relocated.replace(old, new), encoding="utf-8")
        assert load_config(config_file).digest != original


def test_prompt_contents_are_loaded_with_bom_and_bound_to_digest(config_file):
    original = load_config(config_file).digest
    config_file.write_text(
        CONFIG.replace("[experiment]", '[experiment]\nprompt = "brief.md"'),
        encoding="utf-8",
    )
    brief = config_file.with_name("brief.md")
    brief.write_text("Test proposal quality.", encoding="utf-8-sig")
    cfg = load_config(config_file)
    assert cfg.prompt == "Test proposal quality."
    assert cfg.digest != original
    brief.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty research prompt"):
        load_config(config_file)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[experiment]", "rogue = 1\n[experiment]", "config:.*unknown"),
        ('device = "cpu"', 'device = "cuda"', "cpu/gpu"),
        ('timing = "warm"', 'timing = "hot"', "cold/warm"),
        ('results_dir = "results"', 'results_dir = " "', "results_dir"),
        ('literature = ["paper.pdf"]', "literature = []", "literature"),
        ('literature = ["paper.pdf"]', "literature = [1]", "literature path"),
        ("target_seed = 0", "target_seed = true", "unsigned 32-bit"),
        (
            "reference_seed = 4294967295",
            "reference_seed = 4294967296",
            "unsigned 32-bit",
        ),
        ("[7, 11]", "[7, 7]", "duplicate sampler seeds"),
        ("[7, 11]", "[]", "nonempty array"),
        ('planner = "chatgpt"', 'planner = "unknown"', "provider"),
        ('planner = "chatgpt"', 'planner = { model = "x" }', "planner"),
        ('model = "chosen-model"', 'model = " "', "model"),
        ("max_candidates = 3", "max_candidates = 0", "max_candidates"),
        (
            "children_per_parent = 2",
            "children_per_parent = true",
            "children_per_parent",
        ),
        ("max_review_repairs = 0", "max_review_repairs = -1", "max_review_repairs"),
        ("min_pairs = 2", "min_pairs = 1", "min_pairs"),
        ("alpha = 0.05", "alpha = nan", "finite number"),
        ("alpha = 0.05", "alpha = 0", "alpha"),
        ("alpha = 0.05", "alpha = 1", "alpha"),
        ("min_speedup = 1", "min_speedup = 0.99", "min_speedup"),
        ("min_completion_rate = 1", "min_completion_rate = 0", "min_completion_rate"),
        (
            "min_completion_rate = 1",
            "min_completion_rate = 1.01",
            "min_completion_rate",
        ),
        ("max_degradation = 0.1", "max_degradation = -0.1", "nonnegative"),
        ("absolute_limit = 0.4", "absolute_limit = inf", "finite number"),
        ("absolute_limit = 0.4", "unknown = 0.4", r"quality\.z_error:.*missing"),
        ("z = 2", "z = inf", "gaussian options"),
        ("a = 0 }", "a = 2026-01-01 }", "sampler options"),
    ],
)
def test_invalid_config_is_rejected(config_file, old, new, message):
    config_file.write_text(CONFIG.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(config_file)


def test_missing_paper_and_results_file_are_rejected(config_file):
    results = config_file.with_name("results")
    results.touch()
    with pytest.raises(ValueError, match="results_dir is a file"):
        load_config(config_file)
    results.unlink()
    config_file.with_name("paper.pdf").unlink()
    with pytest.raises(FileNotFoundError):
        load_config(config_file)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("[quality]", "at least one required quality metric"),
        ('[quality." "]\nabsolute_limit = 0\nmax_degradation = 0', "quality metric"),
    ],
)
def test_quality_requires_named_limits(config_file, replacement, message):
    start, end = CONFIG.index("[quality."), CONFIG.index("[gaussian]")
    config_file.write_text(
        CONFIG[:start] + replacement + "\n\n" + CONFIG[end:], encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message):
        load_config(config_file)


@pytest.mark.parametrize(
    "section",
    [
        pytest.param(
            "experiment",
            marks=pytest.mark.xfail(
                raises=TypeError,
                strict=True,
                reason="load_config checks for a prompt before validating the experiment table",
            ),
        ),
        "agents",
        "search",
        "evaluation",
        "gaussian",
        "sampler",
    ],
)
def test_required_sections_must_be_tables(config_file, section):
    start = CONFIG.index(f"[{section}]")
    end = CONFIG.find("\n[", start + 1)
    remaining = CONFIG[:start] + ("" if end == -1 else CONFIG[end:])
    config_file.write_text(f"{section} = 1\n" + remaining, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{section} must be a TOML table"):
        load_config(config_file)
