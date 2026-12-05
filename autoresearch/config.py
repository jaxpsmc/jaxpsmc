"""Load a Gaussian research campaign without importing JAX or selecting a device.

Required TOML sections (keys in parentheses):
  [experiment] (device, timing, results_dir, literature, target_seed,
                reference_seed, sampler_seeds)
  [agents] (planner, coder, reviewer)
  [search] (max_candidates, children_per_parent, max_review_repairs)
  [evaluation] (alpha, min_pairs, min_speedup, min_completion_rate)
  [quality.<metric_name>] (absolute_limit, max_degradation), one per required metric
  [gaussian] and [sampler] contain native experiment options.

Use device = "cpu" or "gpu", timing = "cold" or "warm". Paths are relative to
the TOML file unless absolute. The worker must enforce the requested backend
and timing policy. Only load_config() reads files; it never creates directories.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import _number, _seed, _text, fingerprint


def _keys(table: dict, name: str, keys: str) -> None:
    if not isinstance(table, dict):
        raise ValueError(f"{name} must be a TOML table")
    expected = set(keys.split())
    missing, unknown = expected - table.keys(), table.keys() - expected
    if missing or unknown:
        raise ValueError(f"{name}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _int(value: int, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _options(table: dict, name: str) -> str:
    """Immutable JSON snapshot. Native benchmark/worker owns option semantics."""
    if not isinstance(table, dict):
        raise ValueError(f"{name} must be a TOML table")
    try:
        return json.dumps(table, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} options must contain finite JSON values") from exc


@dataclass(frozen=True, slots=True)
class AgentChoice:
    provider: str
    model: str | None = None

    def __post_init__(self):
        if self.provider not in ("chatgpt", "claude"):
            raise ValueError("provider must be chatgpt or claude")
        if self.model is not None:
            _text(self.model, "model")


@dataclass(frozen=True, slots=True)
class AgentModels:
    planner: AgentChoice
    coder: AgentChoice
    reviewer: AgentChoice


def _agent(value, role: str) -> AgentChoice:
    if isinstance(value, str):
        return AgentChoice(value)
    if not isinstance(value, dict) or set(value) not in ({"provider"}, {"provider", "model"}):
        raise ValueError(f"{role}: specify a provider and optionally a model")
    return AgentChoice(**value)


@dataclass(frozen=True, slots=True)
class SearchBudget:
    max_candidates: int
    children_per_parent: int
    max_review_repairs: int


@dataclass(frozen=True, slots=True)
class QualityLimit:
    metric: str
    absolute_limit: float
    max_degradation: float


@dataclass(frozen=True, slots=True)
class Evaluation:
    alpha: float
    min_pairs: int
    min_speedup: float
    min_completion_rate: float
    quality: tuple[QualityLimit, ...]


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    device: str
    timing: str
    results_dir: Path
    literature: tuple[tuple[Path, str], ...]
    target_seed: int
    reference_seed: int
    sampler_seeds: tuple[int, ...]
    agents: AgentModels
    search: SearchBudget
    evaluation: Evaluation
    gaussian_json: str
    sampler_json: str
    prompt: str = ""

    @property
    def digest(self) -> str:
        record = asdict(self)
        # Locations are operational; the paper contents identify the inputs.
        del record["results_dir"]
        record["literature"] = [digest for _, digest in self.literature]
        if not self.prompt:
            del record["prompt"]  # Keep old campaign identities stable.
        return fingerprint(record)


def load_config(path: str | Path) -> CampaignConfig:
    """Return a validated immutable campaign snapshot. Scientific limits are explicit."""
    path = Path(path).resolve()
    with path.open("rb") as stream:
        data = tomllib.load(stream)

    _keys(data, "config", "experiment agents search evaluation quality gaussian sampler")
    exp = data["experiment"]
    _keys(exp, "experiment",
          "device timing results_dir literature target_seed reference_seed sampler_seeds"
          + (" prompt" if "prompt" in exp else ""))
    brief = ""
    if "prompt" in exp:
        _text(exp["prompt"], "prompt path")
        brief = (path.parent / exp["prompt"]).read_text(encoding="utf-8-sig")
        if not brief.strip():
            raise ValueError("empty research prompt")
    if exp["device"] not in ("cpu", "gpu") or exp["timing"] not in ("cold", "warm"):
        raise ValueError("device must be cpu/gpu and timing must be cold/warm")
    _text(exp["results_dir"], "results_dir")
    results = (path.parent / exp["results_dir"]).resolve()
    if results.exists() and not results.is_dir():
        raise ValueError(f"results_dir is a file: {results}")

    papers = exp["literature"]
    if not isinstance(papers, list) or not papers:
        raise ValueError("literature must list the supplied papers")
    literature = []
    for item in papers:
        _text(item, "literature path")
        paper = (path.parent / item).resolve(strict=True)
        with paper.open("rb") as stream:
            literature.append((paper, hashlib.file_digest(stream, "sha256").hexdigest()))

    _seed(exp["target_seed"])
    _seed(exp["reference_seed"])
    seeds = exp["sampler_seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("sampler_seeds must be a nonempty array")
    for seed in seeds:
        _seed(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate sampler seeds cannot count as replications")

    agents = data["agents"]
    _keys(agents, "agents", "planner coder reviewer")
    roles = AgentModels(**{role: _agent(value, role) for role, value in agents.items()})

    search = data["search"]
    _keys(search, "search", "max_candidates children_per_parent max_review_repairs")
    for key, value in search.items():
        _int(value, key, 0 if key == "max_review_repairs" else 1)

    evaluation = data["evaluation"]
    _keys(evaluation, "evaluation", "alpha min_pairs min_speedup min_completion_rate")
    _int(evaluation["min_pairs"], "min_pairs", 2)
    for key in ("alpha", "min_speedup", "min_completion_rate"):
        _number(evaluation[key], key)
    if not 0 < evaluation["alpha"] < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if evaluation["min_speedup"] < 1 or not 0 < evaluation["min_completion_rate"] <= 1:
        raise ValueError("min_speedup must be >= 1 and min_completion_rate in (0, 1]")

    quality = data["quality"]
    if not isinstance(quality, dict) or not quality:
        raise ValueError("specify at least one required quality metric")
    limits = []
    for metric, spec in sorted(quality.items()):
        _text(metric, "quality metric")
        _keys(spec, f"quality.{metric}", "absolute_limit max_degradation")
        for key, value in spec.items():
            _number(value, key)
            if value < 0:
                raise ValueError(f"quality.{metric}.{key} must be nonnegative")
        limits.append(QualityLimit(metric, **spec))

    return CampaignConfig(
        device=exp["device"], timing=exp["timing"], results_dir=results,
        prompt=brief, literature=tuple(literature), target_seed=exp["target_seed"],
        reference_seed=exp["reference_seed"], sampler_seeds=tuple(seeds),
        agents=roles, search=SearchBudget(**search),
        evaluation=Evaluation(**evaluation, quality=tuple(limits)),
        gaussian_json=_options(data["gaussian"], "gaussian"),
        sampler_json=_options(data["sampler"], "sampler"),
    )
