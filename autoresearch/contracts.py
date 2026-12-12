"""Host-side records for the jaxpsmc research tree. No sampler or device imports."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from enum import Enum


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _number(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _seed(value: int) -> None:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")


def _digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")


def _revision(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", value):
        raise ValueError("expected a full lowercase Git commit ID")


def fingerprint(record: dict) -> str:
    """Hash a JSON-compatible record; reject nonfinite numbers."""
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Proposal:
    parent_id: str
    mechanism: str
    sources: tuple[str, ...]
    smc_justification: str
    expected_saving: str
    falsification: str
    method_family: str | None = None

    def __post_init__(self):
        for name in ("parent_id", "mechanism", "smc_justification", "expected_saving", "falsification"):
            _text(getattr(self, name), name)
        if not isinstance(self.sources, tuple) or not self.sources:
            raise ValueError("a proposal requires a tuple of source citations")
        if self.method_family is not None:
            _text(self.method_family, "method_family")
        for source in self.sources:
            _text(source, "source")


@dataclass(frozen=True, slots=True)
class Candidate:
    """The root has no proposal. Every other node inherits its proposal's parent."""
    candidate_id: str
    revision: str
    proposal: Proposal | None

    def __post_init__(self):
        _text(self.candidate_id, "candidate_id")
        _revision(self.revision)
        if self.proposal is not None:
            if not isinstance(self.proposal, Proposal) or self.proposal.parent_id == self.candidate_id:
                raise ValueError("candidate requires a proposal from a distinct parent")


@dataclass(frozen=True, slots=True)
class Review:
    candidate_id: str
    revision: str
    approved: bool
    rationale: str
    method_family: str | None = None

    def __post_init__(self):
        _text(self.candidate_id, "candidate_id")
        _revision(self.revision)
        if type(self.approved) is not bool:
            raise ValueError("approved must be boolean")
        _text(self.rationale, "rationale")
        if self.method_family is not None:
            _text(self.method_family, "method_family")

    def approves(self, candidate: Candidate) -> bool:
        return self.approved and (self.candidate_id, self.revision) == (
            candidate.candidate_id, candidate.revision
        )


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Manifest hashes bind the effective config, benchmark/reference and runtime."""
    candidate_id: str
    revision: str
    examples_revision: str
    config_digest: str
    benchmark_digest: str
    environment_digest: str
    seed: int

    def __post_init__(self):
        _text(self.candidate_id, "candidate_id")
        _revision(self.revision)
        _revision(self.examples_revision)
        for value in (self.config_digest, self.benchmark_digest, self.environment_digest):
            _digest(value)
        _seed(self.seed)

    @property
    def run_id(self) -> str:
        return fingerprint(asdict(self))


class RunStatus(str, Enum):
    COMPLETED = "completed"
    CAP_REACHED = "cap_reached"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class RunResult:
    """Timing is synchronized sampling only. Unmeasured quantities remain None."""
    request: RunRequest
    status: RunStatus
    sampling_seconds: float | None
    final_beta: float | None
    output_digest: str | None
    detail: str = ""

    def __post_init__(self):
        if not isinstance(self.request, RunRequest) or not isinstance(self.status, RunStatus):
            raise ValueError("invalid request or run status")
        if self.sampling_seconds is not None:
            _number(self.sampling_seconds, "sampling_seconds")
            if self.sampling_seconds <= 0:
                raise ValueError("sampling_seconds must be positive")
        if self.final_beta is not None:
            _number(self.final_beta, "final_beta")
            if not 0 <= self.final_beta <= 1:
                raise ValueError("final_beta must lie in [0, 1]")
        if self.output_digest is not None:
            _digest(self.output_digest)
        if self.status is RunStatus.COMPLETED:
            if None in (self.sampling_seconds, self.final_beta, self.output_digest):
                raise ValueError("completed run requires timing, final beta and output artifact")
        else:
            _text(self.detail, "reason for incomplete run")


@dataclass(frozen=True, slots=True)
class Comparison:
    """One report row, per metric and comparator, with missing inference explicit."""
    candidate_id: str
    comparator_id: str
    metric: str
    paired_runs: int
    candidate_value: float | None
    comparator_value: float | None
    effect: float | None
    p_value: float | None
    lower_bound: float | None
    upper_bound: float | None

    def __post_init__(self):
        for name in ("candidate_id", "comparator_id", "metric"):
            _text(getattr(self, name), name)
        if self.candidate_id == self.comparator_id:
            raise ValueError("candidate and comparator must differ")
        if type(self.paired_runs) is not int or self.paired_runs < 0:
            raise ValueError("paired_runs must be a nonnegative integer")
        for name in ("candidate_value", "comparator_value", "effect", "p_value", "lower_bound", "upper_bound"):
            value = getattr(self, name)
            if value is not None:
                _number(value, name)
        if self.effect is not None and not self.paired_runs:
            raise ValueError("a paired effect requires at least one pair")
        if any(x is not None for x in (self.p_value, self.lower_bound, self.upper_bound)):
            if self.paired_runs < 2 or self.effect is None:
                raise ValueError("paired inference requires an effect and at least two pairs")
        if self.p_value is not None and not 0 <= self.p_value <= 1:
            raise ValueError("p_value must lie in [0, 1]")
        if self.lower_bound is not None and self.upper_bound is not None:
            if self.lower_bound > self.upper_bound:
                raise ValueError("confidence bounds are reversed")


class Verdict(str, Enum):
    QUALIFIED = "qualified"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class Decision:
    candidate_id: str
    comparator_id: str
    verdict: Verdict
    reason: str

    def __post_init__(self):
        _text(self.candidate_id, "candidate_id")
        _text(self.comparator_id, "comparator_id")
        if self.candidate_id == self.comparator_id or not isinstance(self.verdict, Verdict):
            raise ValueError("invalid comparator or verdict")
        _text(self.reason, "reason")
