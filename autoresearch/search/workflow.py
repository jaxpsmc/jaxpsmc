"""Coordinate one methodological proposal, implementation, and revision-bound review."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import subprocess

from ..config import CampaignConfig
from ..contracts import Candidate, Proposal, Review
from .agents import run_role
from .worktrees import Worktree


def _literature(config: CampaignConfig) -> str:
    papers = []
    for path, digest in config.literature:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"literature changed since configuration was loaded: {path}")
        if path.suffix.lower() == ".pdf":
            try:
                result = subprocess.run(
                    ["pdftotext", "-enc", "UTF-8", "-", "-"], input=data, capture_output=True,
                    check=True,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("PDF literature requires Poppler pdftotext on PATH") from exc
            data = result.stdout
        content = data.decode("utf-8-sig").strip()
        if not content:
            raise ValueError(f"no extractable text in {path}")
        papers.append({"file": path.name, "sha256": digest, "text": content})
    return json.dumps(papers, ensure_ascii=False)


def _record(reply: str, keys: str) -> dict:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key in agent response")
        return obj

    record = json.loads(reply, object_pairs_hook=unique)
    if not isinstance(record, dict) or set(record) != set(keys.split()):
        raise ValueError(f"agent response must be one JSON object with fields {keys}")
    if record["method_family"] is None:
        raise ValueError("method_family must be a nonempty string")
    return record


def develop_candidate(
    config: CampaignConfig, parent: Candidate, candidate_id: str, worktree: Worktree,
    *, history: str, timeout: float,
) -> tuple[Candidate, tuple[Review, ...]]:
    """Use a fresh parent checkout. Only a final review approving the exact commit permits evaluation.

    The caller supplies previous experiment outcomes and retains the worktree on failure.
    A final rejection is returned even when the allowed repair budget is exhausted.
    """
    if not isinstance(candidate_id, str) or not candidate_id.strip() or candidate_id == parent.candidate_id:
        raise ValueError("supply a distinct nonempty candidate ID")
    if worktree.parent != parent.revision:
        raise ValueError("worktree parent does not match the selected candidate")
    worktree.verify(parent.revision)
    brief = config.prompt + "\n\n" if config.prompt else ""
    evidence = _literature(config)
    context = json.dumps({
        "parent": asdict(parent), "candidate_id": candidate_id, "history": history,
        "gaussian": json.loads(config.gaussian_json), "sampler": json.loads(config.sampler_json),
        "device": config.device, "timing": config.timing, "evaluation": asdict(config.evaluation),
    }, ensure_ascii=False)
    prompt = (
        "Inspect the parent sampler code and supplied literature. Propose one VI-informed "
        "methodological change to persistent SMC. Explain the target-preserving argument, "
        "expected sampling-time saving including fitting cost, and a falsifiable prediction. "
        "Parameter tuning alone is out of scope. Identify the affected code in mechanism. "
        "Support the argument with identifiable paper sections or equations. Flag missing "
        "evidence instead of inventing it. Give the proposed mechanism a short descriptive "
        "method_family label. Return only JSON with keys method_family, mechanism, sources "
        "(array of citations), smc_justification, expected_saving, falsification.\n"
    )
    reply = run_role(config.agents, "planner", brief + prompt + context + "\nPapers:\n" + evidence,
                     worktree.path, timeout=timeout)
    worktree.verify(parent.revision)
    record = _record(reply, "method_family mechanism sources smc_justification expected_saving falsification")
    if not isinstance(record["sources"], list):
        raise ValueError("planner sources must be a JSON array")
    record["sources"] = tuple(record["sources"])
    proposal = Proposal(parent_id=parent.candidate_id, **record)
    task = json.dumps(asdict(proposal), ensure_ascii=False)
    instructions = (
        "Implement the proposal in this candidate checkout. Preserve the target distribution, "
        "SMC correction and CPU/GPU JAX semantics. Keep device computations traceable. "
        "Document defaults for newly introduced parameters. Leave Git operations to the "
        "controller. Keep the evaluator and benchmark fixed.\nProposal:\n" + task
    )
    revision = parent.revision
    reviews = []
    for attempt in range(config.search.max_review_repairs + 1):
        feedback = "\nReview to address:\n" + reviews[-1].rationale if reviews else ""
        run_role(config.agents, "coder", brief + instructions + feedback, worktree.path, timeout=timeout)
        revision = worktree.snapshot(revision, f"Autoresearch {candidate_id}, revision {attempt + 1}")
        candidate = Candidate(candidate_id, revision, proposal)
        prompt = (
            "Inspect the full patch against the research parent and the surrounding code. "
            "Check the scientific justification against the papers, SMC corrections, JAX "
            "tracing and CPU/GPU compatibility. Check that the benchmark is unchanged. "
            "Distinguish verified properties from untested assumptions. Request a repair for "
            "a correctness defect. Verify the proposed method_family against the cumulative diff "
            "and correct the label if needed. Return only JSON with method_family (short label), "
            "approved (boolean) and rationale "
            "(specific findings).\nProposal:\n" + task + "\nPapers:\n" + evidence
            + "\nCumulative diff:\n" + worktree.diff(revision)
        )
        reply = run_role(config.agents, "reviewer", brief + prompt, worktree.path, timeout=timeout)
        worktree.verify(revision)
        review = Review(candidate_id, revision, **_record(reply, "approved rationale method_family"))
        reviews.append(review)
        if review.approves(candidate):
            break
    return candidate, tuple(reviews)
