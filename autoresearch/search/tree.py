"""Transactional campaign history. Use one local SQLite file per campaign."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from ..contracts import (
    Candidate, Decision, Proposal, Review, RunRequest, RunResult, RunStatus, Verdict, _digest,
)


def _encode(record) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _candidate(data: str) -> Candidate:
    fields = json.loads(data)
    proposal = fields["proposal"]
    if proposal is not None:
        proposal["sources"] = tuple(proposal["sources"])
        fields["proposal"] = Proposal(**proposal)
    return Candidate(**fields)


class ResearchTree:
    """Open or initialize a campaign. Identical writes are safe to replay after restart."""

    def __init__(self, path: Path, baseline: Candidate, config_digest: str):
        if baseline.proposal is not None:
            raise ValueError("the baseline must be a root candidate")
        _digest(config_digest)
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline = baseline
        self.config_digest = config_digest
        with self._connection(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS campaign "
                       "(id INTEGER PRIMARY KEY CHECK(id=1), root TEXT NOT NULL, digest TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS nodes "
                       "(id TEXT PRIMARY KEY, parent TEXT REFERENCES nodes(id), "
                       "candidate TEXT NOT NULL, reviews TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS runs "
                       "(id TEXT PRIMARY KEY, node TEXT NOT NULL REFERENCES nodes(id), result TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS decisions "
                       "(node TEXT REFERENCES nodes(id), comparator TEXT REFERENCES nodes(id), "
                       "record TEXT NOT NULL, PRIMARY KEY(node, comparator))")
            identity = (_encode(asdict(baseline)), config_digest)
            existing = db.execute("SELECT root, digest FROM campaign WHERE id=1").fetchone()
            if existing is None:
                db.execute("INSERT INTO campaign VALUES (1, ?, ?)", identity)
                db.execute("INSERT INTO nodes VALUES (?, NULL, ?, '[]')",
                           (baseline.candidate_id, identity[0]))
            elif existing != identity:
                raise ValueError("campaign baseline or configuration differs from the saved tree")

    @contextmanager
    def _connection(self, *, write=False):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db

    def add_candidate(self, candidate: Candidate, reviews: tuple[Review, ...]) -> None:
        """Atomically store the pair returned by develop_candidate, including final rejections."""
        if candidate.proposal is None or not reviews:
            raise ValueError("a child needs its proposal and revision history")
        if any(r.candidate_id != candidate.candidate_id for r in reviews):
            raise ValueError("review belongs to another candidate")
        if reviews[-1].revision != candidate.revision or any(r.approved for r in reviews[:-1]):
            raise ValueError("reviews do not correspond to the final candidate revision")
        if len({r.revision for r in reviews}) != len(reviews):
            raise ValueError("duplicate revision in repair history")
        parent = candidate.proposal.parent_id
        history = _encode([asdict(r) for r in reviews])
        record = (_encode(asdict(candidate)), history)
        with self._connection(write=True) as db:
            if db.execute("SELECT 1 FROM nodes WHERE id=?", (parent,)).fetchone() is None:
                raise ValueError(f"unknown parent: {parent}")
            saved = db.execute("SELECT candidate, reviews FROM nodes WHERE id=?",
                               (candidate.candidate_id,)).fetchone()
            if saved is None:
                db.execute("INSERT INTO nodes VALUES (?, ?, ?, ?)", (candidate.candidate_id, parent, *record))
            elif saved != record:
                raise ValueError("candidate ID already has a different history")

    def candidates(self) -> tuple[Candidate, ...]:
        """Insertion order is parent-first, including the baseline and rejected candidates."""
        with self._connection() as db:
            return tuple(_candidate(data) for data, in db.execute("SELECT candidate FROM nodes ORDER BY rowid"))

    @staticmethod
    def _node(db, candidate_id):
        row = db.execute("SELECT candidate, reviews FROM nodes WHERE id=?", (candidate_id,)).fetchone()
        if row is None:
            raise KeyError(candidate_id)
        return _candidate(row[0]), tuple(Review(**item) for item in json.loads(row[1]))

    def reviews(self, candidate_id: str) -> tuple[Review, ...]:
        with self._connection() as db:
            return self._node(db, candidate_id)[1]

    def record_run(self, result: RunResult) -> None:
        """A run ID identifies one immutable result, including failure or timeout."""
        request = result.request
        if request.config_digest != self.config_digest:
            raise ValueError("run belongs to another configuration")
        with self._connection(write=True) as db:
            node, reviews = self._node(db, request.candidate_id)
            if request.revision != node.revision or (reviews and not reviews[-1].approves(node)):
                raise ValueError("run does not match an evaluable revision")
            data = _encode(asdict(result))
            saved = db.execute("SELECT result FROM runs WHERE id=?", (request.run_id,)).fetchone()
            if saved is None:
                db.execute("INSERT INTO runs VALUES (?, ?, ?)", (request.run_id, node.candidate_id, data))
            elif saved != (data,):
                raise ValueError("run ID already has a different result")

    def runs(self, candidate_id: str) -> tuple[RunResult, ...]:
        with self._connection() as db:
            self._node(db, candidate_id)
            results = []
            for data, in db.execute("SELECT result FROM runs WHERE node=? ORDER BY rowid", (candidate_id,)):
                fields = json.loads(data)
                fields["request"] = RunRequest(**fields["request"])
                fields["status"] = RunStatus(fields["status"])
                results.append(RunResult(**fields))
            return tuple(results)

    def record_decision(self, decision: Decision) -> None:
        """Persist the evaluator's final verdict for one candidate/comparator pair."""
        key = (decision.candidate_id, decision.comparator_id)
        data = _encode(asdict(decision))
        with self._connection(write=True) as db:
            saved = db.execute("SELECT record FROM decisions WHERE node=? AND comparator=?", key).fetchone()
            if saved is None:
                db.execute("INSERT INTO decisions VALUES (?, ?, ?)", (*key, data))
            elif saved != (data,):
                raise ValueError("candidate/comparator pair already has a different final decision")

    def decisions(self, candidate_id: str) -> tuple[Decision, ...]:
        with self._connection() as db:
            self._node(db, candidate_id)
            records = []
            for data, in db.execute("SELECT record FROM decisions WHERE node=? ORDER BY rowid", (candidate_id,)):
                fields = json.loads(data)
                fields["verdict"] = Verdict(fields["verdict"])
                records.append(Decision(**fields))
            return tuple(records)
