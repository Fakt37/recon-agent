"""Оценка качества сверки по эталону: точность и полнота сопоставлений и отметок."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass
class Score:
    precision: float
    recall: float
    missing: list[tuple[Any, ...]]
    extra: list[tuple[Any, ...]]

    @property
    def f1(self) -> float:
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * self.precision * self.recall / (self.precision + self.recall)


def _score(expected: set[tuple[Any, ...]], actual: set[tuple[Any, ...]]) -> Score:
    hit = expected & actual
    precision = len(hit) / len(actual) if actual else (1.0 if not expected else 0.0)
    recall = len(hit) / len(expected) if expected else 1.0
    return Score(precision, recall, sorted(expected - actual), sorted(actual - expected))


def score_run(conn: sqlite3.Connection, run_id: str, case: dict[str, Any]) -> dict[str, Score]:
    matches = {tuple(r) for r in conn.execute(
        "SELECT payment_id, ledger_id FROM matches WHERE run_id = ?", (run_id,))}
    flags = {tuple(r) for r in conn.execute(
        "SELECT kind, payment_id, ledger_id FROM flags WHERE run_id = ?", (run_id,))}
    return {
        "matches": _score({tuple(m) for m in case["expected_matches"]}, matches),
        "flags": _score({tuple(f) for f in case["expected_flags"]}, flags),
    }
