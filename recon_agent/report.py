"""Итоговый отчёт запуска: собирается из базы, а не из текста модели."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from .tools import rub


def build_report(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        return None
    matches = conn.execute(
        """
        SELECT m.payment_id, m.ledger_id, m.amount_kop, m.method, m.reason, p.counterparty, o.name AS object
        FROM matches m
        JOIN payments p ON p.id = m.payment_id
        JOIN ledger l ON l.id = m.ledger_id
        JOIN objects o ON o.code = l.object_code
        WHERE m.run_id = ? ORDER BY m.payment_id
        """, (run_id,)).fetchall()
    flags = conn.execute(
        """
        SELECT f.kind, f.payment_id, f.ledger_id, f.comment,
               p.amount_kop - COALESCE((SELECT sum(amount_kop) FROM matches
                                        WHERE run_id = f.run_id AND payment_id = p.id), 0) AS payment_left,
               l.amount_kop - COALESCE((SELECT sum(amount_kop) FROM matches
                                        WHERE run_id = f.run_id AND ledger_id = l.id), 0) AS ledger_left,
               COALESCE(p.counterparty, l.counterparty) AS counterparty
        FROM flags f
        LEFT JOIN payments p ON p.id = f.payment_id
        LEFT JOIN ledger l ON l.id = f.ledger_id
        WHERE f.run_id = ? ORDER BY f.kind, f.payment_id, f.ledger_id
        """, (run_id,)).fetchall()

    def amount_at_risk(f: sqlite3.Row) -> int:
        if f["kind"] == "amount_mismatch":
            return int(abs(f["payment_left"] - f["ledger_left"]))
        return int(f["payment_left"] or f["ledger_left"] or 0)

    return {
        "run_id": run_id,
        "status": run["status"],
        "period": {"from": run["date_from"], "to": run["date_to"]},
        "summary": run["summary"],
        "risks": json.loads(run["risks"]) if run["risks"] else [],
        "error": run["error"],
        "matches": [
            {"payment_id": m["payment_id"], "ledger_id": m["ledger_id"], "method": m["method"],
             "reason": m["reason"], "counterparty": m["counterparty"], "object": m["object"],
             "amount_rub": rub(m["amount_kop"])}
            for m in matches],
        "discrepancies": [
            {"kind": f["kind"], "payment_id": f["payment_id"] or None, "ledger_id": f["ledger_id"] or None,
             "counterparty": f["counterparty"], "amount_at_risk_rub": rub(amount_at_risk(f)),
             "comment": f["comment"]}
            for f in flags],
        "totals": {
            "matched_by_doc_no": sum(1 for m in matches if m["method"] == "doc_no"),
            "allocated_rub": rub(sum(m["amount_kop"] for m in matches)),
            "matched_by_agent": sum(1 for m in matches if m["method"] == "agent"),
            "discrepancies": len(flags),
            "amount_at_risk_rub": rub(sum(amount_at_risk(f) for f in flags)),
        },
        "usage": {"steps": run["step"], "input_tokens": run["input_tokens"],
                  "output_tokens": run["output_tokens"], "cost_usd": run["cost_usd"]},
    }
