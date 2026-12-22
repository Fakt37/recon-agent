"""SQLite: справочники, проводки, платежи, запуски агента и их результаты.

Деньги храним в копейках (INTEGER), чтобы не ловить ошибки округления float.
"""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
  code TEXT PRIMARY KEY,
  name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger (
  id INTEGER PRIMARY KEY,
  object_code TEXT NOT NULL REFERENCES objects(code),
  date TEXT NOT NULL,
  due_date TEXT NOT NULL,
  category TEXT NOT NULL,
  counterparty TEXT NOT NULL,
  amount_kop INTEGER NOT NULL CHECK (amount_kop > 0),
  doc_no TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS payments (
  id INTEGER PRIMARY KEY,
  date TEXT NOT NULL,
  counterparty TEXT NOT NULL,
  amount_kop INTEGER NOT NULL CHECK (amount_kop > 0),
  purpose TEXT NOT NULL,
  doc_no TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  idempotency_key TEXT UNIQUE,
  status TEXT NOT NULL,
  date_from TEXT NOT NULL,
  date_to TEXT NOT NULL,
  step INTEGER NOT NULL DEFAULT 0,
  messages TEXT NOT NULL DEFAULT '[]',
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  summary TEXT,
  risks TEXT,
  error TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Распределение платежей по проводкам. Один счёт можно оплатить несколькими
-- платежами, а одним платежом — несколько счетов; сумма распределений не может
-- превысить ни сумму платежа, ни сумму проводки (проверяют инструменты).
CREATE TABLE IF NOT EXISTS matches (
  run_id TEXT NOT NULL REFERENCES runs(id),
  payment_id INTEGER NOT NULL REFERENCES payments(id),
  ledger_id INTEGER NOT NULL REFERENCES ledger(id),
  amount_kop INTEGER NOT NULL CHECK (amount_kop > 0),
  method TEXT NOT NULL CHECK (method IN ('doc_no', 'agent')),
  reason TEXT NOT NULL DEFAULT '',
  UNIQUE (run_id, payment_id, ledger_id)
);

-- 0 вместо NULL: в SQLite NULL в UNIQUE не считаются равными, а нам нужна
-- идемпотентность повторного вызова инструмента.
CREATE TABLE IF NOT EXISTS flags (
  run_id TEXT NOT NULL REFERENCES runs(id),
  kind TEXT NOT NULL CHECK (kind IN (
    'amount_mismatch', 'duplicate_payment',
    'payment_without_entry', 'entry_without_payment', 'underpaid')),
  payment_id INTEGER NOT NULL DEFAULT 0,
  ledger_id INTEGER NOT NULL DEFAULT 0,
  comment TEXT NOT NULL DEFAULT '',
  UNIQUE (run_id, kind, payment_id, ledger_id)
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Явная транзакция: всё или ничего."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def to_kop(value: str) -> int:
    return int((Decimal(value) * 100).to_integral_value())


def load_csv_dir(conn: sqlite3.Connection, data_dir: str | Path) -> None:
    """Загружает objects.csv, ledger.csv и payments.csv. Повторная загрузка не дублирует строки."""
    data_dir = Path(data_dir)

    def rows(name: str) -> Iterator[dict[str, str]]:
        with open(data_dir / name, encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)

    with transaction(conn):
        for r in rows("objects.csv"):
            conn.execute("INSERT OR REPLACE INTO objects VALUES (?, ?)", (r["code"], r["name"]))
        for r in rows("ledger.csv"):
            conn.execute(
                "INSERT OR REPLACE INTO ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (int(r["id"]), r["object_code"], r["date"], r["due_date"], r["category"],
                 r["counterparty"], to_kop(r["amount"]), r["doc_no"].strip()),
            )
        for r in rows("payments.csv"):
            conn.execute(
                "INSERT OR REPLACE INTO payments VALUES (?, ?, ?, ?, ?, ?)",
                (int(r["id"]), r["date"], r["counterparty"], to_kop(r["amount"]),
                 r["purpose"], r["doc_no"].strip()),
            )
