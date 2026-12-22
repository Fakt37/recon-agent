from recon_agent.agent import ReconAgent
from recon_agent.tools import RunScope, get_unmatched_payments, prematch_by_doc_no, run_tool, unresolved_ledger


def make_scope(conn) -> RunScope:
    run_id, _ = ReconAgent(conn, client=None).create_run("2026-11-01", "2026-11-30")
    return RunScope(run_id, "2026-11-01", "2026-11-30")


def test_prematch_takes_only_same_doc_and_amount(conn):
    scope = make_scope(conn)
    assert prematch_by_doc_no(conn, scope) == 5
    pairs = {tuple(r) for r in conn.execute("SELECT payment_id, ledger_id FROM matches")}
    assert pairs == {(1, 1), (2, 2), (3, 3), (5, 5), (7, 7)}  # 4: номер совпал, сумма нет
    assert prematch_by_doc_no(conn, scope) == 5  # повтор ничего не дублирует


def test_duplicate_hint_and_not_due_ledger(conn):
    scope = make_scope(conn)
    prematch_by_doc_no(conn, scope)
    payments = {p["payment_id"]: p for p in get_unmatched_payments(conn, scope, 50, 0)["payments"]}
    assert payments[9]["possible_duplicate_of"] == [1]
    assert payments[10]["possible_duplicate_of"] == []
    ledger_ids = {row["id"] for row in unresolved_ledger(conn, scope)}
    assert ledger_ids == {4, 6, 8, 9}  # 10: срок оплаты после периода


def test_match_rejects_different_amounts(conn):
    scope = make_scope(conn)
    text, is_error = run_tool(conn, scope, "match_payment", {"payment_id": 4, "ledger_id": 4, "mode": "full", "reason": "К-15"})
    assert is_error and "flag_amount_mismatch" in text and "split_payment" in text


def test_match_is_idempotent_and_exclusive(conn):
    scope = make_scope(conn)
    args = {"payment_id": 6, "ledger_id": 6, "mode": "full", "reason": "счёт КП-312"}
    assert run_tool(conn, scope, "match_payment", args)[1] is False
    text, is_error = run_tool(conn, scope, "match_payment", args)
    assert not is_error and "уже" in text
    text, is_error = run_tool(conn, scope, "flag_payment",
                              {"payment_id": 6, "kind": "payment_without_entry", "comment": "x"})
    assert is_error and "распределён полностью" in text


def test_flag_requires_comment_and_real_mismatch(conn):
    scope = make_scope(conn)
    assert run_tool(conn, scope, "flag_ledger", {"ledger_id": 9, "comment": " "})[1]
    assert run_tool(conn, scope, "flag_amount_mismatch", {"payment_id": 6, "ledger_id": 6, "comment": "x"})[1]


def test_bad_calls_return_errors_instead_of_raising(conn):
    scope = make_scope(conn)
    assert run_tool(conn, scope, "drop_table", {}) == ("Неизвестный инструмент drop_table.", True)
    assert run_tool(conn, scope, "find_ledger_candidates", {"payment_id": 999})[1]
    assert run_tool(conn, scope, "find_ledger_candidates", {"wrong": 1})[1]
