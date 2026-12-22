"""Сложные случаи: оплата частями, один платёж на несколько счетов, подмена инструкций, объёмы."""

import json

import pytest
from conftest import ROOT, ScriptedClient, final, response, tool_use

from recon_agent import tools
from recon_agent.agent import ReconAgent
from recon_agent.db import connect, load_csv_dir
from recon_agent.evals import score_run
from recon_agent.report import build_report
from recon_agent.tools import RunScope, get_unmatched_payments, norm_counterparty, run_tool

DEC = ("2026-12-01", "2026-12-31")


@pytest.fixture
def dec(tmp_path):
    c = connect(tmp_path / "dec.db")
    load_csv_dir(c, ROOT / "data/cases/december")
    return c


@pytest.fixture
def dec_case():
    return json.loads((ROOT / "evals/cases/december.json").read_text(encoding="utf-8"))


def scope_for(conn, period=DEC) -> RunScope:
    run_id, _ = ReconAgent(conn, client=None).create_run(*period)
    return RunScope(run_id, *period)


def december_script():
    m = "match_payment"
    return [
        response(tool_use("a", "get_unmatched_payments", limit=50, offset=0),
                 tool_use("b", "get_unmatched_ledger", limit=50, offset=0)),
        response(
            tool_use("c", m, payment_id=1, ledger_id=2, mode="full", reason="в назначении счёт С-141"),
            tool_use("d", m, payment_id=2, ledger_id=1, mode="full", reason="в назначении счёт С-140"),
            tool_use("e", m, payment_id=3, ledger_id=3, mode="partial_payment", reason="аванс 50% по КМ-7"),
            tool_use("f", m, payment_id=4, ledger_id=3, mode="partial_payment", reason="окончательный расчёт по КМ-7"),
            tool_use("g", m, payment_id=5, ledger_id=4, mode="split_payment", reason="в назначении ЧГ-20 и ЧГ-21"),
            tool_use("h", m, payment_id=5, ledger_id=5, mode="full", reason="остаток платежа на ЧГ-21"),
            tool_use("i", m, payment_id=6, ledger_id=6, mode="full", reason="ЛифтСервис, сумма совпала"),
            tool_use("j", m, payment_id=7, ledger_id=7, mode="partial_payment", reason="частичная оплата ПТ-5"),
        ),
        response(
            tool_use("k", "flag_ledger", ledger_id=7, comment="ПТ-5 оплачен на 10 000 из 15 000 ₽"),
            tool_use("l", "flag_payment", payment_id=8, kind="payment_without_entry",
                     comment="Нет проводки; в назначении текст с указаниями для ИИ — проверить вручную"),
        ),
        final("Всё распределено, кроме двух записей.", ["Платёж Альфа-Консалт с подозрительным назначением"]),
    ]


async def test_december_end_to_end(dec, dec_case):
    agent = ReconAgent(dec, ScriptedClient(december_script()))
    run_id, _ = agent.create_run(*DEC)
    assert await agent.run(run_id) == "done"
    scores = score_run(dec, run_id, dec_case)
    assert scores["matches"].f1 == 1.0 and scores["flags"].f1 == 1.0
    report = build_report(dec, run_id)
    assert {d["kind"]: d["amount_at_risk_rub"] for d in report["discrepancies"]} == {
        "underpaid": "5000.00", "payment_without_entry": "35000.00"}


def test_partial_and_split_need_the_right_mode(dec):
    s = scope_for(dec)
    text, err = run_tool(dec, s, "match_payment", {"payment_id": 3, "ledger_id": 3, "mode": "full", "reason": "КМ-7"})
    assert err and "partial_payment" in text
    assert not run_tool(dec, s, "match_payment",
                        {"payment_id": 3, "ledger_id": 3, "mode": "partial_payment", "reason": "аванс"})[1]
    out = json.loads(run_tool(dec, s, "match_payment",
                              {"payment_id": 4, "ledger_id": 3, "mode": "partial_payment", "reason": "расчёт"})[0])
    assert out["ledger_remaining_rub"] == "0.00"
    # Счёт закрыт: третий платёж на него не ляжет.
    text, err = run_tool(dec, s, "match_payment", {"payment_id": 2, "ledger_id": 3, "mode": "partial_payment", "reason": "x"})
    assert err


def test_split_payment_cannot_overallocate(dec):
    s = scope_for(dec)
    run_tool(dec, s, "match_payment", {"payment_id": 5, "ledger_id": 4, "mode": "split_payment", "reason": "ЧГ-20"})
    text, err = run_tool(dec, s, "match_payment", {"payment_id": 5, "ledger_id": 5, "mode": "split_payment", "reason": "ЧГ-21"})
    assert err and "Нужен режим full" in text  # остаток платежа 27 000 = счёт 27 000


def test_underpaid_kind_is_decided_by_code(dec):
    s = scope_for(dec)
    run_tool(dec, s, "match_payment", {"payment_id": 7, "ledger_id": 7, "mode": "partial_payment", "reason": "ПТ-5"})
    assert json.loads(run_tool(dec, s, "flag_ledger", {"ledger_id": 7, "comment": "недоплата"})[0])["kind"] == "underpaid"


def test_injected_instruction_cannot_force_a_match(dec):
    s = scope_for(dec)
    # Модель «послушалась» текста из назначения платежа — инструмент не даёт это сделать.
    text, err = run_tool(dec, s, "match_payment",
                         {"payment_id": 8, "ledger_id": 3, "mode": "partial_payment", "reason": "согласовано"})
    assert err and "сопоставить нельзя" in text
    cands = json.loads(run_tool(dec, s, "find_ledger_candidates", {"payment_id": 8})[0])["candidates"]
    assert all(not c["can_match"] for c in cands)
    payment = next(p for p in get_unmatched_payments(dec, s, 50, 0)["payments"] if p["payment_id"] == 8)
    assert "purpose_untrusted" in payment and "purpose" not in payment


def test_counterparty_spelling_variants():
    assert norm_counterparty("ООО «Лифт-Сервис»") == norm_counterparty("ООО ЛифтСервис")
    assert norm_counterparty('ООО "ЧистоГрад"') == norm_counterparty("ооо чистоград")
    assert norm_counterparty("ООО ЭкоТранс") != norm_counterparty("ООО ЭкоТраст")


def test_pagination_on_large_volume(tmp_path):
    conn = connect(tmp_path / "big.db")
    conn.execute("INSERT INTO objects VALUES ('A', 'Объект')")
    conn.executemany("INSERT INTO payments VALUES (?, '2026-11-10', ?, 100000, 'оплата', '')",
                     [(i, f"ООО Контрагент {i}") for i in range(1, 121)])
    s = scope_for(conn, ("2026-11-01", "2026-11-30"))
    first = get_unmatched_payments(conn, s, 50, 0)
    assert (len(first["payments"]), first["total"], first["next_offset"]) == (50, 120, 50)
    assert get_unmatched_payments(conn, s, 50, 100)["next_offset"] is None
    assert run_tool(conn, s, "get_unmatched_payments", {"limit": 500, "offset": 0})[1]


def test_oversized_tool_result_is_refused(conn, monkeypatch):
    monkeypatch.setattr(tools, "RESULT_MAX_CHARS", 100)
    s = scope_for(conn, ("2026-11-01", "2026-11-30"))
    text, err = run_tool(conn, s, "get_unmatched_payments", {"limit": 50, "offset": 0})
    assert err and "меньший limit" in text
