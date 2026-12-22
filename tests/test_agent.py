import json

from conftest import ScriptedClient, final, happy_script, response, text, tool_use

from recon_agent.agent import MAX_NUDGES, ReconAgent, Settings
from recon_agent.evals import score_run
from recon_agent.report import build_report


async def run_with(conn, script, **settings):
    client = ScriptedClient(script)
    agent = ReconAgent(conn, client, Settings(**settings))
    run_id, _ = agent.create_run("2026-11-01", "2026-11-30")
    status = await agent.run(run_id)
    return agent, client, run_id, status


async def test_happy_path_scores_perfectly(conn, case):
    _agent, _client, run_id, status = await run_with(conn, happy_script())
    assert status == "done"
    scores = score_run(conn, run_id, case)
    assert (scores["matches"].precision, scores["matches"].recall) == (1.0, 1.0)
    assert (scores["flags"].precision, scores["flags"].recall) == (1.0, 1.0)

    report = build_report(conn, run_id)
    assert report["totals"] == {"matched_by_doc_no": 5, "matched_by_agent": 2, "discrepancies": 4,
                                "allocated_rub": "290140.50", "amount_at_risk_rub": "90700.00"}  # 2 000 + 18 500 + 64 000 + 6 200
    assert report["usage"]["steps"] == 5
    assert report["usage"]["cost_usd"] == round(5 * (1000 * 4 + 200 * 20) / 1e6, 6)


async def test_request_shape(conn):
    _, client, _, _ = await run_with(conn, happy_script())
    first = client.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["output_config"]["effort"] == "medium"
    assert first["fallbacks"] == "default"
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in first["tools"])
    # Результаты параллельных вызовов уходят одним сообщением, thinking возвращается без изменений.
    second = client.calls[1]["messages"]
    assert second[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
    assert [b["tool_use_id"] for b in second[2]["content"]] == ["t1", "t2"]


async def test_tool_error_goes_back_to_model(conn):
    script = [response(tool_use("t1", "match_payment", payment_id=4, ledger_id=4, mode="full", reason="К-15")),
              *happy_script()]
    _, client, _, status = await run_with(conn, script)
    result = client.calls[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "flag_amount_mismatch" in result["content"]
    assert status == "done"


async def test_early_finish_gets_checked_by_code(conn):
    script = happy_script()
    script.insert(3, final("Готово."))  # модель пытается закончить, не отметив 3 записи
    _, client, _run_id, status = await run_with(conn, script)
    nudge = client.calls[4]["messages"][-1]["content"][0]["text"]
    assert nudge.startswith("[проверка]") and "платёж 10" in nudge and "проводка 9" in nudge
    assert status == "done"


async def test_needs_review_when_model_keeps_skipping(conn):
    script = [final("Готово.")] * (MAX_NUDGES + 1)
    _agent, _, run_id, status = await run_with(conn, script)
    assert status == "needs_review"
    assert build_report(conn, run_id)["error"] == "Остались необработанные записи."


async def test_refusal_and_step_limit(conn):
    assert (await run_with(conn, [response(text(""), stop="refusal")]))[3] == "failed"
    loop = [response(tool_use(f"t{i}", "get_unmatched_ledger", limit=10, offset=0)) for i in range(3)]
    assert (await run_with(conn, loop, max_steps=3))[3] == "needs_review"


async def test_resume_after_crash_does_not_repeat_work(conn, case):
    script = happy_script()
    crash = [*script[:3], ConnectionError("network down")]
    agent, _, run_id, status = await run_with(conn, crash)
    assert status == "failed"
    flags_before = conn.execute("SELECT count(*) FROM flags").fetchone()[0]

    agent.client = ScriptedClient(script[3:])
    assert await agent.run(run_id) == "done"
    assert conn.execute("SELECT count(*) FROM flags").fetchone()[0] == flags_before + 3
    assert (score_run(conn, run_id, case)["flags"].recall) == 1.0


async def test_resume_executes_pending_tool_calls_first(conn):
    # Сбой после сохранения ответа модели, но до выполнения инструментов.
    agent = ReconAgent(conn, ScriptedClient([]))
    run_id, _ = agent.create_run("2026-11-01", "2026-11-30")
    pending = [{"role": "user", "content": "Сверь."},
               {"role": "assistant", "content": [tool_use("t1", "flag_ledger", ledger_id=9, comment="нет оплаты")]}]
    conn.execute("UPDATE runs SET messages = ?, status = 'failed' WHERE id = ?",
                 (json.dumps(pending, ensure_ascii=False), run_id))
    agent.client = ScriptedClient([final()])
    await agent.run(run_id)
    sent = agent.client.calls[0]["messages"]
    assert sent[-1]["content"][0]["tool_use_id"] == "t1"
    assert conn.execute("SELECT count(*) FROM flags WHERE ledger_id = 9").fetchone()[0] == 1
