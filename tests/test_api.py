import time

from conftest import ScriptedClient, happy_script
from fastapi.testclient import TestClient

from recon_agent.agent import ReconAgent
from recon_agent.api import create_app

PERIOD = {"date_from": "2026-11-01", "date_to": "2026-11-30"}


def wait_status(http, run_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = http.get(f"/runs/{run_id}").json()["status"]
        if status not in ("queued", "running"):
            return status
        time.sleep(0.02)
    raise AssertionError("запуск не завершился")


def test_run_lifecycle_and_idempotency(conn):
    app = create_app(ReconAgent(conn, ScriptedClient(happy_script())))
    with TestClient(app) as http:
        first = http.post("/runs", json=PERIOD, headers={"Idempotency-Key": "nov-2026"})
        assert first.status_code == 202 and first.json()["created"] is True
        run_id = first.json()["run_id"]
        assert wait_status(http, run_id) == "done"

        again = http.post("/runs", json=PERIOD, headers={"Idempotency-Key": "nov-2026"}).json()
        assert again == {"run_id": run_id, "created": False, "status": "done"}

        report = http.get(f"/runs/{run_id}/report").json()
        assert report["totals"]["discrepancies"] == 4
        assert {d["kind"] for d in report["discrepancies"]} == {
            "amount_mismatch", "duplicate_payment", "payment_without_entry", "entry_without_payment"}

        assert http.post(f"/runs/{run_id}/resume").status_code == 409


def test_validation_and_404(conn):
    app = create_app(ReconAgent(conn, ScriptedClient([])))
    with TestClient(app) as http:
        assert http.post("/runs", json={"date_from": "2026-12-01", "date_to": "2026-11-01"}).status_code == 422
        assert http.post("/runs", json={"date_from": "2026-01-01", "date_to": "2026-12-31"}).status_code == 422
        assert http.get("/runs/nope").status_code == 404
        assert http.get("/runs/nope/report").status_code == 404


def test_stale_runs_become_resumable_after_restart(conn):
    agent = ReconAgent(conn, ScriptedClient(happy_script()))
    run_id, _ = agent.create_run("2026-11-01", "2026-11-30")
    conn.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run_id,))  # процесс «умер» посреди запуска

    with TestClient(create_app(agent)) as http:  # старт нового процесса
        state = http.get(f"/runs/{run_id}").json()
        assert state["status"] == "failed" and "остановился" in state["error"]
        assert http.post(f"/runs/{run_id}/resume").status_code == 202
        assert wait_status(http, run_id) == "done"
