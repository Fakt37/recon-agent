"""HTTP API на FastAPI.

POST /runs                 — запустить сверку (заголовок Idempotency-Key защищает от двойного запуска)
GET  /runs/{id}            — статус, шаги, токены, стоимость
GET  /runs/{id}/report     — отчёт: пары, расхождения, суммы под риском, итог
POST /runs/{id}/resume     — продолжить упавший запуск с последнего чекпойнта
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, model_validator

from .agent import ReconAgent, Settings
from .db import connect, load_csv_dir
from .report import build_report


class RunRequest(BaseModel):
    date_from: date
    date_to: date

    @model_validator(mode="after")
    def check_period(self) -> RunRequest:
        if self.date_from > self.date_to:
            raise ValueError("date_from позже date_to")
        if (self.date_to - self.date_from).days > 92:
            raise ValueError("период больше квартала: разбейте на части")
        return self


class RunCreated(BaseModel):
    run_id: str
    created: bool
    status: str


def create_app(agent: ReconAgent | None = None) -> FastAPI:
    tasks: dict[str, asyncio.Task[str]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if agent is None:
            import anthropic  # импорт здесь, чтобы тесты не требовали ключа

            conn = connect(os.environ.get("RECON_DB", "recon.db"))
            load_csv_dir(conn, os.environ.get("RECON_DATA", "data/cases/november"))
            client = anthropic.AsyncAnthropic(max_retries=4)  # SDK сам повторяет 429/5xx с backoff
            app.state.agent = ReconAgent(conn, client, Settings(model=os.environ.get("RECON_MODEL", "claude-opus-5-5")))
        else:
            app.state.agent = agent
        stale = app.state.agent.recover_stale()
        if stale:
            logging.getLogger("recon_agent").warning("запусков без владельца переведено в failed: %d", stale)
        yield
        for t in tasks.values():
            t.cancel()

    app = FastAPI(title="recon-agent", lifespan=lifespan)

    def start(run_id: str) -> None:
        running = tasks.get(run_id)
        if running and not running.done():
            return
        tasks[run_id] = asyncio.create_task(app.state.agent.run(run_id))

    @app.post("/runs", status_code=202, response_model=RunCreated)
    async def create_run(req: RunRequest, idempotency_key: str | None = Header(default=None)) -> Any:
        ag: ReconAgent = app.state.agent
        run_id, created = ag.create_run(req.date_from.isoformat(), req.date_to.isoformat(), idempotency_key)
        if created:
            start(run_id)
        status = ag.conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
        return RunCreated(run_id=run_id, created=created, status=status)

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        row = app.state.agent.conn.execute(
            "SELECT id, status, date_from, date_to, step, input_tokens, output_tokens, cost_usd, error, "
            "created_at, updated_at FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "запуск не найден")
        return dict(row)

    @app.get("/runs/{run_id}/report")
    async def get_report(run_id: str) -> dict[str, Any]:
        report = build_report(app.state.agent.conn, run_id)
        if report is None:
            raise HTTPException(404, "запуск не найден")
        return report

    @app.post("/runs/{run_id}/resume", status_code=202)
    async def resume(run_id: str) -> dict[str, Any]:
        row = app.state.agent.conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "запуск не найден")
        if row["status"] != "failed":
            raise HTTPException(409, f"продолжить можно только упавший запуск, сейчас: {row['status']}")
        start(run_id)
        return {"run_id": run_id, "status": "running"}

    return app


logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")
app = create_app()
