"""Прогон агента на эталонных случаях с настоящей моделью.

Нужен доступ к Claude API (ant auth login или ANTHROPIC_API_KEY). Каждый прогон стоит денег:
на демо-данных это порядка нескольких центов.

    python -m evals.run_eval                 # все случаи, 1 повтор
    python -m evals.run_eval --repeat 3      # модель недетерминирована: смотрим разброс
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import anthropic

from recon_agent.agent import ReconAgent, Settings
from recon_agent.db import connect, load_csv_dir
from recon_agent.evals import score_run

ROOT = Path(__file__).resolve().parent.parent


async def run_case(case: dict, settings: Settings) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        conn = connect(Path(tmp) / "eval.db")
        load_csv_dir(conn, ROOT / case["data_dir"])
        agent = ReconAgent(conn, anthropic.AsyncAnthropic(max_retries=4), settings)
        run_id, _ = agent.create_run(case["date_from"], case["date_to"])
        status = await agent.run(run_id)
        scores = score_run(conn, run_id, case)
        row = conn.execute("SELECT step, cost_usd, input_tokens, output_tokens FROM runs WHERE id=?",
                           (run_id,)).fetchone()
        return {
            "case": case["name"], "status": status, **dict(row),
            **{f"{k}_precision": round(v.precision, 3) for k, v in scores.items()},
            **{f"{k}_recall": round(v.recall, 3) for k, v in scores.items()},
            "missing_flags": scores["flags"].missing, "extra_flags": scores["flags"].extra,
            "missing_matches": scores["matches"].missing, "extra_matches": scores["matches"].extra,
        }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    args = ap.parse_args()
    settings = Settings(model=args.model, effort=args.effort)
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "evals/cases").glob("*.json"))]
    results = []
    for case in cases:
        for _ in range(args.repeat):
            results.append(await run_case(case, settings))
            print(json.dumps(results[-1], ensure_ascii=False))
    out = ROOT / "evals/results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
