from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recon_agent.db import connect, load_csv_dir

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "test.db")
    load_csv_dir(c, ROOT / "data/cases/november")
    return c


@pytest.fixture
def case():
    return json.loads((ROOT / "evals/cases/november.json").read_text(encoding="utf-8"))


def tool_use(id_: str, name: str, **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def response(*blocks: dict[str, Any], stop: str = "tool_use", inp: int = 1000, out: int = 200) -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks), stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out,
                                                 cache_read_input_tokens=0, cache_creation_input_tokens=0))


def final(summary: str = "Сверка завершена.", risks: list[str] | None = None) -> SimpleNamespace:
    return response(text(json.dumps({"summary": summary, "risks": risks or []}, ensure_ascii=False)), stop="end_turn")


class ScriptedClient:
    """Подменяет AsyncAnthropic: отдаёт заготовленные ответы по порядку и запоминает запросы."""

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **params: Any) -> Any:
        # Копия сообщений на момент вызова: агент дальше дописывает тот же список.
        self.calls.append({**params, "messages": json.loads(json.dumps(params["messages"]))})
        if not self.script:
            raise AssertionError("модель вызвана больше раз, чем ожидалось")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# Полный правильный сценарий для демо-данных: 4 ответа модели и итог.
def happy_script() -> list[Any]:
    return [
        response({"type": "thinking", "thinking": "", "signature": "sig-1"},
                 tool_use("t1", "get_unmatched_payments", limit=50, offset=0),
                 tool_use("t2", "get_unmatched_ledger", limit=50, offset=0)),
        response(tool_use("t3", "find_ledger_candidates", payment_id=6),
                 tool_use("t4", "find_ledger_candidates", payment_id=8)),
        response(
            tool_use("t5", "match_payment", payment_id=6, ledger_id=6, mode="full", reason="КП312 в назначении = счёт КП-312, сумма и контрагент совпали"),
            tool_use("t6", "match_payment", payment_id=8, ledger_id=8, mode="full", reason="ЧистоГрад, клининг БЦ «Центр», сумма совпала"),
            tool_use("t7", "flag_amount_mismatch", payment_id=4, ledger_id=4, comment="Оплачено 52 000 ₽ при начислении 50 000 ₽"),
        ),
        response(
            tool_use("t8", "flag_payment", payment_id=9, kind="duplicate_payment", comment="Повтор оплаты счёта С-101 через день"),
            tool_use("t9", "flag_payment", payment_id=10, kind="payment_without_entry", comment="Охрана ТЦ «Север»: нет проводки"),
            tool_use("t10", "flag_ledger", ledger_id=9, comment="Дератизация: срок 20.11 прошёл, оплаты нет"),
        ),
        final("Сопоставлено 7 пар, найдено 4 расхождения.", ["Вернуть дубль ЭкоТранс 18 500 ₽"]),
    ]
