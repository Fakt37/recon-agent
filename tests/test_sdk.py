"""Настоящий SDK anthropic, но вместо сети — заглушка.

Проверяет то, что не видят тесты с подменённым клиентом: SDK принимает наши
параметры, сериализует их в ожидаемый запрос и разбирает ответ API в объекты,
которые агент умеет сохранять и отправлять обратно.
"""

import json

import anthropic
import httpx2
from conftest import happy_script

from recon_agent.agent import ReconAgent
from recon_agent.evals import score_run


def api_message(i: int, item) -> dict:
    return {
        "id": f"msg_{i}", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": item.content, "stop_reason": item.stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }


async def test_full_run_through_real_sdk(conn, case):
    replies = [api_message(i, r) for i, r in enumerate(happy_script())]
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=replies[len(requests) - 1])

    client = anthropic.AsyncAnthropic(
        api_key="test-key", base_url="http://mock.local", max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)))
    agent = ReconAgent(conn, client)
    run_id, _ = agent.create_run("2026-11-01", "2026-11-30")

    assert await agent.run(run_id) == "done"
    assert score_run(conn, run_id, case)["flags"].f1 == 1.0

    first = requests[0]
    assert first.url.path == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in first.headers["anthropic-beta"]
    body = json.loads(first.content)
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["cache_control"] == {"type": "ephemeral"}
    assert {t["name"] for t in body["tools"]} >= {"match_payment", "flag_payment"}

    # Блок thinking из первого ответа ушёл обратно в API без изменений.
    second = json.loads(requests[1].content)
    assert second["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
