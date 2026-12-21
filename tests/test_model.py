"""Tests for the model client and its meter: retries, waiting out refusals, counting, and the
pinning of every request to one provider."""

import asyncio

import httpx2
import pytest

from fake_model_server import FakeModelServer, finish_step
from parallelise.config import Settings
from parallelise.errors import ModelError
from parallelise.model import ModelClient, Throttle, provider_pin


def client_for(server, waits, **settings):
    values = {"gateway_url": server.url if server else "http://127.0.0.1:9/v1", "model": "local",
              "api_key": "k", **settings}  # fmt: skip
    return ModelClient(Settings(**values), retry_delay_s=0, sleep=waits.append)


def test_a_chat_returns_the_message_and_the_meter_counts_it():
    with FakeModelServer([finish_step("hello", 7, 3)]) as server:
        with client_for(server, []) as client:
            assert client.chat([{"role": "user", "content": "hi"}])["content"] == "hello"
            used = client.meter.summary()
    assert (used["requests"], used["prompt_tokens"], used["completion_tokens"]) == (1, 7, 3)


@pytest.mark.parametrize(("statuses", "answered"), [([500], True), ([500, 502, 503], False),
                                                    ([400], False)])  # fmt: skip
def test_server_errors_are_tried_again_three_times_and_client_errors_not(statuses, answered):
    with FakeModelServer([finish_step("ok", 1, 1)], statuses=statuses) as server:
        with client_for(server, []) as client:
            if answered:
                client.chat([])
            else:
                with pytest.raises(ModelError):
                    client.chat([])
        assert server.refused == len(statuses)


def test_an_endpoint_that_cannot_be_reached_is_reported_after_three_attempts():
    with client_for(None, []) as client, pytest.raises(ModelError, match="3 attempts"):
        client.chat([])


def test_refusals_are_waited_out_with_a_fixed_pause_and_not_counted():
    waits: list[float] = []
    with FakeModelServer([finish_step("ok", 1, 1)], statuses=[429, 429], retry_after="3") as server:
        with client_for(server, waits) as client:
            client.chat([])
            assert client.meter.summary()["requests"] == 1
    assert waits == [10.0, 10.0]


def test_waiting_stops_when_the_allowance_is_spent():
    waits: list[float] = []
    with FakeModelServer([finish_step("ok", 1, 1)], statuses=[429] * 10) as server:
        with client_for(server, waits, throttle_wait_s=10) as client:
            with pytest.raises(ModelError, match="429"):
                client.chat([])
    assert sum(waits) == 10


PIN = {"only": ["deepinfra"], "allow_fallbacks": False, "quantizations": ["fp8"]}


def test_a_pinned_client_sends_the_pin_and_notes_the_provider_that_answered():
    with FakeModelServer([finish_step("hello", 7, 3)], provider="DeepInfra") as server:
        with client_for(server, [], provider="deepinfra/fp8") as client:
            assert client.chat([{"role": "user", "content": "hi"}])["content"] == "hello"
            used = client.meter.summary()
    assert server.requests[0]["provider"] == PIN
    assert server.requests[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert used["providers"] == ["DeepInfra"] and used["requests"] == 1


def test_a_client_that_is_not_pinned_sends_no_pin():
    with FakeModelServer([finish_step("hello", 7, 3)]) as server:
        with client_for(server, []) as client:
            client.chat([])
            assert client.meter.summary()["providers"] == []
    assert "provider" not in server.requests[0]


@pytest.mark.parametrize(("tag", "pin"), [
    ("deepinfra/fp8", PIN),
    ("deepinfra/fp8/flex", PIN),
    ("moonshotai", {"only": ["moonshotai"], "allow_fallbacks": False}),
    ("amazon-bedrock/eu-west-1", {"only": ["amazon-bedrock"], "allow_fallbacks": False}),
    ("coreweave/int4", {"only": ["coreweave"], "allow_fallbacks": False,
                        "quantizations": ["int4"]}),
    ("", None),
])  # fmt: skip
def test_the_pin_reads_openrouter_s_tags_for_a_provider_and_its_precision(tag, pin):
    assert provider_pin(tag) == pin


def test_the_throttle_pauses_until_its_allowance_is_spent():
    throttle = Throttle(25)
    assert [throttle.next_wait() for _ in range(3)] == [10.0, 10.0, None]
    assert Throttle(0).next_wait() is None


def test_the_asynchronous_client_of_pydantic_ai_waits_and_is_counted_by_the_same_meter():
    transport = pytest.importorskip("parallelise.agents.pydantic_agent").MeteredTransport
    waits: list[float] = []

    async def asleep(seconds):
        waits.append(seconds)

    with FakeModelServer([finish_step("ok", 4, 2)], statuses=[429], provider="DeepInfra") as server:
        with client_for(server, [], provider="deepinfra/fp8") as client:
            client.meter.async_sleep = asleep

            async def ask():
                async with httpx2.AsyncClient(transport=transport(client.meter)) as c:
                    await c.post(f"{server.url}/chat/completions", json={"model": "local"})

            asyncio.run(ask())
            used = client.meter.summary()
            assert used["completion_tokens"] == 2 and used["providers"] == ["DeepInfra"]
    assert waits == [10.0]
    assert server.requests[0] == {"model": "local", "provider": PIN}
