"""The client for an OpenAI-compatible chat endpoint, and the meter that every call goes through.

One ``Meter`` serves a whole run, so that every design's requests are timed and counted in the
same way: the meter's transport serves the synchronous clients, and the Pydantic AI design's
module has one for its asynchronous client. Both pause for ``PAUSE_S`` seconds after each
refusal of a busy service (HTTP 429) and ask again, until the pauses for one request would pass
``Settings.throttle_wait_s``. When ``Settings.provider`` names one of OpenRouter's providers, the
meter adds to every chat request the setting that lets that provider alone answer, and it notes
the provider that each answer names.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings
from .errors import ModelError, ParalleliseError

log = logging.getLogger("parallelise.model")

MAX_ATTEMPTS = 3
#: The pause, in seconds, after each refusal of a busy model service (HTTP 429).
PAUSE_S = 10.0
#: The names of precision that OpenRouter puts in its tags for providers, such as deepinfra/fp8.
_PRECISION = re.compile(r"u?int\d+|(mx|nv)?fp\d+|bf16")


def provider_pin(tag: str) -> dict[str, Any] | None:
    """OpenRouter's setting that lets the provider named by ``tag`` alone answer a request.

    A tag is OpenRouter's name for a provider, followed after a slash by the precision of its
    weights when OpenRouter gives one, such as ``deepinfra/fp8`` or ``moonshotai``. An empty
    tag gives None, and requests are not pinned.
    """
    if not tag:
        return None
    name, *rest = tag.split("/")
    pin: dict[str, Any] = {"only": [name], "allow_fallbacks": False}
    if rest and _PRECISION.fullmatch(rest[0]):
        pin["quantizations"] = [rest[0]]
    return pin


class Throttle:
    """Decides whether to pause after each HTTP 429 answer to one request, or to give up."""

    def __init__(self, allowance_s: float) -> None:
        self.allowance_s, self.waited_s = allowance_s, 0.0

    def next_wait(self) -> float | None:
        """Return the seconds to pause before asking again, or None when another pause would pass
        the allowance."""
        if self.waited_s + PAUSE_S > self.allowance_s:
            return None
        self.waited_s += PAUSE_S
        log.warning("the endpoint answered HTTP 429 (too many requests); waiting %g seconds "
                    "(%g of %g seconds of waiting used)", PAUSE_S, self.waited_s, self.allowance_s)
        return PAUSE_S


@dataclass
class Call:
    """One accepted answer of the model: how long it took, the tokens it used, and the provider
    that the answer names, if it names one."""

    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    provider: str = ""


class Meter:
    """Times and counts the model's answers, and waits out its refusals, for one run.

    ``provider`` is OpenRouter's tag for the provider to which every request is pinned, or empty.
    ``sleep`` and ``async_sleep`` replace the waits, for tests.
    """

    def __init__(self, throttle_wait_s: float, sleep: Callable[[float], None] = time.sleep,
                 async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 provider: str = "") -> None:  # fmt: skip
        self.throttle_wait_s, self.sleep, self.async_sleep = throttle_wait_s, sleep, async_sleep
        self.pin = provider_pin(provider)
        self.calls: list[Call] = []

    def pinned(self, request: Any, make: Callable[..., Any]) -> Any:
        """Return a chat request with the provider's pin added to its body, made with ``make``.

        Any other request, or any request when nothing is pinned, is returned as it is.
        """
        if self.pin is None or not request.url.path.endswith("chat/completions"):
            return request
        body = json.loads(request.content or b"{}")
        body["provider"] = self.pin
        headers = [(k, v) for k, v in request.headers.multi_items()
                   if k.lower() != "content-length"]  # fmt: skip
        return make(request.method, request.url, headers=headers,
                    content=json.dumps(body).encode(), extensions=request.extensions)  # fmt: skip

    def record(self, request: Any, response: Any, elapsed: float) -> None:
        """Count an accepted answer to a chat request, and note the provider that it names."""
        if response.status_code >= 400 or not request.url.path.endswith("chat/completions"):
            return
        try:
            answer = response.json()
            usage, provider = answer.get("usage") or {}, str(answer.get("provider") or "")
        except (ValueError, AttributeError):
            usage, provider = {}, ""
        self.calls.append(Call(elapsed, int(usage.get("prompt_tokens") or 0),
                               int(usage.get("completion_tokens") or 0), provider))  # fmt: skip

    def transport(self) -> httpx.BaseTransport:
        """A transport for an ``httpx.Client`` that reaches the model."""
        return _MeteredTransport(self, httpx.HTTPTransport())

    def summary(self) -> dict[str, Any]:
        """The requests, tokens, mean latency, completion tokens per second and providers so far.

        The rate divides the tokens generated by the time spent waiting for answers, so it
        measures the endpoint and not the agent's own work between calls. The providers are those
        that the answers name, each once.
        """
        waiting = sum(c.latency_s for c in self.calls)
        completion = sum(c.completion_tokens for c in self.calls)
        return {
            "requests": len(self.calls),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "completion_tokens": completion,
            "latency_mean_s": waiting / len(self.calls) if self.calls else 0.0,
            "tokens_per_second": completion / waiting if waiting > 0 else 0.0,
            "providers": sorted({c.provider for c in self.calls if c.provider}),
        }


class _MeteredTransport(httpx.BaseTransport):
    def __init__(self, meter: Meter, inner: httpx.BaseTransport) -> None:
        self.meter, self.inner = meter, inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        request = self.meter.pinned(request, httpx.Request)
        throttle = Throttle(self.meter.throttle_wait_s)
        while True:
            started = time.perf_counter()
            response = self.inner.handle_request(request)
            if response.status_code == 429:
                wait = throttle.next_wait()
                if wait is not None:
                    response.close()
                    self.meter.sleep(wait)
                    continue
            response.read()
            self.meter.record(request, response, time.perf_counter() - started)
            return response

    def close(self) -> None:
        self.inner.close()


class ModelClient:
    """Calls a chat-completions endpoint, through a meter that counts every answer.

    ``retry_delay_s`` is the wait before the second attempt after a connection error or a
    server error, doubled for the third; ``sleep`` replaces the waits, for tests.
    """

    def __init__(self, settings: Settings, retry_delay_s: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings, self.retry_delay_s, self.sleep = settings, retry_delay_s, sleep
        self.meter = Meter(settings.throttle_wait_s, sleep, provider=settings.provider)
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        try:
            self._http = httpx.Client(base_url=settings.gateway_url.rstrip("/") + "/",
                                      headers=headers, timeout=settings.request_timeout_s,
                                      transport=self.meter.transport())  # fmt: skip
        except httpx.InvalidURL as exc:
            raise ParalleliseError(
                f"The gateway URL {settings.gateway_url!r} is not a usable web address ({exc}). "
                "Give --gateway-url, for example http://localhost:4000/v1."
            ) from exc

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ModelClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
        """Send one chat request and return the assistant's message.

        Connection errors and server errors (HTTP 5xx) are tried again, up to three attempts
        in all. HTTP 429 is waited out by the meter's transport. Other client errors (HTTP 4xx)
        are not tried again, because repeating a bad request cannot help.
        """
        payload: dict[str, Any] = {"model": self.settings.model, "messages": messages,
                                   "temperature": self.settings.temperature}  # fmt: skip
        if tools:
            payload["tools"] = tools
        problem = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._http.post("chat/completions", json=payload)
            except httpx.TransportError as exc:
                problem = f"could not reach {self.settings.gateway_url} ({exc})"
            else:
                status = response.status_code
                if status == 429:
                    raise ModelError(
                        "The endpoint kept answering HTTP 429 (too many requests) for the "
                        f"{self.settings.throttle_wait_s:g} seconds of waiting allowed. Try "
                        "again later, lower the load on the gateway, or raise "
                        "PARALLELISE_THROTTLE_WAIT."
                    )
                if status < 400:
                    return _message(response)
                if status < 500:
                    raise ModelError(
                        f"The endpoint rejected the request with HTTP {status}: "
                        f"{response.text[:300]!r}. Check the model name "
                        f"({self.settings.model!r}) and the API key."
                    )
                problem = f"the endpoint returned HTTP {status}"
            log.warning("attempt %d of %d: %s", attempt, MAX_ATTEMPTS, problem)
            if attempt < MAX_ATTEMPTS:
                self.sleep(self.retry_delay_s * attempt)
        raise ModelError(
            f"The model call failed after {MAX_ATTEMPTS} attempts: {problem}. "
            "Check that the gateway is running."
        )

def _message(response: httpx.Response) -> dict[str, Any]:
    """The assistant's message in a chat completion, with empty content rather than none."""
    try:
        message = dict(response.json()["choices"][0]["message"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ModelError(
            "The endpoint answered, but the reply is not a chat completion "
            f"({type(exc).__name__}). Check that the URL ends in /v1 and names an "
            "OpenAI-compatible server."
        ) from exc
    if message.get("content") is None:
        message["content"] = ""
    return message
