"""OpenAI-compatible chat client (stdlib only) with retries, backoff and token accounting.
Works with DeepSeek, vLLM, OpenAI and anything else that speaks /chat/completions."""

from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

Transport = Callable[[str, dict, dict], dict]
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMHTTPError(Exception):
    def __init__(self, status: int, body: str = ""):
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status = status


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    retries: int = 0

    def add(self, data: dict) -> None:
        u = data.get("usage") or {}
        self.prompt_tokens += int(u.get("prompt_tokens", 0))
        self.completion_tokens += int(u.get("completion_tokens", 0))
        self.calls += 1


def default_transport(url: str, headers: dict, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise LLMHTTPError(e.code, e.read().decode(errors="replace")) from e


def chat(base_url: str, api_key: str, model: str, messages: list[dict], transport: Optional[Transport] = None,
         temperature: float = 0.0, max_tokens: int = 2000, retries: int = 4, backoff: float = 1.0,
         sleep: Callable[[float], None] = time.sleep, usage: Optional[Usage] = None) -> str:
    """One chat completion. Retries rate limits, 5xx and network errors with exponential backoff and jitter;
    non-retryable HTTP errors (auth, bad request) are raised immediately."""
    transport = transport or default_transport
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(retries + 1):
        try:
            data = transport(url, headers, payload)
            if usage is not None:
                usage.add(data)
            return data["choices"][0]["message"]["content"]
        except LLMHTTPError as e:
            if e.status not in RETRYABLE or attempt == retries:
                raise
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        if usage is not None:
            usage.retries += 1
        sleep(backoff * (2 ** attempt) * (0.5 + random.random()))
    raise RuntimeError("unreachable")
