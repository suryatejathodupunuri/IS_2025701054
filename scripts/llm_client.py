"""Minimal client for llama.cpp `llama-server` (one per GPU), reached through an SSH tunnel.

OpenAI-compatible /v1/chat/completions. Thinking is switched per request with
chat_template_kwargs.enable_thinking; the server (--reasoning-format deepseek)
returns the reasoning in `reasoning_content`, separate from the answer.
Several base URLs can be given; requests are spread round-robin over them.
"""
from __future__ import annotations

import itertools
import threading
import time

import requests

DEFAULT_URLS = "http://127.0.0.1:8080,http://127.0.0.1:8081,http://127.0.0.1:8082"


class LLM:
    def __init__(self, base_urls: str, model: str, timeout: int = 1800):
        self.urls = [u.strip().rstrip("/") for u in base_urls.split(",") if u.strip()]
        self.model = model
        self.timeout = timeout
        self._rr = itertools.cycle(self.urls)
        self._lock = threading.Lock()
        for u in self.urls:  # fail early if a tunnel/server is missing or serves another model
            served = [m["id"] for m in requests.get(f"{u}/v1/models", timeout=30).json()["data"]]
            if model not in served:
                raise SystemExit(f"{u} is serving {served}, not {model!r}. "
                                 f"Start the right model with 2_gpu_serve.sh on the GPU node.")

    def _next(self) -> str:
        with self._lock:
            return next(self._rr)

    def chat(self, system: str, user: str, think: bool, max_tokens: int,
             temperature: float = 0.0, retries: int = 3) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": think},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 42,
        }
        last = None
        for attempt in range(retries):
            url = self._next()
            t0 = time.time()
            try:
                r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=self.timeout)
                r.raise_for_status()
                j = r.json()
                ch = j["choices"][0]
                msg = ch["message"]
                return {
                    "content": msg.get("content"),
                    "reasoning": msg.get("reasoning_content"),
                    "finish_reason": ch.get("finish_reason"),  # "stop" or "length"
                    "usage": j.get("usage", {}),
                    "server": url,
                    "latency_s": round(time.time() - t0, 2),
                }
            except (requests.RequestException, KeyError, ValueError) as e:
                last = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"request failed after {retries} tries: {last}")
