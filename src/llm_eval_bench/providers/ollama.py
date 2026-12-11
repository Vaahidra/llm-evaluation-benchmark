"""Adapter for a local Ollama server (``/api/chat``, non-streaming).

Uses only the standard library. Local inference is not billable by default, but it still
goes through the cost guard with whatever price the pricing table assigns to it.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from typing import Any

from llm_eval_bench.providers.base import Completion, ProviderRequest

Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    # The scheme is restricted to http(s) in OllamaProvider.__init__, hence the S310 waivers.
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


class OllamaProvider:
    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        billable: bool = False,
        transport: Transport | None = None,
    ) -> None:
        if not host.startswith(("http://", "https://")):
            raise ValueError("Ollama host must start with http:// or https://")
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.billable = billable
        self.name = f"ollama:{model}"
        self.pricing_key = f"ollama/{model}"
        self._transport = transport or _http_post_json

    def complete(self, request: ProviderRequest) -> Completion:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
        }
        body = self._transport(f"{self.host}/api/chat", payload, self.timeout)
        return Completion(
            text=str(body.get("message", {}).get("content", "")),
            input_tokens=int(body.get("prompt_eval_count", 0) or 0),
            output_tokens=int(body.get("eval_count", 0) or 0),
            raw=body,
        )
