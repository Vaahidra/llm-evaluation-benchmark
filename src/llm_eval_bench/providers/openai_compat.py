"""Adapter for any OpenAI-compatible Chat Completions endpoint.

Works with OpenAI itself and with compatible servers (vLLM, LM Studio, gateways) through
``base_url``. The ``openai`` SDK is imported lazily; install with ``uv sync --extra openai``.
The API key is read from the environment variable named by ``api_key_env``.
"""

from __future__ import annotations

import os
from typing import Any

from llm_eval_bench.providers.base import Completion, ProviderRequest


class OpenAICompatibleProvider:
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        billable: bool = True,
        client: Any = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.billable = billable
        self.name = f"openai:{model}"
        self.pricing_key = f"openai/{model}"
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError(
                    "OpenAICompatibleProvider needs the 'openai' package: uv sync --extra openai"
                ) from exc
            api_key = os.environ.get(self.api_key_env)
            if not api_key:
                raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
            self._client = openai.OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def complete(self, request: ProviderRequest) -> Completion:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        response = self._get_client().chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            raw=response,
        )
