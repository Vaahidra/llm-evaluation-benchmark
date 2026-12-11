"""Anthropic Messages API adapter.

The ``anthropic`` SDK is imported lazily on first use so that the package (and the test
suite) never requires it. Install with ``uv sync --extra anthropic``. The API key is read
by the SDK from the ``ANTHROPIC_API_KEY`` environment variable; it is never stored here.
"""

from __future__ import annotations

from typing import Any

from llm_eval_bench.providers.base import Completion, ProviderRequest


class AnthropicProvider:
    billable = True

    def __init__(self, model: str, *, client: Any = None) -> None:
        self.model = model
        self.name = f"anthropic:{model}"
        self.pricing_key = f"anthropic/{model}"
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError(
                    "AnthropicProvider needs the 'anthropic' package: uv sync --extra anthropic"
                ) from exc
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, request: ProviderRequest) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            kwargs["system"] = request.system
        response = self._get_client().messages.create(**kwargs)
        text = "".join(
            getattr(block, "text", "")
            for block in response.content
            if getattr(block, "type", "text") == "text"
        )
        return Completion(
            text=text,
            input_tokens=int(response.usage.input_tokens),
            output_tokens=int(response.usage.output_tokens),
            raw=response,
        )
