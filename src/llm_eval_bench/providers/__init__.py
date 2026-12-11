"""Model providers.

Only the protocol and the offline :class:`FakeProvider` are imported eagerly. Real adapters
are resolved lazily by :func:`create_provider` so that their SDKs stay optional.
"""

from __future__ import annotations

from typing import Any

from llm_eval_bench.providers.base import (
    Completion,
    ModelProvider,
    ProviderRequest,
    estimate_tokens,
)
from llm_eval_bench.providers.fake import FAKE_PRESETS, FakeProfile, FakeProvider

__all__ = [
    "FAKE_PRESETS",
    "Completion",
    "FakeProfile",
    "FakeProvider",
    "ModelProvider",
    "ProviderRequest",
    "create_provider",
    "estimate_tokens",
]


def create_provider(spec: str, **options: Any) -> ModelProvider:
    """Build a provider from a ``kind:model`` spec.

    Supported kinds: ``fake`` (preset name), ``anthropic``, ``openai`` and ``ollama``.
    Real adapters are imported here, on demand, never at package import time.
    """
    kind, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"Provider spec must look like 'kind:model', got {spec!r}")
    kind = kind.strip().lower()
    model = model.strip()
    if kind == "fake":
        return FakeProvider.from_preset(model, answers=options.get("answers"))
    if kind == "anthropic":
        from llm_eval_bench.providers.anthropic import AnthropicProvider

        return AnthropicProvider(model)
    if kind == "openai":
        from llm_eval_bench.providers.openai_compat import OpenAICompatibleProvider

        return OpenAICompatibleProvider(model, base_url=options.get("base_url"))
    if kind == "ollama":
        from llm_eval_bench.providers.ollama import OllamaProvider

        host = options.get("ollama_host") or "http://localhost:11434"
        return OllamaProvider(model, host=host)
    raise ValueError(f"Unknown provider kind {kind!r} (expected fake, anthropic, openai, ollama)")
