"""Provider protocol and the request/response value objects shared by all adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ProviderRequest:
    """A single generation request sent to a model provider."""

    prompt: str
    system: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    """A provider response.

    ``latency_ms`` is optional: real adapters leave it ``None`` and the runner measures
    wall-clock time; the :class:`FakeProvider` reports a deterministic simulated latency so
    that offline runs and tests are reproducible.
    """

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float | None = None
    raw: Any = None


@runtime_checkable
class ModelProvider(Protocol):
    """Anything that can turn a :class:`ProviderRequest` into a :class:`Completion`.

    ``billable`` tells the cost guard whether calling this provider can spend real money.
    ``pricing_key`` is the identifier looked up in the pricing table, e.g. ``"anthropic/<model>"``.
    """

    name: str
    pricing_key: str
    billable: bool

    def complete(self, request: ProviderRequest) -> Completion:  # pragma: no cover - protocol
        ...


def estimate_tokens(text: str) -> int:
    """Cheap, provider-agnostic token estimate (~4 characters per token, minimum 1)."""
    return max(1, round(len(text) / 4))
