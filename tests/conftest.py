"""Shared fixtures. Every test runs with outbound network access disabled."""

from __future__ import annotations

import socket

import pytest

from llm_eval_bench.pricing import ModelPrice, PricingTable
from llm_eval_bench.providers import Completion, ProviderRequest
from llm_eval_bench.tasks import parse_suite


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


class StubBillableProvider:
    """A provider that pretends to be billable, with a scripted reply and usage."""

    billable = True

    def __init__(
        self,
        name: str = "stub:paid",
        reply: str = "Paris",
        tokens: tuple[int, int] = (100, 10),
    ) -> None:
        self.name = name
        self.pricing_key = "stub/paid"
        self.reply = reply
        self.tokens = tokens
        self.calls: list[ProviderRequest] = []

    def complete(self, request: ProviderRequest) -> Completion:
        self.calls.append(request)
        return Completion(self.reply, self.tokens[0], self.tokens[1], latency_ms=10.0)


@pytest.fixture
def paid_pricing() -> PricingTable:
    return PricingTable(
        {
            "stub/paid": ModelPrice(input_per_mtok=1_000.0, output_per_mtok=2_000.0),
            "fake/*": ModelPrice(0.0, 0.0),
        }
    )


@pytest.fixture
def tiny_suite():
    return parse_suite(
        {
            "name": "tiny",
            "prompt_template": "Q: {question}\nA:",
            "tasks": [
                {"id": "t1", "question": "Capital of France?", "answers": ["Paris"]},
                {"id": "t2", "question": "2 + 2?", "answers": ["4", "four"]},
            ],
        }
    )


@pytest.fixture
def grounded_suite():
    return parse_suite(
        {
            "name": "tiny-grounded",
            "prompt_template": "{context}\nQ: {question}\nA:",
            "tasks": [
                {
                    "id": "g1",
                    "context": "The Orla network has 340 docking stations.",
                    "question": "How many docking stations?",
                    "answers": ["340"],
                }
            ],
        }
    )
