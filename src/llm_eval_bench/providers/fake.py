"""Deterministic offline provider used for tests, demos and CI."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from llm_eval_bench.providers.base import Completion, ProviderRequest, estimate_tokens

_HALLUCINATIONS = (
    "According to the 1987 Zurich audit, the figure was 4,200 units.",
    "It was decided by a committee of twelve regional directors in 2003.",
    "The original specification was drafted by the Lisbon research office.",
)


def _unit_interval(*parts: str) -> float:
    """Map arbitrary strings to a stable pseudo-random float in [0, 1)."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass(frozen=True)
class FakeProfile:
    """Behaviour knobs of a simulated model."""

    accuracy: float = 0.8
    hallucination_rate: float = 0.5
    base_latency_ms: float = 120.0
    latency_jitter_ms: float = 80.0
    ms_per_output_token: float = 4.0


FAKE_PRESETS: dict[str, FakeProfile] = {
    "oracle": FakeProfile(accuracy=1.0, hallucination_rate=0.0, base_latency_ms=300.0),
    "strong": FakeProfile(accuracy=0.9, hallucination_rate=0.3, base_latency_ms=450.0),
    "balanced": FakeProfile(accuracy=0.75, hallucination_rate=0.5, base_latency_ms=220.0),
    "fast": FakeProfile(accuracy=0.55, hallucination_rate=0.7, base_latency_ms=60.0),
}


class FakeProvider:
    """A deterministic, network-free model.

    Answers come from an ``answers`` mapping keyed by task id (passed through
    ``ProviderRequest.metadata["task_id"]``). For each task the provider deterministically
    decides, from a hash of its name and the task id, whether to answer correctly, answer
    with an ungrounded fabricated statement, or abstain. Latency and token counts are
    simulated so that every run produces the same numbers.

    A custom ``responder`` callable overrides the answer logic entirely, which is handy
    for testing judges and parsers.
    """

    billable = False

    def __init__(
        self,
        name: str = "fake",
        *,
        answers: Mapping[str, str] | None = None,
        profile: FakeProfile | None = None,
        responder: Callable[[ProviderRequest], str] | None = None,
        sleep: bool = False,
    ) -> None:
        self.name = f"fake:{name}"
        self.pricing_key = f"fake/{name}"
        self.answers = dict(answers or {})
        self.profile = profile or FakeProfile()
        self.responder = responder
        self.sleep = sleep
        self.calls: list[ProviderRequest] = []

    @classmethod
    def from_preset(cls, preset: str, answers: Mapping[str, str] | None = None) -> FakeProvider:
        if preset not in FAKE_PRESETS:
            known = ", ".join(sorted(FAKE_PRESETS))
            raise ValueError(f"Unknown fake preset {preset!r}; choose one of: {known}")
        return cls(preset, answers=answers, profile=FAKE_PRESETS[preset])

    @staticmethod
    def answer_key(suites: Iterable[object]) -> dict[str, str]:
        """Build an ``answers`` mapping (task id -> first reference) from task suites."""
        key: dict[str, str] = {}
        for suite in suites:
            for task in suite.tasks:  # type: ignore[attr-defined]
                key[task.id] = task.answers[0]
        return key

    def _answer(self, request: ProviderRequest) -> str:
        if self.responder is not None:
            return self.responder(request)
        task_id = str(request.metadata.get("task_id", request.prompt))
        reference = self.answers.get(task_id)
        roll = _unit_interval(self.name, task_id, "accuracy")
        if reference is not None and roll < self.profile.accuracy:
            return reference
        if _unit_interval(self.name, task_id, "hallucinate") < self.profile.hallucination_rate:
            pick = int(_unit_interval(self.name, task_id, "which") * len(_HALLUCINATIONS))
            return _HALLUCINATIONS[pick]
        return "I don't know."

    def complete(self, request: ProviderRequest) -> Completion:
        self.calls.append(request)
        text = self._answer(request)
        prompt = f"{request.system}\n{request.prompt}" if request.system else request.prompt
        input_tokens = estimate_tokens(prompt)
        output_tokens = min(request.max_tokens, estimate_tokens(text))
        task_id = str(request.metadata.get("task_id", request.prompt))
        jitter = _unit_interval(self.name, task_id, "latency") * self.profile.latency_jitter_ms
        latency_ms = round(
            self.profile.base_latency_ms
            + jitter
            + output_tokens * self.profile.ms_per_output_token,
            3,
        )
        if self.sleep:
            time.sleep(latency_ms / 1000)
        return Completion(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )
