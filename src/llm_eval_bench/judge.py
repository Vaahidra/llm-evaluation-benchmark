"""LLM-as-judge protocol and two implementations.

* :class:`ReferenceF1Judge` is an offline heuristic baseline (no model calls).
* :class:`LLMJudge` asks a :class:`ModelProvider` to grade an answer against the
  references with a rubric and parses a ``SCORE: <0-10>`` line from its reply.

Judge calls made through a billable provider are included in the cost guard.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from llm_eval_bench.metrics import token_f1
from llm_eval_bench.providers.base import Completion, ModelProvider, ProviderRequest


@dataclass(frozen=True)
class JudgeVerdict:
    score: float  # normalised to [0, 1]
    rationale: str = ""
    completion: Completion | None = None


@runtime_checkable
class Judge(Protocol):
    name: str
    provider: ModelProvider | None

    def evaluate(
        self,
        *,
        question: str,
        answer: str,
        references: Sequence[str],
        context: str | None = None,
    ) -> JudgeVerdict:  # pragma: no cover - protocol
        ...


class ReferenceF1Judge:
    """Offline baseline judge: the score is the token F1 against the references."""

    name = "reference-f1"
    provider: ModelProvider | None = None

    def evaluate(
        self,
        *,
        question: str,
        answer: str,
        references: Sequence[str],
        context: str | None = None,
    ) -> JudgeVerdict:
        score = token_f1(answer, references)
        return JudgeVerdict(score=score, rationale=f"token F1 vs references = {score:.2f}")


DEFAULT_RUBRIC = """You are grading an answer to a question.
Question: {question}
Reference answer(s): {references}
{context_block}Candidate answer: {answer}

Grade correctness and faithfulness to the references{context_hint}.
Reply with one short sentence of rationale, then a final line exactly of the form
SCORE: <integer from 0 to 10>"""

_SCORE = re.compile(r"SCORE:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_score(text: str, scale: float = 10.0) -> float | None:
    """Extract the last ``SCORE: n`` from a judge reply, normalised to [0, 1]."""
    matches = _SCORE.findall(text)
    if not matches:
        return None
    value = float(matches[-1])
    return max(0.0, min(1.0, value / scale))


class LLMJudge:
    """Grades answers with a model. Unparseable replies score 0 and say so."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        rubric: str = DEFAULT_RUBRIC,
        max_tokens: int = 128,
    ) -> None:
        self.provider = provider
        self.rubric = rubric
        self.max_tokens = max_tokens
        self.name = f"llm-judge:{provider.name}"

    def build_prompt(
        self, question: str, answer: str, references: Sequence[str], context: str | None
    ) -> str:
        return self.rubric.format(
            question=question,
            references=" | ".join(references),
            context_block=f"Context: {context}\n" if context else "",
            context_hint=" and to the context" if context else "",
            answer=answer,
        )

    def evaluate(
        self,
        *,
        question: str,
        answer: str,
        references: Sequence[str],
        context: str | None = None,
    ) -> JudgeVerdict:
        prompt = self.build_prompt(question, answer, references, context)
        completion = self.provider.complete(
            ProviderRequest(prompt=prompt, max_tokens=self.max_tokens, temperature=0.0)
        )
        score = parse_score(completion.text)
        if score is None:
            return JudgeVerdict(0.0, "unparseable judge reply", completion)
        return JudgeVerdict(score, completion.text.strip(), completion)
