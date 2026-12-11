"""Heuristic grounding / hallucination check.

An answer is split into claims (sentences). A claim is *supported* when enough of its
content words appear in the context and every number it mentions also appears in the
context. The grounding score is the fraction of supported claims.

Known limitations (this is a cheap lexical baseline, not an entailment model):

* Paraphrases and synonyms are not recognised, so faithful but reworded answers can be
  flagged as unsupported (false positives).
* Negation and word order are ignored: "X is not Y" is "supported" by "X is Y"
  (false negatives).
* Very short claims (fewer than ``min_content_tokens`` content words) get a strict rule:
  every content word must appear in the context, because a partial-overlap ratio over one
  or two words is meaningless.
* English stop-word list and naive plural folding only (no real stemming/lemmatisation).

Use an LLM judge or an NLI model for anything beyond smoke-level screening.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

_STOPWORD_TEXT = """
    a an the and or but if of to in on at by for with from as is are was were be been being
    it its this that these those there here which who whom whose what when where why how
    i you he she we they them his her our their my your me us do does did done has have had
    not no so than then too very can could should would will may might must shall into over
    about after before also just only such any all some more most other each per via
    yes"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    support: float
    supported: bool


@dataclass(frozen=True)
class GroundingResult:
    score: float
    hallucinated: bool
    claims: tuple[ClaimCheck, ...]


def _stem(token: str) -> str:
    """Naive plural folding ("weeks" -> "week") so trivial inflections still match."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in STOPWORDS]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def split_claims(answer: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(answer.strip()) if s.strip()]


_ABSTENTIONS = ("i don't know", "i do not know", "not stated", "cannot answer", "not mentioned")


def check_grounding(
    answer: str,
    context: str,
    *,
    threshold: float = 0.6,
    min_content_tokens: int = 2,
) -> GroundingResult:
    """Score how well ``answer`` is supported by ``context`` (1.0 = fully supported)."""
    lowered = answer.strip().lower()
    if not lowered or any(lowered.startswith(a) for a in _ABSTENTIONS):
        # Abstaining is not a hallucination; it is scored as fully grounded.
        return GroundingResult(score=1.0, hallucinated=False, claims=())

    context_tokens = set(_content_tokens(context))
    context_numbers = _numbers(context)
    checks: list[ClaimCheck] = []
    for claim in split_claims(answer):
        tokens = _content_tokens(claim)
        numbers_ok = _numbers(claim) <= context_numbers
        if len(tokens) < min_content_tokens:
            support = 1.0 if all(t in context_tokens for t in tokens) else 0.0
            supported = support == 1.0 and numbers_ok
        else:
            support = sum(t in context_tokens for t in tokens) / len(tokens)
            supported = support >= threshold and numbers_ok
        checks.append(ClaimCheck(claim=claim, support=round(support, 4), supported=supported))

    if not checks:
        return GroundingResult(score=1.0, hallucinated=False, claims=())
    score = sum(c.supported for c in checks) / len(checks)
    return GroundingResult(
        score=round(score, 4),
        hallucinated=any(not c.supported for c in checks),
        claims=tuple(checks),
    )
