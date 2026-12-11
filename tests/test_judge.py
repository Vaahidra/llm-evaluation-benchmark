import pytest

from llm_eval_bench.judge import Judge, LLMJudge, ReferenceF1Judge, parse_score
from llm_eval_bench.providers import FakeProvider


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Correct.\nSCORE: 10", 1.0),
        ("score: 7", 0.7),
        ("SCORE: 3\nactually SCORE: 6", 0.6),
        ("SCORE: 42", 1.0),
        ("no score here", None),
    ],
)
def test_parse_score(text: str, expected: float | None) -> None:
    assert parse_score(text) == expected


def test_reference_judge() -> None:
    judge = ReferenceF1Judge()
    assert isinstance(judge, Judge)
    verdict = judge.evaluate(question="q", answer="Paris", references=["Paris"])
    assert verdict.score == 1.0 and verdict.completion is None


def test_llm_judge_builds_prompt_and_parses_reply() -> None:
    grader = FakeProvider("grader", responder=lambda r: "Faithful.\nSCORE: 8")
    judge = LLMJudge(grader)
    assert isinstance(judge, Judge)
    verdict = judge.evaluate(
        question="Who founded it?", answer="Aino", references=["Aino Virtanen"], context="ctx"
    )
    assert verdict.score == pytest.approx(0.8)
    assert verdict.completion is not None
    prompt = grader.calls[0].prompt
    assert "Who founded it?" in prompt and "Context: ctx" in prompt and "Aino Virtanen" in prompt


def test_llm_judge_unparseable_reply_scores_zero() -> None:
    judge = LLMJudge(FakeProvider("grader", responder=lambda r: "looks fine to me"))
    verdict = judge.evaluate(question="q", answer="a", references=["a"])
    assert verdict.score == 0.0 and "unparseable" in verdict.rationale
