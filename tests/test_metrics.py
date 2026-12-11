import math

import pytest

from llm_eval_bench.metrics import exact_match, normalize_answer, token_f1
from llm_eval_bench.stats import mean, percentile


def test_normalize_strips_case_punctuation_and_articles() -> None:
    assert normalize_answer("  The Pacific Ocean! ") == "pacific ocean"


@pytest.mark.parametrize(
    ("prediction", "references", "expected"),
    [
        ("Paris", ["Paris"], 1.0),
        ("paris.", ["Paris"], 1.0),
        ("the Pacific", ["Pacific Ocean", "Pacific"], 1.0),
        ("Lyon", ["Paris"], 0.0),
        ("", ["Paris"], 0.0),
    ],
)
def test_exact_match(prediction: str, references: list[str], expected: float) -> None:
    assert exact_match(prediction, references) == expected


def test_token_f1_partial_overlap() -> None:
    # pred tokens: william shakespeare wrote it (4); ref: william shakespeare (2); overlap 2
    score = token_f1("William Shakespeare wrote it", ["William Shakespeare"])
    assert score == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_token_f1_takes_best_reference_and_handles_empty() -> None:
    assert token_f1("carbon dioxide", ["CO2", "carbon dioxide"]) == 1.0
    assert token_f1("", ["x"]) == 0.0
    assert token_f1("anything", []) == 0.0


def test_percentile_matches_linear_interpolation() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 50) == 25.0
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 40.0
    assert percentile([7.0], 95) == 7.0
    assert math.isnan(percentile([], 50))
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_mean() -> None:
    assert mean([1.0, 2.0, 3.0]) == 2.0
    assert math.isnan(mean([]))
