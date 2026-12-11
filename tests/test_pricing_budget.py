import math
from pathlib import Path

import pytest

from llm_eval_bench.budget import BudgetExceededError, CostGuard
from llm_eval_bench.pricing import ModelPrice, PricingError, PricingTable
from llm_eval_bench.providers import FakeProvider, create_provider

from .conftest import StubBillableProvider


def test_model_price_cost_per_million_tokens() -> None:
    assert ModelPrice(2.0, 8.0).cost(1_000_000, 500_000) == pytest.approx(6.0)


def test_bundled_pricing_covers_fake_and_ollama_only() -> None:
    table = PricingTable.bundled()
    assert table.lookup("fake/strong") == ModelPrice(5.0, 15.0)
    assert table.lookup("fake/anything") == ModelPrice(0.0, 0.0)
    assert table.lookup("ollama/llama3") == ModelPrice(0.0, 0.0)
    assert table.lookup("anthropic/some-model") is None
    assert table.lookup("openai/some-model") is None


def test_exact_key_wins_over_pattern() -> None:
    table = PricingTable({"x/*": ModelPrice(1, 1), "x/special": ModelPrice(9, 9)})
    assert table.lookup("x/special") == ModelPrice(9, 9)


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"models": []},
        {"models": {"a/b": "cheap"}},
        {"models": {"a/b": {"input_per_mtok": -1, "output_per_mtok": 1}}},
        {"models": {"a/b": {"input_per_mtok": math.inf, "output_per_mtok": 1}}},
        {"models": {"a/b": {"input_per_mtok": "x", "output_per_mtok": 1}}},
    ],
)
def test_invalid_pricing_is_rejected(data) -> None:
    with pytest.raises(PricingError):
        PricingTable.from_dict(data)


def test_pricing_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text(
        "currency: EUR\nmodels:\n  a/b: {input_per_mtok: 1, output_per_mtok: 2}\n", "utf-8"
    )
    table = PricingTable.load(path)
    assert table.currency == "EUR" and table.lookup("a/b") == ModelPrice(1.0, 2.0)


@pytest.mark.parametrize("budget", [-1, math.nan, math.inf])
def test_guard_rejects_invalid_budgets(budget: float) -> None:
    with pytest.raises(ValueError):
        CostGuard(PricingTable.bundled(), budget)


def test_default_budget_refuses_priced_billable_provider(tiny_suite, paid_pricing) -> None:
    guard = CostGuard(paid_pricing)  # default budget = 0
    estimate = guard.estimate([StubBillableProvider()], [tiny_suite], max_tokens=64)
    assert estimate.billable_cost > 0 and not estimate.within_budget
    with pytest.raises(BudgetExceededError, match="exceeds the budget"):
        guard.check(estimate)


def test_unpriced_billable_provider_is_refused_even_with_budget(tiny_suite) -> None:
    guard = CostGuard(PricingTable.bundled(), budget=1_000.0)
    estimate = guard.estimate([create_provider("anthropic:m")], [tiny_suite], max_tokens=64)
    assert estimate.unpriced_billable == ["anthropic:m"]
    with pytest.raises(BudgetExceededError, match="No price configured"):
        guard.check(estimate)


def test_non_billable_providers_never_block(tiny_suite) -> None:
    guard = CostGuard(PricingTable.bundled())
    estimate = guard.estimate(
        [FakeProvider.from_preset("oracle"), create_provider("ollama:llama3")],
        [tiny_suite],
        max_tokens=64,
    )
    assert estimate.within_budget
    guard.check(estimate)


def test_estimate_is_worst_case_and_includes_judge(tiny_suite, paid_pricing) -> None:
    guard = CostGuard(paid_pricing, budget=100.0)
    fake = FakeProvider.from_preset("oracle")
    without = guard.estimate([fake], [tiny_suite], max_tokens=50)
    assert without.providers[0].output_tokens == 2 * 50
    with_judge = guard.estimate(
        [fake], [tiny_suite], max_tokens=50, judge_provider=StubBillableProvider()
    )
    judge_estimate = with_judge.providers[-1]
    assert judge_estimate.billable and judge_estimate.calls == 2
    assert with_judge.billable_cost > without.billable_cost == 0


def test_charge_aborts_once_budget_is_exceeded(paid_pricing) -> None:
    guard = CostGuard(paid_pricing, budget=0.5)
    paid = StubBillableProvider()
    guard.charge(paid, 0.3)
    guard.charge(FakeProvider(), 99.0)  # non-billable: ignored
    assert guard.spent == pytest.approx(0.3)
    with pytest.raises(BudgetExceededError, match="Actual spend"):
        guard.charge(paid, 0.3)
