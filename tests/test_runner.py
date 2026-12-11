import itertools

import pytest

from llm_eval_bench.budget import BudgetExceededError
from llm_eval_bench.judge import LLMJudge, ReferenceF1Judge
from llm_eval_bench.pricing import PricingTable
from llm_eval_bench.providers import Completion, FakeProvider, ProviderRequest
from llm_eval_bench.runner import RunConfig, run_benchmark
from llm_eval_bench.tasks import load_bundled_suite

from .conftest import StubBillableProvider


@pytest.fixture
def bundled():
    return [load_bundled_suite("qa-basic"), load_bundled_suite("grounded-qa")]


def _fakes(suites):
    key = FakeProvider.answer_key(suites)
    return [FakeProvider.from_preset(p, answers=key) for p in ("fast", "oracle", "balanced")]


def test_full_offline_run_ranks_oracle_first(bundled) -> None:
    result = run_benchmark(bundled, _fakes(bundled))
    board = result.leaderboard()
    assert board[0].provider == "fake:oracle"
    assert board[0].exact_match == 1.0 and board[0].hallucination_rate == 0.0
    assert [s.f1 for s in board] == sorted((s.f1 for s in board), reverse=True)
    assert len(result.items) == 3 * 18
    # one overall row plus one row per suite, per provider
    assert len(result.summaries) == 3 * 3


def test_run_is_reproducible(bundled) -> None:
    first = run_benchmark(bundled, _fakes(bundled))
    second = run_benchmark(bundled, _fakes(bundled))
    assert first.summaries == second.summaries


def test_latency_percentiles_and_costs(tiny_suite) -> None:
    fake = FakeProvider.from_preset("strong", answers={"t1": "Paris", "t2": "4"})
    result = run_benchmark([tiny_suite], [fake])
    overall = result.leaderboard()[0]
    latencies = sorted(i.latency_ms for i in result.items)
    assert overall.latency_p50_ms == pytest.approx(sum(latencies) / 2, abs=1e-3)
    assert latencies[0] <= overall.latency_p95_ms <= latencies[-1]
    assert overall.input_tokens == sum(i.input_tokens for i in result.items)
    expected = (
        PricingTable.bundled()
        .lookup("fake/strong")
        .cost(overall.input_tokens, overall.output_tokens)
    )
    assert overall.cost == pytest.approx(expected)


def test_wall_clock_latency_used_when_provider_reports_none(tiny_suite) -> None:
    class NoLatency:
        name = "nolat"
        pricing_key = "fake/nolat"
        billable = False

        def complete(self, request: ProviderRequest) -> Completion:
            return Completion("Paris", 1, 1)

    ticks = itertools.count(start=0.0, step=0.25)  # each clock() call advances 250 ms
    result = run_benchmark([tiny_suite], [NoLatency()], clock=lambda: next(ticks))
    assert all(i.latency_ms == pytest.approx(250.0) for i in result.items)


def test_provider_errors_are_recorded_and_penalised(tiny_suite) -> None:
    def flaky(request: ProviderRequest) -> str:
        if request.metadata["task_id"] == "t2":
            raise TimeoutError("upstream timeout")
        return "Paris"

    result = run_benchmark([tiny_suite], [FakeProvider("flaky", responder=flaky)])
    overall = result.leaderboard()[0]
    failed = [i for i in result.items if i.error]
    assert overall.errors == 1 and len(failed) == 1
    assert failed[0].error == "TimeoutError: upstream timeout"
    assert overall.exact_match == 0.5  # the error counts as a miss


def test_grounding_and_hallucination_rate(grounded_suite) -> None:
    good = FakeProvider("good", responder=lambda r: "340 docking stations.")
    liar = FakeProvider("liar", responder=lambda r: "There are 512 stations run by Velo AB.")
    result = run_benchmark([grounded_suite], [good, liar])
    by_name = {s.provider: s for s in result.leaderboard()}
    assert by_name["fake:good"].hallucination_rate == 0.0
    assert by_name["fake:liar"].hallucination_rate == 1.0
    assert by_name["fake:liar"].grounding == 0.0


def test_default_budget_refuses_billable_provider_before_any_call(tiny_suite, paid_pricing) -> None:
    paid = StubBillableProvider()
    with pytest.raises(BudgetExceededError):
        run_benchmark([tiny_suite], [paid], pricing=paid_pricing)
    assert paid.calls == []


def test_inflight_guard_aborts_when_actual_usage_exceeds_estimate(tiny_suite, paid_pricing) -> None:
    # Estimate: 2 calls * 4 output tokens is cheap; actual usage is far larger.
    paid = StubBillableProvider(tokens=(10_000, 10_000))
    config = RunConfig(max_tokens=4, budget=0.05)
    with pytest.raises(BudgetExceededError, match="Actual spend"):
        run_benchmark([tiny_suite], [paid], pricing=paid_pricing, config=config)
    assert len(paid.calls) == 1


def test_billable_run_within_explicit_budget(tiny_suite, paid_pricing) -> None:
    paid = StubBillableProvider(tokens=(10, 2))
    result = run_benchmark(
        [tiny_suite], [paid], pricing=paid_pricing, config=RunConfig(max_tokens=8, budget=1.0)
    )
    assert result.leaderboard()[0].cost == pytest.approx(2 * (10 * 1000 + 2 * 2000) / 1e6)


def test_billable_judge_is_budget_guarded(tiny_suite, paid_pricing) -> None:
    fake = FakeProvider("oracle", responder=lambda r: "Paris")
    judge = LLMJudge(StubBillableProvider(reply="SCORE: 9"))
    with pytest.raises(BudgetExceededError):
        run_benchmark([tiny_suite], [fake], pricing=paid_pricing, judge=judge)
    assert judge.provider.calls == []


def test_judge_scores_are_aggregated(tiny_suite) -> None:
    fake = FakeProvider("oracle", responder=lambda r: "Paris")
    result = run_benchmark([tiny_suite], [fake], judge=ReferenceF1Judge())
    assert result.judge == "reference-f1"
    assert result.leaderboard()[0].judge == 0.5  # Paris right on t1, wrong on t2


def test_input_validation(tiny_suite) -> None:
    fake = FakeProvider()
    with pytest.raises(ValueError):
        run_benchmark([], [fake])
    with pytest.raises(ValueError):
        run_benchmark([tiny_suite], [])
    with pytest.raises(ValueError, match="unique"):
        run_benchmark([tiny_suite], [FakeProvider("a"), FakeProvider("a")])
    with pytest.raises(ValueError):
        RunConfig(rank_by="vibes")
    with pytest.raises(ValueError):
        RunConfig(max_tokens=0)
