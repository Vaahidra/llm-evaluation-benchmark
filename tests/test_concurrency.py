import asyncio
import threading
import time

import pytest

from llm_eval_bench.budget import BudgetExceededError
from llm_eval_bench.concurrency import RateLimiter
from llm_eval_bench.providers import FakeProvider, ProviderRequest
from llm_eval_bench.runner import RunConfig, run_benchmark, run_benchmark_async
from llm_eval_bench.tasks import load_bundled_suite

from .conftest import StubBillableProvider


class FakeClock:
    """Virtual time: sleeping advances the clock and records the requested delays."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


def test_rate_limiter_spaces_calls_without_bursts() -> None:
    clock = FakeClock()
    limiter = RateLimiter(4.0, clock=clock, sleep=clock.sleep)

    async def go() -> list[float]:
        stamps = []
        for _ in range(4):
            await limiter.acquire()
            stamps.append(clock.now)
        return stamps

    stamps = asyncio.run(go())
    assert stamps == pytest.approx([100.0, 100.25, 100.5, 100.75])


def test_rate_limiter_concurrent_waiters_get_distinct_slots() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2.0, clock=clock, sleep=clock.sleep)

    async def go() -> None:
        await asyncio.gather(*(limiter.acquire() for _ in range(3)))

    asyncio.run(go())
    # 3 waiters at 2 req/s: slots at +0, +0.5, +1.0 (virtual sleeps advance the shared clock)
    assert sum(clock.sleeps) == pytest.approx(1.0)
    assert clock.now == pytest.approx(101.0)


def test_rate_limiter_none_is_unlimited_and_validates() -> None:
    clock = FakeClock()
    limiter = RateLimiter(None, clock=clock, sleep=clock.sleep)

    async def go() -> None:
        await asyncio.gather(*(limiter.acquire() for _ in range(5)))

    asyncio.run(go())
    assert clock.sleeps == []
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            RateLimiter(bad)


def test_run_config_validates_concurrency_settings() -> None:
    with pytest.raises(ValueError, match="concurrency"):
        RunConfig(concurrency=0)
    with pytest.raises(ValueError, match="requests_per_second"):
        RunConfig(requests_per_second=0)
    assert not RunConfig().is_concurrent
    assert RunConfig(concurrency=2).is_concurrent
    assert RunConfig(requests_per_second=5).is_concurrent


def _bundled():
    return [load_bundled_suite("qa-basic"), load_bundled_suite("grounded-qa")]


def _fakes(suites):
    key = FakeProvider.answer_key(suites)
    return [FakeProvider.from_preset(p, answers=key) for p in ("fast", "oracle", "balanced")]


def test_async_results_match_sequential_run_in_order() -> None:
    suites = _bundled()
    sequential = run_benchmark(suites, _fakes(suites))
    concurrent = run_benchmark(suites, _fakes(suites), config=RunConfig(concurrency=8))
    assert [(i.provider, i.suite, i.task_id) for i in concurrent.items] == [
        (i.provider, i.suite, i.task_id) for i in sequential.items
    ]
    assert concurrent.items == sequential.items
    assert concurrent.summaries == sequential.summaries


def test_concurrency_is_bounded_per_provider(tiny_suite) -> None:
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow(request: ProviderRequest) -> str:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.03)
        with lock:
            state["now"] -= 1
        return "Paris"

    suite = load_bundled_suite("qa-basic")
    provider = FakeProvider("slow", responder=slow)
    asyncio.run(run_benchmark_async([suite], [provider], config=RunConfig(concurrency=3)))
    assert 2 <= state["peak"] <= 3


def test_concurrency_actually_overlaps_calls() -> None:
    suite = load_bundled_suite("qa-basic")
    provider = FakeProvider("slow", responder=lambda r: (time.sleep(0.05), "x")[1])
    started = time.perf_counter()
    result = run_benchmark([suite], [provider], config=RunConfig(concurrency=len(suite.tasks)))
    elapsed = time.perf_counter() - started
    assert len(result.items) == len(suite.tasks)
    assert elapsed < 0.05 * len(suite.tasks) / 2  # far below the sequential duration


def test_rate_limit_applies_per_provider_with_virtual_time(tiny_suite) -> None:
    clock = FakeClock()
    providers = [FakeProvider("a", responder=lambda r: "Paris"), FakeProvider("b")]
    result = asyncio.run(
        run_benchmark_async(
            [tiny_suite],
            providers,
            config=RunConfig(concurrency=4, requests_per_second=2.0),
            limiter_clock=clock,
            sleep=clock.sleep,
        )
    )
    assert len(result.items) == 4
    # Two tasks per provider at 2 req/s: one provider-local 0.5 s wait each, never a shared one.
    assert sorted(clock.sleeps) == pytest.approx([0.5, 0.5])


def test_provider_errors_are_isolated_in_concurrent_runs(tiny_suite) -> None:
    def flaky(request: ProviderRequest) -> str:
        if request.metadata["task_id"] == "t2":
            raise TimeoutError("upstream timeout")
        return "Paris"

    result = run_benchmark(
        [tiny_suite], [FakeProvider("flaky", responder=flaky)], config=RunConfig(concurrency=2)
    )
    assert [bool(i.error) for i in result.items] == [False, True]
    assert result.items[1].error == "TimeoutError: upstream timeout"


def test_budget_violation_aborts_concurrent_run(paid_pricing) -> None:
    suite = load_bundled_suite("qa-basic")
    paid = StubBillableProvider(tokens=(10_000, 10_000))
    config = RunConfig(max_tokens=4, budget=0.5, concurrency=2)
    with pytest.raises(BudgetExceededError, match="Actual spend"):
        run_benchmark([suite], [paid], pricing=paid_pricing, config=config)
    # Calls in flight may finish, but no new call starts after the abort: bounded overshoot.
    assert len(paid.calls) < len(suite.tasks)
    assert len(paid.calls) <= 1 + config.concurrency


def test_preflight_refusal_happens_before_any_concurrent_call(tiny_suite, paid_pricing) -> None:
    paid = StubBillableProvider()
    with pytest.raises(BudgetExceededError):
        run_benchmark([tiny_suite], [paid], pricing=paid_pricing, config=RunConfig(concurrency=4))
    assert paid.calls == []


def test_concurrent_charges_are_not_lost(paid_pricing) -> None:
    suite = load_bundled_suite("qa-basic")
    paid = StubBillableProvider(tokens=(10, 2))
    result = run_benchmark(
        [suite],
        [paid],
        pricing=paid_pricing,
        config=RunConfig(max_tokens=8, budget=10.0, concurrency=8),
    )
    expected = len(suite.tasks) * (10 * 1000 + 2 * 2000) / 1e6
    assert result.leaderboard()[0].cost == pytest.approx(expected)
