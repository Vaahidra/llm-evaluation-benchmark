"""Benchmark runner: calls providers on every task and aggregates the results."""

from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from llm_eval_bench.budget import BudgetExceededError, CostEstimate, CostGuard
from llm_eval_bench.concurrency import RateLimiter
from llm_eval_bench.grounding import check_grounding
from llm_eval_bench.judge import Judge
from llm_eval_bench.metrics import exact_match, token_f1
from llm_eval_bench.pricing import PricingTable
from llm_eval_bench.providers.base import ModelProvider, ProviderRequest
from llm_eval_bench.stats import mean, percentile
from llm_eval_bench.tasks import Task, TaskSuite

RANKABLE = ("f1", "exact_match", "judge", "grounding")


@dataclass(frozen=True)
class RunConfig:
    max_tokens: int = 256
    temperature: float = 0.0
    budget: float = 0.0
    grounding_threshold: float = 0.6
    rank_by: str = "f1"
    concurrency: int = 1  # max in-flight calls per provider
    requests_per_second: float | None = None  # per-provider rate limit; None = unlimited

    @property
    def is_concurrent(self) -> bool:
        return self.concurrency > 1 or self.requests_per_second is not None

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        rps = self.requests_per_second
        if rps is not None and not (math.isfinite(rps) and rps > 0):
            raise ValueError("requests_per_second must be a positive, finite number")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.rank_by not in RANKABLE:
            raise ValueError(f"rank_by must be one of {RANKABLE}")


@dataclass
class ItemResult:
    provider: str
    suite: str
    task_id: str
    prediction: str
    references: list[str]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost: float
    exact_match: float
    f1: float
    judge_score: float | None = None
    grounding_score: float | None = None
    hallucinated: bool | None = None
    error: str | None = None


@dataclass
class Summary:
    provider: str
    suite: str  # "all" for the overall row
    n: int
    errors: int
    exact_match: float
    f1: float
    judge: float | None
    grounding: float | None
    hallucination_rate: float | None
    latency_p50_ms: float
    latency_p95_ms: float
    input_tokens: int
    output_tokens: int
    cost: float


@dataclass
class BenchmarkResult:
    config: RunConfig
    suites: list[str]
    providers: list[str]
    items: list[ItemResult]
    estimate: CostEstimate
    judge: str | None = None
    summaries: list[Summary] = field(default_factory=list)

    def leaderboard(self) -> list[Summary]:
        """Overall summaries, best first according to ``config.rank_by``."""
        overall = [s for s in self.summaries if s.suite == "all"]
        key = self.config.rank_by

        def score(s: Summary) -> tuple[float, float, float]:
            value = getattr(s, key)
            primary = -1.0 if value is None or math.isnan(value) else value
            return (primary, s.f1, -s.latency_p50_ms)

        return sorted(overall, key=score, reverse=True)


def _optional_mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def summarise(items: Sequence[ItemResult], provider: str, suite: str) -> Summary:
    ok = [i for i in items if i.error is None]
    latencies = [i.latency_ms for i in ok]
    judged = [i.judge_score for i in ok if i.judge_score is not None]
    grounded = [i for i in ok if i.grounding_score is not None]
    return Summary(
        provider=provider,
        suite=suite,
        n=len(items),
        errors=len(items) - len(ok),
        # Errors count as zero quality: a failing model must not rank above a working one.
        exact_match=round(sum(i.exact_match for i in ok) / len(items), 4) if items else 0.0,
        f1=round(sum(i.f1 for i in ok) / len(items), 4) if items else 0.0,
        judge=_optional_mean(judged),
        grounding=_optional_mean([i.grounding_score for i in grounded]),  # type: ignore[misc]
        hallucination_rate=_optional_mean([float(bool(i.hallucinated)) for i in grounded]),
        latency_p50_ms=round(percentile(latencies, 50), 3) if latencies else math.nan,
        latency_p95_ms=round(percentile(latencies, 95), 3) if latencies else math.nan,
        input_tokens=sum(i.input_tokens for i in items),
        output_tokens=sum(i.output_tokens for i in items),
        cost=round(sum(i.cost for i in items), 8),
    )


@dataclass(frozen=True)
class _Context:
    """Per-run state shared by every item evaluation."""

    config: RunConfig
    guard: CostGuard
    judge: Judge | None
    judge_provider: ModelProvider | None
    clock: Callable[[], float]


def _evaluate(ctx: _Context, provider: ModelProvider, suite: TaskSuite, task: Task) -> ItemResult:
    """Run one task on one provider. Provider errors become an item; budget errors propagate."""
    config, guard, judge, clock = ctx.config, ctx.guard, ctx.judge, ctx.clock
    request = ProviderRequest(
        prompt=suite.render(task),
        system=suite.system,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        metadata={"task_id": task.id, "suite": suite.name},
    )
    started = clock()
    try:
        completion = provider.complete(request)
    except Exception as exc:  # noqa: BLE001 - one failure must not kill the run
        return ItemResult(
            provider=provider.name,
            suite=suite.name,
            task_id=task.id,
            prediction="",
            references=list(task.answers),
            latency_ms=round((clock() - started) * 1000, 3),
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            exact_match=0.0,
            f1=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    measured_ms = (clock() - started) * 1000
    latency = completion.latency_ms if completion.latency_ms is not None else measured_ms
    cost = guard.cost_of(provider, completion.input_tokens, completion.output_tokens)
    guard.charge(provider, cost)

    item = ItemResult(
        provider=provider.name,
        suite=suite.name,
        task_id=task.id,
        prediction=completion.text.strip(),
        references=list(task.answers),
        latency_ms=round(latency, 3),
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost=round(cost, 8),
        exact_match=exact_match(completion.text, task.answers),
        f1=round(token_f1(completion.text, task.answers), 4),
    )
    if task.context:
        grounding = check_grounding(
            completion.text, task.context, threshold=config.grounding_threshold
        )
        item.grounding_score = grounding.score
        item.hallucinated = grounding.hallucinated
    if judge is not None:
        verdict = judge.evaluate(
            question=task.question,
            answer=item.prediction,
            references=task.answers,
            context=task.context,
        )
        item.judge_score = round(verdict.score, 4)
        if ctx.judge_provider is not None and verdict.completion is not None:
            guard.charge(
                ctx.judge_provider,
                guard.cost_of(
                    ctx.judge_provider,
                    verdict.completion.input_tokens,
                    verdict.completion.output_tokens,
                ),
            )
    return item


def _prepare(
    suites: Sequence[TaskSuite],
    providers: Sequence[ModelProvider],
    config: RunConfig | None,
    pricing: PricingTable | None,
    judge: Judge | None,
    clock: Callable[[], float],
) -> tuple[_Context, CostEstimate, list[str]]:
    """Validate inputs and run the pre-flight cost check."""
    if not suites:
        raise ValueError("at least one suite is required")
    if not providers:
        raise ValueError("at least one provider is required")
    names = [p.name for p in providers]
    if len(set(names)) != len(names):
        raise ValueError(f"provider names must be unique, got {names}")

    config = config or RunConfig()
    pricing = pricing or PricingTable.bundled()
    guard = CostGuard(pricing, config.budget)
    judge_provider = getattr(judge, "provider", None) if judge else None
    estimate = guard.estimate(
        providers,
        suites,
        max_tokens=config.max_tokens,
        judge_provider=judge_provider,
        judge_max_tokens=getattr(judge, "max_tokens", 128),
    )
    guard.check(estimate)
    return _Context(config, guard, judge, judge_provider, clock), estimate, names


def _assemble(
    ctx: _Context,
    suites: Sequence[TaskSuite],
    names: list[str],
    items: list[ItemResult],
    estimate: CostEstimate,
) -> BenchmarkResult:
    result = BenchmarkResult(
        config=ctx.config,
        suites=[s.name for s in suites],
        providers=names,
        items=items,
        estimate=estimate,
        judge=ctx.judge.name if ctx.judge else None,
    )
    grouped: dict[tuple[str, str], list[ItemResult]] = defaultdict(list)
    for item in items:
        grouped[(item.provider, item.suite)].append(item)
    for name in names:
        result.summaries.append(summarise([i for i in items if i.provider == name], name, "all"))
        for suite in suites:
            result.summaries.append(summarise(grouped[(name, suite.name)], name, suite.name))
    return result


def run_benchmark(
    suites: Sequence[TaskSuite],
    providers: Sequence[ModelProvider],
    *,
    config: RunConfig | None = None,
    pricing: PricingTable | None = None,
    judge: Judge | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchmarkResult:
    """Run every suite against every provider.

    The cost guard is checked before the first call and after every billable call.
    Provider exceptions are recorded per item and do not stop the run; budget violations do.
    When ``config.concurrency > 1`` or a rate limit is set, the run is delegated to
    :func:`run_benchmark_async` (this function then must not be called from a running event loop).
    """
    if config is not None and config.is_concurrent:
        return asyncio.run(
            run_benchmark_async(
                suites, providers, config=config, pricing=pricing, judge=judge, clock=clock
            )
        )
    ctx, estimate, names = _prepare(suites, providers, config, pricing, judge, clock)
    items = [
        _evaluate(ctx, provider, suite, task)
        for provider in providers
        for suite in suites
        for task in suite.tasks
    ]
    return _assemble(ctx, suites, names, items, estimate)


async def run_benchmark_async(
    suites: Sequence[TaskSuite],
    providers: Sequence[ModelProvider],
    *,
    config: RunConfig | None = None,
    pricing: PricingTable | None = None,
    judge: Judge | None = None,
    clock: Callable[[], float] = time.perf_counter,
    limiter_clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> BenchmarkResult:
    """Concurrent variant of :func:`run_benchmark`.

    Providers stay synchronous: each call runs in a worker thread. Per provider, at most
    ``config.concurrency`` calls are in flight and call starts are spaced by
    ``1 / config.requests_per_second``. Providers run in parallel with each other.
    Items are returned in the same order as the sequential runner, so results are identical
    for deterministic providers. On a budget violation no new call is started and pending
    work is cancelled; calls already in flight (at most ``concurrency`` per provider) finish,
    so the overshoot is bounded.
    """
    ctx, estimate, names = _prepare(suites, providers, config, pricing, judge, clock)
    cfg = ctx.config
    semaphores = {p.name: asyncio.Semaphore(cfg.concurrency) for p in providers}
    limiters = {
        p.name: RateLimiter(cfg.requests_per_second, clock=limiter_clock, sleep=sleep)
        for p in providers
    }
    aborted = asyncio.Event()

    async def one(provider: ModelProvider, suite: TaskSuite, task: Task) -> ItemResult:
        async with semaphores[provider.name]:
            await limiters[provider.name].acquire()
            if aborted.is_set():
                raise asyncio.CancelledError
            try:
                return await asyncio.to_thread(_evaluate, ctx, provider, suite, task)
            except BudgetExceededError:
                aborted.set()
                raise

    tasks = [
        asyncio.ensure_future(one(provider, suite, task))
        for provider in providers
        for suite in suites
        for task in suite.tasks
    ]
    try:
        items = list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return _assemble(ctx, suites, names, items, estimate)
