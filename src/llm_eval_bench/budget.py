"""Hard cost guard.

Two layers protect against accidental spend:

1. **Pre-flight**: before any call, :meth:`CostGuard.check` estimates the worst-case cost
   of the whole run (every prompt at ~4 chars/token, every answer at ``max_tokens``) for
   each *billable* provider, including LLM-judge calls. If the total exceeds the budget,
   or a billable provider has no price configured, the run is refused.
2. **In-flight**: :meth:`CostGuard.charge` accumulates the actual cost reported by each
   billable call and aborts as soon as the budget is exceeded.

The default budget is 0, so real providers are refused unless the user opts in explicitly.
Non-billable providers (the fake model, local Ollama by default) are never blocked.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from llm_eval_bench.pricing import PricingTable
from llm_eval_bench.providers.base import ModelProvider, estimate_tokens
from llm_eval_bench.tasks import TaskSuite

JUDGE_PROMPT_OVERHEAD_TOKENS = 200


class BudgetExceededError(RuntimeError):
    """Raised when a run would exceed, or has exceeded, the configured budget."""


@dataclass(frozen=True)
class ProviderEstimate:
    provider: str
    billable: bool
    calls: int
    input_tokens: int
    output_tokens: int
    cost: float | None  # None = no price configured

    @property
    def priced(self) -> bool:
        return self.cost is not None


@dataclass(frozen=True)
class CostEstimate:
    budget: float
    providers: tuple[ProviderEstimate, ...]

    @property
    def billable_cost(self) -> float:
        return sum(p.cost or 0.0 for p in self.providers if p.billable)

    @property
    def unpriced_billable(self) -> list[str]:
        return [p.provider for p in self.providers if p.billable and not p.priced]

    @property
    def within_budget(self) -> bool:
        return not self.unpriced_billable and self.billable_cost <= self.budget


class CostGuard:
    def __init__(self, pricing: PricingTable, budget: float = 0.0) -> None:
        if not isinstance(budget, int | float) or not math.isfinite(budget) or budget < 0:
            raise ValueError("budget must be a finite, non-negative number")
        self.pricing = pricing
        self.budget = float(budget)
        self.spent = 0.0
        self._lock = threading.Lock()  # charge() is called from worker threads

    def cost_of(self, provider: ModelProvider, input_tokens: int, output_tokens: int) -> float:
        price = self.pricing.lookup(provider.pricing_key)
        return price.cost(input_tokens, output_tokens) if price else 0.0

    def _estimate_one(
        self, provider: ModelProvider, calls: int, input_tokens: int, output_tokens: int
    ) -> ProviderEstimate:
        price = self.pricing.lookup(provider.pricing_key)
        return ProviderEstimate(
            provider=provider.name,
            billable=bool(provider.billable),
            calls=calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=price.cost(input_tokens, output_tokens) if price else None,
        )

    def estimate(
        self,
        providers: Sequence[ModelProvider],
        suites: Sequence[TaskSuite],
        *,
        max_tokens: int,
        judge_provider: ModelProvider | None = None,
        judge_max_tokens: int = 128,
    ) -> CostEstimate:
        calls = 0
        prompt_tokens = 0
        for suite in suites:
            for task in suite.tasks:
                calls += 1
                prompt = suite.render(task)
                if suite.system:
                    prompt = f"{suite.system}\n{prompt}"
                prompt_tokens += estimate_tokens(prompt)
        estimates = [
            self._estimate_one(p, calls, prompt_tokens, calls * max_tokens) for p in providers
        ]
        if judge_provider is not None and providers:
            judge_calls = calls * len(providers)
            judge_input = len(providers) * (
                prompt_tokens + calls * (max_tokens + JUDGE_PROMPT_OVERHEAD_TOKENS)
            )
            estimates.append(
                self._estimate_one(
                    judge_provider, judge_calls, judge_input, judge_calls * judge_max_tokens
                )
            )
        return CostEstimate(budget=self.budget, providers=tuple(estimates))

    def check(self, estimate: CostEstimate) -> None:
        """Refuse the run if the pre-flight estimate is not within budget."""
        if estimate.unpriced_billable:
            raise BudgetExceededError(
                "No price configured for billable provider(s) "
                f"{estimate.unpriced_billable}; add them to your pricing file."
            )
        if estimate.billable_cost > self.budget:
            raise BudgetExceededError(
                f"Estimated worst-case cost {estimate.billable_cost:.4f} exceeds the budget "
                f"{self.budget:.4f}. Raise --budget explicitly if this spend is intended."
            )

    def charge(self, provider: ModelProvider, cost: float) -> None:
        """Record the actual cost of a call; abort once the budget is exceeded."""
        if not provider.billable:
            return
        with self._lock:
            self.spent += cost
            spent = self.spent
        if spent > self.budget:
            raise BudgetExceededError(
                f"Actual spend {spent:.4f} exceeded the budget {self.budget:.4f}; run aborted."
            )
