"""llm-eval-bench: offline-first LLM evaluation benchmark."""

from llm_eval_bench.budget import BudgetExceededError, CostGuard
from llm_eval_bench.providers import Completion, FakeProvider, ModelProvider, ProviderRequest
from llm_eval_bench.runner import BenchmarkResult, RunConfig, run_benchmark
from llm_eval_bench.tasks import (
    Task,
    TaskSuite,
    list_bundled_suites,
    load_bundled_suite,
    load_suite,
)

__version__ = "0.1.0"

__all__ = [
    "BenchmarkResult",
    "BudgetExceededError",
    "Completion",
    "CostGuard",
    "FakeProvider",
    "ModelProvider",
    "ProviderRequest",
    "RunConfig",
    "Task",
    "TaskSuite",
    "__version__",
    "list_bundled_suites",
    "load_bundled_suite",
    "load_suite",
    "run_benchmark",
]
