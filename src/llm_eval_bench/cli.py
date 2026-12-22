"""Command-line interface: ``llm-eval-bench``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_eval_bench.budget import BudgetExceededError, CostGuard
from llm_eval_bench.judge import Judge, LLMJudge, ReferenceF1Judge
from llm_eval_bench.pricing import PricingError, PricingTable
from llm_eval_bench.providers import FakeProvider, ModelProvider, create_provider
from llm_eval_bench.report import render_markdown, write_json, write_markdown
from llm_eval_bench.runner import RANKABLE, RunConfig, run_benchmark
from llm_eval_bench.tasks import SuiteError, TaskSuite, list_bundled_suites, resolve_suite

DEFAULT_PROVIDERS = ("fake:oracle", "fake:strong", "fake:balanced", "fake:fast")
EXIT_BUDGET = 2


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite",
        action="append",
        help="bundled suite name or path to a suite YAML (repeatable; default: all bundled)",
    )
    parser.add_argument(
        "--provider",
        action="append",
        help="kind:model, e.g. fake:strong, anthropic:<model>, openai:<model>, ollama:<model> "
        f"(repeatable; default: {', '.join(DEFAULT_PROVIDERS)})",
    )
    parser.add_argument("--pricing", type=Path, help="pricing YAML (default: bundled example)")
    parser.add_argument(
        "--budget",
        type=float,
        default=0.0,
        help="maximum spend on billable providers, in the pricing currency (default: 0)",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--judge", default="none", help="none | reference | kind:model")
    parser.add_argument("--base-url", help="base URL for openai-compatible providers")
    parser.add_argument("--ollama-host", help="Ollama host (default http://localhost:11434)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval-bench",
        description="Offline-first LLM evaluation: quality, grounding, latency and cost.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-suites", help="list bundled task suites")

    run = sub.add_parser("run", help="run a benchmark and write JSON + Markdown results")
    _add_common(run)
    run.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    run.add_argument("--rank-by", choices=RANKABLE, default="f1")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="max in-flight calls per provider (default 1: sequential)",
    )
    run.add_argument(
        "--rate-limit",
        type=float,
        default=None,
        metavar="RPS",
        help="max requests per second, applied to each provider (default: unlimited)",
    )

    estimate = sub.add_parser("estimate", help="print the worst-case cost estimate only")
    _add_common(estimate)
    return parser


def _suites(args: argparse.Namespace) -> list[TaskSuite]:
    return [resolve_suite(s) for s in (args.suite or list_bundled_suites())]


def _providers(args: argparse.Namespace, suites: Sequence[TaskSuite]) -> list[ModelProvider]:
    answers = FakeProvider.answer_key(suites)
    return [
        create_provider(spec, answers=answers, base_url=args.base_url, ollama_host=args.ollama_host)
        for spec in (args.provider or DEFAULT_PROVIDERS)
    ]


def _judge(args: argparse.Namespace) -> Judge | None:
    if args.judge == "none":
        return None
    if args.judge == "reference":
        return ReferenceF1Judge()
    return LLMJudge(
        create_provider(args.judge, base_url=args.base_url, ollama_host=args.ollama_host)
    )


def _pricing(args: argparse.Namespace) -> PricingTable:
    return PricingTable.load(args.pricing) if args.pricing else PricingTable.bundled()


def _cmd_estimate(args: argparse.Namespace) -> int:
    suites = _suites(args)
    judge = _judge(args)
    guard = CostGuard(_pricing(args), args.budget)
    estimate = guard.estimate(
        _providers(args, suites),
        suites,
        max_tokens=args.max_tokens,
        judge_provider=getattr(judge, "provider", None),
    )
    print(f"Worst-case estimate (budget {estimate.budget:.4f}):")
    for p in estimate.providers:
        cost = "no price configured" if p.cost is None else f"{p.cost:.6f}"
        kind = "billable" if p.billable else "free/local"
        print(f"  {p.provider:<28} {kind:<10} calls={p.calls:<4} cost={cost}")
    verdict = "WITHIN BUDGET" if estimate.within_budget else "REFUSED"
    print(f"Billable total: {estimate.billable_cost:.6f} -> {verdict}")
    return 0 if estimate.within_budget else EXIT_BUDGET


def _cmd_run(args: argparse.Namespace) -> int:
    suites = _suites(args)
    config = RunConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        budget=args.budget,
        rank_by=args.rank_by,
        concurrency=args.concurrency,
        requests_per_second=args.rate_limit,
    )
    result = run_benchmark(
        suites,
        _providers(args, suites),
        config=config,
        pricing=_pricing(args),
        judge=_judge(args),
    )
    json_path = write_json(result, args.out / "results.json")
    md_path = write_markdown(result, args.out / "leaderboard.md")
    print(render_markdown(result))
    print(f"Wrote {json_path} and {md_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list-suites":
            for name in list_bundled_suites():
                print(name)
            return 0
        if args.command == "estimate":
            return _cmd_estimate(args)
        return _cmd_run(args)
    except BudgetExceededError as exc:
        print(f"Refused by cost guard: {exc}", file=sys.stderr)
        return EXIT_BUDGET
    except (SuiteError, PricingError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
