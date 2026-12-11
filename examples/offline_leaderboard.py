"""Offline demo: benchmark four simulated models and print a leaderboard.

No API key, no network, no cost. Run from the repository root with:

    uv run python examples/offline_leaderboard.py

Outputs go to examples/output/ (results.json and leaderboard.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

from llm_eval_bench import FakeProvider, RunConfig, load_bundled_suite, run_benchmark
from llm_eval_bench.judge import ReferenceF1Judge
from llm_eval_bench.providers import FakeProfile
from llm_eval_bench.report import render_markdown, write_json, write_markdown


def main(out_dir: Path) -> None:
    suites = [load_bundled_suite("qa-basic"), load_bundled_suite("grounded-qa")]
    answers = FakeProvider.answer_key(suites)

    providers = [
        FakeProvider.from_preset("strong", answers=answers),
        FakeProvider.from_preset("balanced", answers=answers),
        FakeProvider.from_preset("fast", answers=answers),
        # A custom profile: accurate-ish but prone to inventing facts when unsure.
        FakeProvider(
            "confident",
            answers=answers,
            profile=FakeProfile(accuracy=0.7, hallucination_rate=1.0, base_latency_ms=180.0),
        ),
    ]

    result = run_benchmark(
        suites,
        providers,
        config=RunConfig(max_tokens=64, budget=0.0, rank_by="f1"),
        judge=ReferenceF1Judge(),
    )

    write_json(result, out_dir / "results.json")
    write_markdown(result, out_dir / "leaderboard.md")
    print(render_markdown(result))
    print(f"Results written to {out_dir}/")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "output"
    main(target)
