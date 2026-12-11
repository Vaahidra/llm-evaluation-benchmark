"""Serialise results to JSON and render a Markdown leaderboard."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_eval_bench import __version__
from llm_eval_bench.runner import BenchmarkResult, Summary


def _clean(value: Any) -> Any:
    """Replace NaN with None so the JSON output is strictly valid."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def to_dict(result: BenchmarkResult, created_at: str | None = None) -> dict[str, Any]:
    estimate = result.estimate
    return _clean(
        {
            "tool": "llm-eval-bench",
            "version": __version__,
            "created_at": created_at or datetime.now(UTC).isoformat(timespec="seconds"),
            "config": asdict(result.config),
            "suites": result.suites,
            "providers": result.providers,
            "judge": result.judge,
            "cost_estimate": {
                "budget": estimate.budget,
                "billable_worst_case": estimate.billable_cost,
                "providers": [asdict(p) for p in estimate.providers],
            },
            "leaderboard": [asdict(s) for s in result.leaderboard()],
            "summaries": [asdict(s) for s in result.summaries],
            "items": [asdict(i) for i in result.items],
        }
    )


def write_json(result: BenchmarkResult, path: str | Path, created_at: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(result, created_at), indent=2) + "\n", encoding="utf-8")
    return path


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def _table(rows: list[Summary], *, ranked: bool, show_judge: bool, show_grounding: bool) -> str:
    headers = ["Model", "EM", "F1"]
    if show_judge:
        headers.append("Judge")
    if show_grounding:
        headers += ["Grounding", "Halluc. rate"]
    headers += ["p50 ms", "p95 ms", "Tokens in/out", "Cost", "Errors"]
    if ranked:
        headers.insert(0, "#")
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for rank, s in enumerate(rows, start=1):
        cells = [f"`{s.provider}`", _fmt(s.exact_match), _fmt(s.f1)]
        if show_judge:
            cells.append(_fmt(s.judge))
        if show_grounding:
            cells += [_fmt(s.grounding), _fmt(s.hallucination_rate)]
        cells += [
            _fmt(s.latency_p50_ms, 1),
            _fmt(s.latency_p95_ms, 1),
            f"{s.input_tokens}/{s.output_tokens}",
            f"{s.cost:.6f}",
            str(s.errors),
        ]
        if ranked:
            cells.insert(0, str(rank))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(result: BenchmarkResult) -> str:
    show_judge = result.judge is not None
    show_grounding = any(s.grounding is not None for s in result.summaries)
    out = [
        "# LLM Evaluation Leaderboard",
        "",
        f"Suites: {', '.join(f'`{s}`' for s in result.suites)} | "
        f"ranked by **{result.config.rank_by}** | "
        f"judge: {f'`{result.judge}`' if result.judge else 'none'} | "
        f"budget: {result.config.budget:.2f}",
        "",
        _table(
            result.leaderboard(), ranked=True, show_judge=show_judge, show_grounding=show_grounding
        ),
        "",
    ]
    for suite in result.suites:
        rows = [s for s in result.summaries if s.suite == suite]
        suite_grounded = any(s.grounding is not None for s in rows)
        out += [
            f"## Suite `{suite}`",
            "",
            _table(rows, ranked=False, show_judge=show_judge, show_grounding=suite_grounded),
            "",
        ]
    out += [
        "Cost uses the prices in your pricing file (per 1M tokens). Latency is provider-reported "
        "when available (simulated for fake models), otherwise wall-clock. Grounding is a "
        "lexical heuristic; see docs/ARCHITECTURE.md for its limitations.",
        "",
    ]
    return "\n".join(out)


def write_markdown(result: BenchmarkResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(result), encoding="utf-8")
    return path
