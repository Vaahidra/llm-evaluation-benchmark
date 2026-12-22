# llm-evaluation-benchmark

[![CI](https://github.com/Vaahidra/llm-evaluation-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaahidra/llm-evaluation-benchmark/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Compare LLMs on quality, grounding, latency and cost, from one YAML suite, with a hard
budget guard so a benchmark never turns into a surprise invoice.**

`llm-eval-bench` runs task suites against any number of model providers and produces a
JSON result file and a Markdown leaderboard. Everything works offline out of the box: a
deterministic `FakeProvider` simulates models with different accuracy, hallucination and
latency profiles, so the whole pipeline (and CI) runs with no API key, no network and no cost.

## Features

- **Pluggable providers** behind a small `ModelProvider` protocol: deterministic
  `FakeProvider`, plus Anthropic, OpenAI-compatible (OpenAI, vLLM, LM Studio, gateways) and
  Ollama adapters. SDKs are optional and imported lazily.
- **YAML task suites** with schema validation. Two bundled suites: `qa-basic` (closed-book
  QA) and `grounded-qa` (reading comprehension over fictional documents).
- **Quality metrics**: exact match and token F1 (SQuAD-style normalisation), plus a `Judge`
  protocol for LLM-as-judge with an offline baseline judge.
- **Hallucination check**: claims in an answer are checked against the context with a
  token-overlap and number-matching heuristic. Its limitations are documented, not hidden.
- **Performance and cost**: latency p50/p95, input/output tokens and cost from a
  user-editable pricing file.
- **Hard cost guard**: real providers are refused unless the worst-case estimated cost fits
  the budget, which defaults to **0**. Actual spend is also tracked during the run, and the
  run stops as soon as it goes over.
- **Reports**: strict JSON (no NaN) for further analysis and a Markdown leaderboard with
  per-suite breakdowns.

## How it works

```mermaid
flowchart LR
    S[YAML suites] --> R[Runner]
    P[Providers<br/>Fake / Anthropic / OpenAI-compatible / Ollama] --> R
    C[pricing.yaml] --> G{Cost guard}
    G -- "estimate > budget" --> X[Refuse run]
    G -- "within budget" --> R
    R -- "each billable call" --> G
    R --> M[Metrics<br/>EM, F1, judge]
    R --> H[Grounding check]
    M --> A[Aggregation<br/>p50/p95, tokens, cost]
    H --> A
    A --> J[results.json]
    A --> L[leaderboard.md]
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is installed by uv if needed.

```bash
git clone https://github.com/Vaahidra/llm-evaluation-benchmark.git
cd llm-evaluation-benchmark
uv sync

# Offline demo: four simulated models, both bundled suites
uv run python examples/offline_leaderboard.py

# Or through the CLI
uv run llm-eval-bench list-suites
uv run llm-eval-bench run --provider fake:strong --provider fake:fast --judge reference
uv run llm-eval-bench estimate --provider fake:oracle
```

Excerpt of the generated leaderboard (full file in
[`examples/sample_leaderboard.md`](examples/sample_leaderboard.md)):

| # | Model | EM | F1 | Judge | Grounding | Halluc. rate | p50 ms | p95 ms | Tokens in/out | Cost | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `fake:strong` | 0.944 | 0.944 | 0.944 | 1.000 | 0.000 | 504.5 | 540.5 | 1054/49 | 0.006005 | 0 |
| 2 | `fake:balanced` | 0.833 | 0.833 | 0.833 | 1.000 | 0.000 | 266.5 | 317.3 | 1054/52 | 0.001210 | 0 |
| 3 | `fake:confident` | 0.778 | 0.778 | 0.778 | 0.750 | 0.250 | 230.4 | 292.5 | 1054/95 | 0.000000 | 0 |
| 4 | `fake:fast` | 0.444 | 0.444 | 0.444 | 1.000 | 0.000 | 114.8 | 174.6 | 1054/82 | 0.000260 | 0 |

The numbers above come from simulated models and simulated prices: they show what the
report looks like, not how any real model performs.

## Benchmarking real models

Real providers are billable, so the cost guard refuses them until you opt in:

1. Copy `src/llm_eval_bench/config/pricing.yaml` and add the exact model you want to test,
   with the prices from the provider's official pricing page. The bundled file deliberately
   contains no real prices.
2. Install the SDK extra (`uv sync --extra anthropic` or `uv sync --extra openai`) and set the
   API key in your environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). Keys are never read
   from files or stored by this tool.
3. Check the worst-case cost, then run with an explicit budget:

```bash
uv run llm-eval-bench estimate --provider anthropic:<model-id> --pricing my-pricing.yaml --budget 0.50
uv run llm-eval-bench run      --provider anthropic:<model-id> --pricing my-pricing.yaml --budget 0.50
```

Speed up real runs with bounded concurrency and a per-provider rate limit:

```bash
uv run llm-eval-bench run --provider ollama:<model> --concurrency 8 --rate-limit 5
```

`--concurrency N` allows at most N in-flight calls per provider; `--rate-limit RPS` spaces call
starts by `1/RPS` seconds for each provider. Providers run in parallel with each other, and the
results are ordered exactly like a sequential run. On a budget violation no new call starts, but
calls already in flight (at most N per provider) finish, so spend can overshoot by that much.

The estimate assumes every answer uses `--max-tokens`, so it is an upper bound. Exit code
`2` means the cost guard refused the run. Local Ollama models are free by default
(`ollama:<model>`, `--ollama-host` to point at another machine).

## Writing a suite

```yaml
name: my-suite
system: Answer using only the context.     # optional
prompt_template: |                          # {question} required, {context} optional
  Context: {context}
  Question: {question}
tasks:
  - id: q1
    context: The Orla network has 340 docking stations.
    question: How many docking stations are there?
    answers: ["340", 340 docking stations]  # any of these counts as correct
```

Run it with `uv run llm-eval-bench run --suite path/to/my-suite.yaml`.

## Limitations

- The grounding check is lexical: it misses paraphrases, ignores negation and only folds
  plurals. Treat it as a cheap screen, and use an LLM judge or an NLI model for real decisions.
- Token counts for the cost estimate use a 4-characters-per-token approximation; actual
  billing uses the counts reported by the provider.
- Calls are sequential unless you pass `--concurrency` / `--rate-limit` (see below). Caching and
  confidence intervals are on the [roadmap](ROADMAP.md).

## Project layout

```
src/llm_eval_bench/
  providers/        protocol, FakeProvider, Anthropic / OpenAI-compatible / Ollama adapters
  suites/           bundled YAML task suites
  config/           example pricing table (user-editable)
  tasks.py          suite schema and loading
  metrics.py        exact match, token F1
  grounding.py      hallucination heuristic
  judge.py          Judge protocol, reference and LLM judges
  pricing.py        pricing table
  budget.py         cost guard
  runner.py         benchmark loops (sequential + async) and aggregation
  concurrency.py    per-provider rate limiter
  report.py         JSON and Markdown output
  cli.py            llm-eval-bench command
tests/              offline test suite (network disabled)
examples/           offline leaderboard demo
docs/               architecture notes
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design decisions.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

## License

[MIT](LICENSE) - Vaahidra
