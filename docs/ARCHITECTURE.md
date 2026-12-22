# Architecture

`llm-eval-bench` is a small, dependency-light library (only PyYAML at runtime) organised as a
pipeline: **suites + providers -> cost guard -> runner -> metrics -> aggregation -> reports**.

```mermaid
sequenceDiagram
    participant CLI as CLI / caller
    participant Guard as CostGuard
    participant Runner
    participant Provider as ModelProvider
    participant Judge
    CLI->>Runner: run_benchmark(suites, providers, config, pricing, judge)
    Runner->>Guard: estimate() + check()
    Guard-->>Runner: refuse (BudgetExceededError) or continue
    loop every provider x suite x task
        Runner->>Provider: complete(ProviderRequest)
        Provider-->>Runner: Completion(text, tokens, latency?)
        Runner->>Guard: charge(actual cost)
        Runner->>Runner: EM, F1, grounding
        Runner->>Judge: evaluate() (optional)
        Runner->>Guard: charge(judge cost)
    end
    Runner-->>CLI: BenchmarkResult (items + summaries)
    CLI->>CLI: write results.json and leaderboard.md
```

## Modules

| Module | Responsibility |
|---|---|
| `providers/base.py` | `ModelProvider` protocol, `ProviderRequest`, `Completion`, token estimate |
| `providers/fake.py` | Deterministic simulated models (presets and custom `FakeProfile`) |
| `providers/anthropic.py`, `openai_compat.py`, `ollama.py` | Real adapters; SDKs imported lazily |
| `tasks.py` | YAML suite schema, validation, bundled-suite discovery |
| `metrics.py` | Exact match and token F1 with SQuAD-style normalisation |
| `grounding.py` | Claim-level lexical support check against the context |
| `judge.py` | `Judge` protocol, `ReferenceF1Judge`, `LLMJudge` |
| `pricing.py` | Pricing table from YAML, wildcard lookup, validation |
| `budget.py` | `CostGuard`: worst-case pre-flight estimate and in-flight spend tracking |
| `runner.py` | Sequential and async benchmark loops, error isolation, aggregation and ranking |
| `concurrency.py` | `RateLimiter`: FIFO slot reservation spacing call starts per provider |
| `report.py` | Strict JSON serialisation and Markdown leaderboard |
| `cli.py` | `llm-eval-bench` command (`list-suites`, `run`, `estimate`) |

## Key design decisions

**Protocol, not base class.** Providers and judges are `typing.Protocol`s. Any object with
`name`, `pricing_key`, `billable` and `complete()` works, which keeps adapters tiny and lets
tests use plain stubs.

**Offline by default.** `FakeProvider` decides per task, from a SHA-256 hash of the model name
and task id, whether to answer correctly, fabricate an ungrounded statement or abstain. Its
latency and token counts are simulated, so two runs produce identical results. The test suite
disables sockets with an autouse fixture to prove that nothing reaches the network.

**Lazy SDK imports.** Real adapters import their SDK on the first call, and the provider
factory imports the adapter module only when that kind is requested. The base install stays at
a single runtime dependency, and adapters accept an injected client or transport so their
response parsing is tested without the SDK.

**Latency source.** If a provider reports latency (the fake one does), the runner uses it;
otherwise it measures wall-clock time with an injectable clock. That keeps offline numbers
reproducible while real runs measure what users actually wait for.

**Concurrency without async providers.** `run_benchmark_async` keeps the synchronous
`ModelProvider` protocol and runs each call in a worker thread, bounded by a per-provider
semaphore and spaced by a per-provider `RateLimiter`. Both runners share `_evaluate`, so a
concurrent run yields the same items, in the same order, as a sequential one. `CostGuard.charge`
is lock-protected; after a budget violation no new call starts.

**Errors are data.** A provider exception is recorded on the item (`error` field) and counts
as a zero-quality answer, so a failing model cannot rank above a working one. Latency
percentiles exclude failed calls. Budget violations are the one exception: they stop the run.

## Cost guard

Spending money must be a deliberate choice:

1. Each provider declares `billable`. The fake provider and Ollama are not billable by default.
2. Before any call, `CostGuard.estimate()` computes the worst case: every prompt (system +
   rendered template, at about 4 characters per token) and every answer at `max_tokens`, for
   every task and provider, plus LLM-judge calls when the judge uses a billable provider.
3. `check()` refuses the run if a billable provider has **no price configured** (an unknown
   price cannot be bounded) or if the billable total exceeds the budget. The default budget
   is `0`, so any priced billable provider is refused unless the user raises it explicitly.
4. During the run, `charge()` adds the actual cost from provider-reported token counts and
   raises as soon as the total exceeds the budget. This covers estimate errors, for example a
   tokenizer that counts very differently from the 4-chars heuristic.

The bundled `pricing.yaml` contains only simulated prices for fake models and `0` for Ollama.
Prices for real models are left for the user to fill in from the vendor's pricing page.

## Grounding heuristic

For grounded tasks (tasks with a `context`), the answer is split into sentence-level claims.
For each claim:

- content tokens = lowercase alphanumeric tokens minus English stop-words, with naive plural
  folding;
- **support** = share of content tokens found in the context;
- the claim is **supported** if support >= threshold (default 0.6) **and** every number in the
  claim also appears in the context;
- claims with fewer than two content tokens must be found entirely in the context.

The grounding score is the share of supported claims; an item is flagged as hallucinated if
any claim is unsupported. Abstentions ("I don't know.") count as grounded.

Limitations: paraphrases and synonyms produce false alarms; negation and word order are
ignored, so contradictions built from context words pass; English only. The heuristic is a
fast, explainable screen. The `Judge` protocol is where a stronger checker (LLM or NLI model)
plugs in, and an NLI checker is on the roadmap.

## Metrics and aggregation

- **Exact match / token F1**: maximum over all accepted references after normalisation
  (lowercase, punctuation and English articles removed, whitespace collapsed).
- **Latency p50/p95**: linear interpolation between closest ranks (NumPy's default method),
  implemented without NumPy.
- **Cost**: `(input_tokens * input_price + output_tokens * output_price) / 1e6`.
- **Ranking**: by the configured metric (`f1`, `exact_match`, `judge` or `grounding`), with
  F1 and then lower p50 latency as tie-breakers.

## Extension points

- New provider: implement `complete()` and the three attributes; register a `kind` in
  `providers.create_provider` if it should be available from the CLI.
- New judge: implement `Judge.evaluate()`; set `provider` to a billable provider so its calls
  are budgeted.
- New suite: drop a YAML file anywhere and pass its path with `--suite`, or add it to
  `src/llm_eval_bench/suites/` to bundle it.
