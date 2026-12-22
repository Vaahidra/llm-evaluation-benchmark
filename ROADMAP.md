# Roadmap

Each task is scoped to roughly one day of work. Priority: P1 (next), P2 (soon), P3 (later).

## Phase 1 - Offline core (done)

- [x] `ModelProvider` protocol and deterministic `FakeProvider` with simulated latency and tokens (P1)
- [x] Anthropic, OpenAI-compatible and Ollama adapters, lazily imported and testable with stubs (P1)
- [x] YAML task-suite schema with validation, plus bundled `qa-basic` and `grounded-qa` suites (P1)
- [x] Exact match, token F1, lexical grounding check and `Judge` protocol (P1)
- [x] User-editable pricing YAML and hard cost guard (pre-flight estimate + in-flight spend) (P1)
- [x] Runner with p50/p95 latency, token and cost accounting, JSON and Markdown leaderboard, CLI (P1)

## Phase 2 - Speed and statistical rigour

- [x] Async runner with bounded concurrency and a per-provider rate limit (P1)
- [ ] On-disk response cache keyed by a hash of provider, model, prompt and parameters (P1)
- [ ] Bootstrap 95% confidence intervals for EM/F1 and latency, shown in the leaderboard (P1)
- [ ] Retries with exponential backoff and timeout/error classification in item results (P2)
- [ ] Pairwise LLM judge (A vs B) with position swapping to reduce order bias (P2)
- [ ] Judge calibration suite: agreement between `LLMJudge` and a small human-labelled set (P2)

## Phase 3 - Richer evaluations and reporting

- [ ] MT-bench style multi-turn suite format and runner support (P2)
- [ ] OpenTelemetry tracing: one span per provider call with tokens, cost and latency (P2)
- [ ] Self-contained HTML report with per-item drill-down and filters (P2)
- [ ] Optional NLI-based grounding checker as a drop-in replacement for the lexical heuristic (P3)
- [ ] `diff` command comparing two result files, usable as a regression gate in CI (P3)
- [ ] Package release on PyPI with trusted publishing from GitHub Actions (P3)
