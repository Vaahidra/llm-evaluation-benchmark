# LLM Evaluation Leaderboard

Suites: `qa-basic`, `grounded-qa` | ranked by **f1** | judge: `reference-f1` | budget: 0.00

| # | Model | EM | F1 | Judge | Grounding | Halluc. rate | p50 ms | p95 ms | Tokens in/out | Cost | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `fake:strong` | 0.944 | 0.944 | 0.944 | 1.000 | 0.000 | 504.5 | 540.5 | 1054/49 | 0.006005 | 0 |
| 2 | `fake:balanced` | 0.833 | 0.833 | 0.833 | 1.000 | 0.000 | 266.5 | 317.3 | 1054/52 | 0.001210 | 0 |
| 3 | `fake:confident` | 0.778 | 0.778 | 0.778 | 0.750 | 0.250 | 230.4 | 292.5 | 1054/95 | 0.000000 | 0 |
| 4 | `fake:fast` | 0.444 | 0.444 | 0.444 | 1.000 | 0.000 | 114.8 | 174.6 | 1054/82 | 0.000260 | 0 |

## Suite `qa-basic`

| Model | EM | F1 | Judge | p50 ms | p95 ms | Tokens in/out | Cost | Errors |
|---|---|---|---|---|---|---|---|---|
| `fake:strong` | 0.900 | 0.900 | 0.900 | 490.5 | 560.0 | 372/36 | 0.002400 | 0 |
| `fake:balanced` | 0.800 | 0.800 | 0.800 | 277.3 | 329.9 | 372/37 | 0.000483 | 0 |
| `fake:fast` | 0.300 | 0.300 | 0.300 | 136.6 | 174.7 | 372/65 | 0.000113 | 0 |
| `fake:confident` | 0.800 | 0.800 | 0.800 | 233.8 | 280.2 | 372/51 | 0.000000 | 0 |

## Suite `grounded-qa`

| Model | EM | F1 | Judge | Grounding | Halluc. rate | p50 ms | p95 ms | Tokens in/out | Cost | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| `fake:strong` | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 514.6 | 531.1 | 682/13 | 0.003605 | 0 |
| `fake:balanced` | 0.875 | 0.875 | 0.875 | 1.000 | 0.000 | 258.4 | 290.1 | 682/15 | 0.000727 | 0 |
| `fake:fast` | 0.625 | 0.625 | 0.625 | 1.000 | 0.000 | 109.9 | 140.2 | 682/17 | 0.000147 | 0 |
| `fake:confident` | 0.750 | 0.750 | 0.750 | 0.750 | 0.250 | 230.4 | 303.5 | 682/44 | 0.000000 | 0 |

Cost uses the prices in your pricing file (per 1M tokens). Latency is provider-reported when available (simulated for fake models), otherwise wall-clock. Grounding is a lexical heuristic; see docs/ARCHITECTURE.md for its limitations.
