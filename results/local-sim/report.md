# InferGrid Policy Comparison Benchmark Report

**Workload:** `shared-prefix` | **SLO Targets:** `TTFT <= 250 ms` AND `TPOT <= 35 ms`

## Policy Comparison Summary

| Concurrency | Policy | OK / Total | Error % | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | TPOT p95 (ms) | E2E p99 (ms) | Pred Prefix | SLO Goodput (%) | Goodput (req/s) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | `round-robin` | 72/72 | 0.0% | 243.1 | 397.4 | 402.9 | 406.9 | 14.3 | 730.6 | 0.45 | 43.1% | 4.36 |
| 6 | `least-queue` | 72/72 | 0.0% | 243.7 | 398.0 | 401.6 | 405.1 | 14.4 | 730.9 | 0.43 | 43.1% | 4.37 |
| 6 | `prefix-kv-aware` | 72/72 | 0.0% | 302.4 | 43.2 | 400.7 | 403.1 | 14.9 | 732.8 | 0.77 | 77.8% | 9.80 |
| 12 | `round-robin` | 72/72 | 0.0% | 426.5 | 397.7 | 440.5 | 593.0 | 15.0 | 923.4 | 0.40 | 41.7% | 7.41 |
| 12 | `least-queue` | 72/72 | 0.0% | 467.1 | 397.2 | 412.5 | 419.0 | 15.0 | 758.9 | 0.45 | 47.2% | 9.19 |
| 12 | `prefix-kv-aware` | 72/72 | 0.0% | 468.9 | 48.2 | 680.3 | 903.5 | 17.5 | 1242.0 | 0.68 | 66.7% | 13.02 |
| 18 | `round-robin` | 72/72 | 0.0% | 495.2 | 398.2 | 1045.6 | 1309.9 | 15.9 | 1626.7 | 0.32 | 40.3% | 8.31 |
| 18 | `least-queue` | 72/72 | 0.0% | 498.1 | 400.1 | 978.0 | 1378.3 | 15.8 | 1710.2 | 0.42 | 40.3% | 8.36 |
| 18 | `prefix-kv-aware` | 72/72 | 0.0% | 718.2 | 46.4 | 723.4 | 845.6 | 17.7 | 1218.6 | 0.64 | 75.0% | 22.44 |

## Relative Impact: `prefix-kv-aware` vs. Baselines

_Negative p99 TTFT delta indicates lower tail latency (faster); positive goodput and output tok/s deltas indicate higher useful capacity._

| Concurrency | Baseline | p99 TTFT Delta | SLO Goodput Delta | Goodput RPS Delta | Output tok/s Delta |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 6 | vs `round-robin` | -0.9% | +34.7 pp | +124.7% | +24.4% |
| 6 | vs `least-queue` | -0.5% | +34.7 pp | +124.2% | +24.1% |
| 12 | vs `round-robin` | +52.4% | +25.0 pp | +75.9% | +9.9% |
| 12 | vs `least-queue` | +115.6% | +19.4 pp | +41.7% | +0.4% |
| 18 | vs `round-robin` | -35.4% | +34.7 pp | +170.1% | +45.1% |
| 18 | vs `least-queue` | -38.6% | +34.7 pp | +168.5% | +44.2% |

## Replica Request Distribution

| Concurrency | Policy | Requests per Replica |
| ---: | :--- | :--- |
| 6 | `round-robin` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 24, `127.0.0.1:8003`: 24 |
| 6 | `least-queue` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 24, `127.0.0.1:8003`: 24 |
| 6 | `prefix-kv-aware` | `127.0.0.1:8001`: 21, `127.0.0.1:8002`: 31, `127.0.0.1:8003`: 20 |
| 12 | `round-robin` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 24, `127.0.0.1:8003`: 24 |
| 12 | `least-queue` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 24, `127.0.0.1:8003`: 24 |
| 12 | `prefix-kv-aware` | `127.0.0.1:8001`: 26, `127.0.0.1:8002`: 23, `127.0.0.1:8003`: 23 |
| 18 | `round-robin` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 24, `127.0.0.1:8003`: 24 |
| 18 | `least-queue` | `127.0.0.1:8001`: 24, `127.0.0.1:8002`: 22, `127.0.0.1:8003`: 26 |
| 18 | `prefix-kv-aware` | `127.0.0.1:8001`: 26, `127.0.0.1:8002`: 25, `127.0.0.1:8003`: 21 |
