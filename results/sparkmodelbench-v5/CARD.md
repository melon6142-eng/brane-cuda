# Qwen4-35B-A3B · SparkModelBench

1x NVIDIA DGX Spark (GB10, 128 GB unified memory) · qwen4-rs (local release build + SparkModelBench compat patch)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `a90736ba4bec`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 8.70 | 994 |
| node-idempotency | True | True | 13.00 | 1793 |
| go-worker-pool | False | False | 196.90 | 10307 |
| go-transfer-ledger | True | True | 63.10 | 3983 |
| statement-redact | False | True | 104.80 | 12543 |
| stock-transfer | True | True | 4.00 | 422 |
| payment-recovery | True | True | 7.50 | 914 |
| ticket-routing | True | True | 2.30 | 204 |
| evidence-revisions | True | True | 2.60 | 264 |
| multilingual-evidence | True | True | 3.30 | 387 |
| long-context-retrieval | True | True | 4.70 | 88 |
| security-boundary | False | True | 7.00 | 754 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.32908 | 3.78 | 0 | 10.47 |
| Long 32K doc | 31,466 | 0.61468 | 1.85 | 0 | 8.00 |
| Overall | 55,671 | 0.92529 | 2.52 | 0 | 18.47 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 377.46 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 10.21 |
| 32768 | 38,153 | 6/6 | 49.04 |
| 65536 | 76,233 | 6/6 | 102.03 |
| 131072 | 144,573 | 6/6 | 216.18 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 165.75 | 27.14 | 4478 | 5/5 |
| prose | 101.04 | 11.57 | 1153 | 5/5 |
| structured | 228.84 | 3.51 | 778 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 146.60 | 157.03 | 0.12 |
| 2 | 206.00 | 113.36 | 0.18 |
| 4 | 259.94 | 74.55 | 0.32 |
| 8 | 317.82 | 47.70 | 0.62 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 24.91 | 3.71, 12.36, 16.60, 5.42 | 0.50 | True |
| 1 | 24.60 | 3.67, 12.39, 16.70, 5.47 | 0.50 | True |
| 2 | 24.72 | 3.68, 12.31, 16.56, 5.40 | 0.50 | True |
| 3 | 24.70 | 3.68, 12.32, 16.62, 5.39 | 0.50 | True |

Median measured wall time **24.70 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.61 | 5,090.41 | 0.07 | 109,078.32 | zero cached tokens reported |
| 32768 | 6.63 | 4,939.50 | 0.09 | 374,025.50 | zero cached tokens reported |
| 65536 | 13.79 | 4,753.80 | 0.10 | 672,978.58 | zero cached tokens reported |
| 131072 | 29.67 | 4,417.32 | 29.70 | 4,413.59 | zero cached tokens reported |

Outside the declared context limit including output reserve: 262144.
