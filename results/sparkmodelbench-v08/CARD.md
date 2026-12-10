# Qwen4-35B-A3B · SparkModelBench

1x NVIDIA DGX Spark (GB10, 128 GB unified memory) · brane-cuda v0.8 (pure-Rust + sm_121a CUDA, formerly qwen4-rs)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `52c6ad437d40`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 17.80 | 1000 |
| node-idempotency | True | True | 24.60 | 1871 |
| go-worker-pool | True | True | 82.40 | 5233 |
| go-transfer-ledger | True | True | 56.40 | 3245 |
| statement-redact | False | True | 47.10 | 4886 |
| stock-transfer | True | True | 5.30 | 587 |
| payment-recovery | True | True | 5.80 | 621 |
| ticket-routing | True | True | 3.40 | 363 |
| evidence-revisions | True | True | 2.20 | 260 |
| multilingual-evidence | False | True | 2.50 | 314 |
| long-context-retrieval | True | True | 3.90 | 51 |
| security-boundary | False | True | 8.70 | 937 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.33057 | 3.78 | 0 | 11.32 |
| Long 32K doc | 31,466 | 0.61801 | 1.86 | 0 | 8.31 |
| Overall | 55,671 | 0.92783 | 2.53 | 0 | 19.63 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 335.87 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 21.90 |
| 32768 | 38,153 | 6/6 | 43.23 |
| 65536 | 76,233 | 6/6 | 86.66 |
| 131072 | 144,573 | 6/6 | 184.08 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 178.24 | 21.44 | 3802 | 5/5 |
| prose | 105.01 | 10.96 | 1152 | 5/5 |
| structured | 258.19 | 3.07 | 797 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 129.50 | 137.99 | 0.13 |
| 2 | 212.23 | 116.31 | 0.17 |
| 4 | 278.64 | 79.18 | 0.29 |
| 8 | 377.19 | 53.95 | 0.50 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 21.01 | 3.28, 5.59, 7.94, 10.28 | 1.15 | True |
| 1 | 22.12 | 3.27, 5.58, 7.92, 10.27 | 1.15 | True |
| 2 | 20.78 | 3.27, 5.59, 7.94, 10.28 | 1.15 | True |
| 3 | 21.07 | 3.27, 5.58, 7.91, 10.26 | 1.15 | True |

Median measured wall time **21.07 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.42 | 5,751.45 | 0.04 | 183,994.79 | zero cached tokens reported |
| 32768 | 5.83 | 5,615.85 | 0.05 | 622,504.23 | zero cached tokens reported |
| 65536 | 11.92 | 5,497.68 | 0.06 | 1,084,584.20 | zero cached tokens reported |
| 131072 | 25.05 | 5,232.08 | 0.08 | 1,658,572.39 | zero cached tokens reported |
| 262144 | 57.46 | 4,562.11 | 57.46 | 4,562.21 | zero cached tokens reported |
