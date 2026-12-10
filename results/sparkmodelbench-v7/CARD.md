# Qwen4-35B-A3B · SparkModelBench

1x NVIDIA DGX Spark (GB10, 128 GB unified memory) · brane-cuda v0.7 (pure-Rust + sm_121a CUDA, formerly qwen4-rs)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `a90736ba4bec`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.70 | 851 |
| node-idempotency | True | True | 13.10 | 1852 |
| go-worker-pool | True | True | 42.30 | 2163 |
| go-transfer-ledger | True | True | 52.80 | 3857 |
| statement-redact | False | False | 117.70 | 14242 |
| stock-transfer | True | True | 2.90 | 303 |
| payment-recovery | True | True | 7.10 | 845 |
| ticket-routing | True | True | 2.20 | 204 |
| evidence-revisions | True | True | 3.10 | 342 |
| multilingual-evidence | True | True | 2.60 | 280 |
| long-context-retrieval | True | True | 4.90 | 132 |
| security-boundary | False | True | 6.90 | 754 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.32908 | 3.78 | 0 | 10.26 |
| Long 32K doc | 31,466 | 0.61526 | 1.85 | 0 | 8.04 |
| Overall | 55,671 | 0.92562 | 2.52 | 0 | 18.30 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 378.16 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 9.90 |
| 32768 | 38,153 | 6/6 | 49.14 |
| 65536 | 76,233 | 6/6 | 102.50 |
| 131072 | 144,573 | 6/6 | 216.62 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 167.12 | 26.91 | 4478 | 5/5 |
| prose | 102.32 | 11.39 | 1153 | 5/5 |
| structured | 230.59 | 3.49 | 778 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 147.62 | 158.25 | 0.12 |
| 2 | 208.74 | 114.47 | 0.19 |
| 4 | 277.86 | 80.07 | 0.32 |
| 8 | 347.86 | 51.01 | 0.57 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 22.30 | 3.71, 6.46, 9.23, 12.05 | 1.33 | True |
| 1 | 22.74 | 3.70, 6.44, 9.20, 11.99 | 1.34 | True |
| 2 | 22.27 | 3.69, 6.45, 9.21, 11.99 | 1.34 | True |
| 3 | 22.48 | 3.69, 6.44, 9.19, 11.97 | 1.34 | True |

Median measured wall time **22.48 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.59 | 5,147.51 | 0.06 | 129,932.75 | zero cached tokens reported |
| 32768 | 6.62 | 4,948.16 | 0.07 | 437,659.44 | zero cached tokens reported |
| 65536 | 13.78 | 4,756.73 | 0.09 | 762,117.41 | zero cached tokens reported |
| 131072 | 29.72 | 4,410.33 | 0.11 | 1,241,658.93 | zero cached tokens reported |
| 262144 | 71.15 | 3,684.16 | 71.22 | 3,681.01 | zero cached tokens reported |
