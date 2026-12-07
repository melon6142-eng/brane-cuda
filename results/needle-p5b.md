## qwen4 (NVFP4) — DGX-Spark

| Metric | Short Prompt | Long Context |
| --- | ---: | ---: |
| Prompt tokens | 33 | 15737 |
| TTFT (s) | 0.58 | 17.43 |
| Prefill (tok/s) | 56.9 | 903.0 |
| Decode (tok/s) | 42.3 | 33.9 |
| Sanity checks | 5/5 | Needle: PASS |

### Sanity Breakdown
- **JSON Schema**: PASS (`{"status":"ok","count":3}`)
- **Code Bug Fix**: PASS (`It raises a `ZeroDivisionError`, since `len(xs)` is 0 and th`)
- **Logic/Math**: PASS (`600`)
- **Korean Format**: PASS (`1. 인터넷 연결 없이도 동작하므로 데이터가 외부로 유출되지 않아 보안과 프라이버시가 보장됩니다. 2. AP`)
