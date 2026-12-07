## qwen4 (NVFP4) — DGX-Spark

| Metric | Short Prompt | Long Context |
| --- | ---: | ---: |
| Prompt tokens | 33 | 15737 |
| TTFT (s) | 0.57 | 71.24 |
| Prefill (tok/s) | 58.4 | 220.9 |
| Decode (tok/s) | 39.9 | 33.5 |
| Sanity checks | 5/5 | Needle: PASS |

### Sanity Breakdown
- **JSON Schema**: PASS (`{"status":"ok","count":3}`)
- **Code Bug Fix**: PASS (`It raises a `ZeroDivisionError`, since `len(xs)` is 0 and di`)
- **Logic/Math**: PASS (`600`)
- **Korean Format**: PASS (`1. 인터넷 연결이 없어도 동작하므로 데이터와 프롬프트가 외부로 유출되지 않아 보안·개인정보 보호에 유리합니`)
