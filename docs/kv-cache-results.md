# KV cache: paired CPU experiment

## Protocol

NumPy float32, synthetic seeded weights and token IDs. Four prompt lengths,
16 output tokens, 2 warmups and 10 measured paired prompts per length.
Execution order alternates between cached and uncached. Both paths must
produce identical greedy tokens for every prompt. Wall time includes cache
allocation and Python token selection. No timing threshold is used in CI.

Reproduce:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 llm-inference-kv-bench --output results/kv-numpy.json
```

## Observed reference run

Environment: Linux-6.18.64-x86_64-with-glibc2.41; Python 3.12.16, NumPy 2.3.5.

| Prompt tokens | Full p50 (ms) | Cached p50 (ms) | Median paired speedup | KV payload (KiB) | Matches |
|---:|---:|---:|---:|---:|---:|
| 8 | 9.48 | 3.38 | 2.71x | 23 | 10/10 |
| 32 | 16.85 | 3.65 | 4.57x | 47 | 10/10 |
| 64 | 35.01 | 5.98 | 5.54x | 79 | 10/10 |
| 96 | 54.04 | 6.64 | 8.39x | 111 | 10/10 |

The speedup is the median of per-prompt latency ratios, not the ratio of
medians. Longer contexts benefit from avoiding repeated projection and
attention over the prefix; cache payload increases with reserved capacity.
This is one small CPU experiment, not a production throughput claim. KV
payload is not peak process or device memory. Results depend on hardware,
threading, model size and workload. The underlying report includes individual
prompts, outputs, measurements, percentiles and hashes:
[reference JSON](../benchmarks/reference/kv-numpy.json).
