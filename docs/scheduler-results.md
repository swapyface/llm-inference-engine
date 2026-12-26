# Scheduling: paired CPU experiment

## Protocol

Four policies replay the same seeded synthetic workload: serial (batch limit 1),
static (fixed cohort), dynamic (bounded cohort collection), and continuous
(admit between decode iterations). Each trial has 16 requests, with mixed prompt
lengths of 8/16/32/48 and generation lengths of 4/24/8/16 tokens. Burst arrivals
are simultaneous at tick 0; staggered arrivals submit two requests every two
logical ticks. A tick is one scheduler iteration, not a unit of wall time.
Five measured trials and one warmup per policy, rotating execution order.
Batch size limit 4, identical weights and a total KV payload limit of 512 KiB.
All outputs are checked against independent serial cached generation.

Reproduce:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 llm-inference-scheduler-bench --output results/scheduler-numpy.json
```

Environment: Linux-6.18.64-x86_64-with-glibc2.41; Python 3.12.16, NumPy 2.3.5.

| Arrivals | Policy | Output tokens/s | TTFT p95 (ms) | Latency p95 (ms) | Completion ticks | Mean decode batch | Peak KV (KiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| burst | serial | 3145 | 62.76 | 66.63 | 208 | 1.00 | 63 |
| burst | static | 4272 | 42.36 | 50.32 | 96 | 2.09 | 152 |
| burst | dynamic | 4147 | 44.50 | 50.98 | 96 | 2.09 | 152 |
| burst | continuous | 4762 | 36.81 | 47.06 | 60 | 3.25 | 180 |
| staggered | serial | 3363 | 52.64 | 54.33 | 208 | 1.00 | 63 |
| staggered | static | 4170 | 39.92 | 44.15 | 112 | 1.79 | 152 |
| staggered | dynamic | 4679 | 28.45 | 36.54 | 98 | 2.09 | 152 |
| staggered | continuous | 5192 | 21.20 | 28.65 | 60 | 3.25 | 204 |

## Findings

- Burst: continuous achieved 1.51x serial throughput, completing in 60 logical ticks versus 208.
- Staggered: continuous achieved 1.54x serial throughput, completing in 60 logical ticks versus 208.

All 640 measured request outputs matched the serial cached reference.
Throughput is total measured output tokens divided by summed wall-clock replay
time. Request TTFT and completion latency include time spent in the local queue.
The arrival process is logical, so wall-clock arrivals differ across policies;
these latency numbers are not comparable to a real-time serving load test.
Continuous batching uses more persistent KV payload than serial; padded
K/V gather buffers and allocator overhead are not counted in the KV payload.
Prefill is still executed per request, and decode gathers padded K/V data each
iteration. Performance depends on context lengths, request mix, device and threading.
No GPU, external model, or network service was used.

[Reference JSON](../benchmarks/reference/scheduler-numpy.json) contains all
aggregate metrics and the first measured replay for each policy and arrival
pattern. The CLI emits the complete per-trial records. CI runs both CPU backends
and verifies semantic hashes, not timing thresholds.
