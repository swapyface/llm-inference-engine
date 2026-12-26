# Wall-clock load and performance regression experiments

## Protocol

An open-loop generator schedules 24 requests at fixed wall-clock intervals
(30, 150 or 1,000 offered requests/s). The scheduler receives due arrivals
between synchronous iterations; the original intended timestamp is preserved
so scheduling delay is included in TTFT and latency. Requests may overlap
in flight. The queue is bounded at eight pending submissions, active batch
at four, and persistent KV payload at 192 KiB. A full queue rejects a request
rather than delaying its arrival. Three trials per cell, alternating modes.
Each trial uses a fresh spawned process and warms the model on one request;
the measurement starts after model/pool setup. 75% of prompts share a
32-token prefix; remaining prompts have independent prefixes. Greedy
outputs of all completed requests must match the serial cached reference.

Illustrative SLOs: TTFT <= 50 ms and total latency <= 120 ms. These are
experiment thresholds, not production SLAs. Goodput counts only completed
requests meeting both SLOs, divided by total measured time; the offered
SLO fraction also counts rejected requests as failures. Percentiles use
completed requests only. TPOT is the per-request mean time from the first
to last token divided by the number of inter-token intervals. The duration
includes idle pacing and drain time; finite-sample achieved request rate can
be above the nominal interarrival rate at low load.

Reproduce:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 llm-inference-load-bench --output results/load-numpy.json
```

Environment: AMD EPYC 9V74 80-Core Processor, Linux-6.18.64-x86_64-with-glibc2.41; Python 3.12.16, NumPy 2.3.5.

| Offered req/s | Cache mode | Completed / offered | Output tokens/s | TTFT p95 (ms) | Latency p95 (ms) | SLO goodput req/s | Peak RSS (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 30 | contiguous | 72/72 | 405 | 2.94 | 12.31 | 31.2 | 30.1 |
| 30 | paged_prefix | 72/72 | 406 | 2.30 | 9.43 | 31.2 | 30.2 |
| 150 | contiguous | 72/72 | 1993 | 12.80 | 25.81 | 153.3 | 31.1 |
| 150 | paged_prefix | 72/72 | 2011 | 18.15 | 39.60 | 154.7 | 31.1 |
| 1000 | contiguous | 45/72 | 3263 | 37.97 | 48.25 | 251.4 | 31.4 |
| 1000 | paged_prefix | 53/72 | 4384 | 23.77 | 36.83 | 326.3 | 31.4 |

## Observations

- Both modes completed every request at 30 and 150 offered requests/s in this
  run. At 150 requests/s the paged-prefix mode had higher p95 latency.
- At 1,000 offered requests/s, both modes saturated: contiguous rejected
  27/72 and paged-prefix rejected 19/72. Paged-prefix achieved 4,384 output
  tokens/s vs 3,263, but accepted request mix can differ under overload;
  do not interpret this as a matched per-request latency speedup.
- Peak process RSS is the fresh child process high-water mark including
  imports, model, warmup, KV allocation and scratch. It is separately reported
  from peak active KV payload; it is not a serving-only memory delta.
- This is in-process wall-clock load, not a network service, and not a sustained
  production capacity estimate. Arrival delivery is cooperative at iteration
  boundaries; delivery lag is recorded. Timing depends on CPU and runtime load.

[Reference report](../benchmarks/reference/load-numpy.json) retains all
aggregate and per-trial metrics and sampled raw records. The CLI emits full
request traces, token timestamps, queue/delivery delay, rejection, SLO metrics,
pool counters and RSS before/after. All completed outputs matched the oracle.

## Independent numerical reference

With the optional CPU PyTorch dependency, run:

```bash
llm-inference-reference --output results/sdpa-reference.json
```

The oracle uses PyTorch scaled dot-product attention and linear/embedding
primitives rather than the engine attention loop. Eight batched/length logit
cases use atol 3e-6, rtol 1e-4; three greedy prompts compare against each
cached backend. The architecture and seeded weights are identical, so this
is numerical validation against a library primitive, not a comparison to a
downloaded model or production-engine throughput.

## Opt-in performance regression gate

Run both baseline and candidate on matched machine/runtime, workload and
thread settings. Compare reports:

```bash
llm-inference-regression baseline.json candidate.json --output results/regression.json
```

Defaults: throughput drop <=15%, p95 TTFT and latency increase <=25%, and
rejection fraction increase <=5 percentage points. Thresholds are configurable.
Incomparable configuration/environment/hash data or missing completed-only
latency fail closed. Reports with any failed check exit nonzero. Unit tests
exercise passing and deliberately regressed fixtures. CI checks semantics,
accounting and a self-comparison CLI smoke; it does not enforce hardware
timing thresholds on noisy shared runners. No performance guarantees are
implied by thresholds.
