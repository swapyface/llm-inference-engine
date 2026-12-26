# Initial NumPy reference baseline

Recorded using a local Linux CPU executor with NumPy 2.3.5
and Python 3.12.16 (x86_64). Ten measured
serial trials, three warmups, 16 prompt tokens and eight generated tokens,
seed 42. The small untrained decoder has 2 layers, 64 hidden dimensions and
4 attention heads. No models or data were downloaded.

| Measured quantity | Value |
|---|---:|
| Median end-to-end latency | 4.707 ms |
| P95 end-to-end latency | 4.789 ms |
| Median TTFT | 0.527 ms |
| Median TPOT | 0.597 ms |
| Aggregate serial output throughput | 1708.2 tokens/s |
| Parameter bytes | 363,008 |

[Raw benchmark report](../benchmarks/reference/numpy-baseline.json) contains
the actual prompts, generated IDs, timings, configuration, platform and
fingerprints. Reproduce with:

    llm-inference-bench --backend numpy --trials 10 --warmups 3 --output results/numpy.json

The results establish a baseline, not a speedup or production-model claim.
Timing varies by hardware, system load, numerical libraries and thread settings.
Ten trials are too few to establish high-percentile behavior rigorously.
Local PyTorch was not installed; CI tests the optional CPU PyTorch implementation
with an independent numerical parity check.
