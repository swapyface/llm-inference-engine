# Engineering roadmap

- Baseline (v0.1, implemented): explicit causal decoder, NumPy reference, PyTorch parity, greedy
  generation and reproducible serial measurements.
- Incremental decoding (v0.2, implemented): per-layer KV state, prefill/decode boundaries and cached
  versus uncached logit correctness.
- Scheduling (v0.3, implemented): static, dynamic and continuous batching, request bounds,
  cancellation and fairness.
- Memory (v0.4, implemented): block-based allocation, prefix reuse, isolation and eviction under
  a fixed cache budget.
- Benchmarking (v0.5, implemented): controlled workloads, latency distributions, throughput and
  memory accounting; independent comparison against an established reference.
- Serving (v1.0, implemented): streaming interface, metrics, correctness/regression gates,
  installable package and documented experimental findings.

Performance targets are measured rather than assumed. GPU runs, downloaded
pretrained models and production-scale results are outside the initial scope.
