# Demonstration

Local continuous batching — NumPy scheduler

```text
Submit two synthetic requests; greedy decode 8 tokens each
Observed: request a completed; request b completed
Reference KV cache: 8.39× median paired speedup
```

[MP4 walkthrough](demo.mp4) · [Measured source](../benchmarks/reference/kv-numpy.json). 96 prompt / 16 output tokens; synthetic CPU paired benchmark.

Randomly initialized tiny model, trusted local server; no production/model quality claims.

Silent, edited text walkthrough; not a continuous screen capture. Training walkthroughs use committed reports rather than rerunning PyTorch in the current environment.
