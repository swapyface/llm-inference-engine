# LLM Inference Engine

An experimental decoder-only inference runtime for studying correctness, latency,
throughput, attention state, and scheduling. The baseline implements explicit
causal self-attention, normalization, residual blocks, and greedy generation,
rather than delegating the model loop to a hosted service.

[![Inference CI](https://github.com/swapyface/llm-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/swapyface/llm-inference-engine/actions/workflows/ci.yml)

The engine uses small, randomly initialized float32 weights and
synthetic token IDs. It is not a pretrained language model or production server.
No model downloads or API calls are required.

## Quick start — HTTP service

Python 3.11+; no external model, API key or GPU required.

```bash
python -m pip install '.[serve]'
llm-inference-serve
```

In another terminal:

```bash
curl -s http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_new_tokens":4}'
curl -N http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_new_tokens":4,"stream":true}'
curl -s http://127.0.0.1:8000/metrics
```

Token IDs are synthetic integers, not natural-language prompts. The HTTP
service binds to loopback by default and is for local trusted clients only.
Prefix reuse is disabled by default at the serving boundary.

### CPU container

```bash
docker build -t llm-inference-engine:local .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8000:8000 llm-inference-engine:local
```

See [serving API and operational boundaries](docs/serving.md).

## Reproduce benchmarks

Python 3.11+.

```bash
python -m pip install .
llm-inference-bench --backend numpy --trials 10 --warmups 3 --output results/numpy.json
llm-inference-kv-bench --backend numpy --output results/kv.json
llm-inference-scheduler-bench --backend numpy --output results/scheduler.json
llm-inference-page-bench --backend numpy --output results/page.json
llm-inference-load-bench --backend numpy --output results/load.json
python -m pip install '.[serve,test]'
python -m unittest discover -s tests -v
```

Optional local PyTorch execution (CPU, or MPS/CUDA when available):

```bash
python -m pip install '.[torch]'
llm-inference-bench --backend torch --device cpu --threads 1 --output results/torch.json
```

NumPy serves as an independent numerical reference for the PyTorch decoder.
Both use identical weights, prompts, and greedy decoding. The report records
hashes for weights, inputs and semantic outputs; timing is measured separately.

## Scheduling API

```python
from llm_inference_engine.model import ModelConfig, NumpyDecoder, initialize
from llm_inference_engine.scheduler import Scheduler

config = ModelConfig()
model = NumpyDecoder(config, initialize(config))
scheduler = Scheduler(model, policy="continuous", max_batch=4)
scheduler.submit("a", [1, 2, 3], 8)
scheduler.submit("b", [4, 5], 4)
while scheduler.pending:
    scheduler.step()
print(scheduler.forget("a").tokens)
print(scheduler.forget("b").tokens)
```

Static and dynamic cohort policies provide controlled baselines. Continuous
batching admits new requests into available slots each iteration. FIFO admission,
cancellation, queue and cache limits, and per-request lifecycle metrics are
implemented. Prefill runs individually; ragged decode uses batched projections
and masked attention with independent per-session cache state.

## Paged KV cache

Use a model-scoped pool with fixed physical pages and optional full-block
prefix reuse. The scheduler reserves capacity on admission and releases active
page references on completion, failure or cancellation.

```python
from llm_inference_engine.paged_cache import PagePool

pool = PagePool(model, block_size=8, max_bytes=192 * 1024)
scheduler = Scheduler(model, page_pool=pool, max_cache_bytes=192 * 1024)
scheduler.submit("request", [1, 2, 3], 8)
while scheduler.pending:
    scheduler.step()
print(scheduler.forget("request").tokens)
print(pool.stats())
pool.clear_idle()
```

A logical block table maps each request to physical pages. The reference
attention path gathers those pages in sequence; this is not a fused GPU
paged-attention kernel. Use a separate pool per trust domain, model/device,
and immutable weight set.

## Wall-clock load testing

The open-loop harness schedules overlapping requests at configurable arrival
rates; completed outputs are checked against a serial reference. It records
rejections, queue and delivery delays, TTFT, TPOT, tail latency, throughput,
SLO goodput, KV occupancy and isolated process peak RSS.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 llm-inference-load-bench --rates 30 150 1000 --output results/load.json
llm-inference-regression baseline.json candidate.json
# Optional CPU PyTorch dependency:
llm-inference-reference --output results/sdpa-reference.json
```

The regression CLI compares matched reports and fails on configurable
throughput, latency and rejection changes. Wall-clock timings are not gated
on shared CI runners.

## Selected measured CPU results

| Experiment | Workload | Observation |
|---|---|---|
| KV cache | 96 prompt / 16 output tokens | 8.39x median paired speedup |
| Continuous batching | Staggered logical arrivals | 1.54x serial throughput |
| Paged prefix cache | Shared 32-token prefix | 1.30x contiguous throughput; 18.2% lower peak active KV occupancy |
| Open-loop overload | 1,000 offered requests/s | 53/72 completed vs 45/72 contiguous |

These are separate synthetic CPU experiments with different workloads and
cannot be combined into one end-to-end speedup. The paged pool preallocates
its budget; lower active occupancy is not lower total allocated memory.
Overload acceptance and output mix differ by mode. See raw reference reports
and experiment protocols below.

## Technical design

![LLM inference engine — system overview](docs/architecture.svg)

The single scheduler owner admits queued requests against context and KV budgets, prefills individually, and performs masked ragged decode. Contiguous and paged caches share model-specific semantics; the paged path gathers logical blocks, not a fused GPU kernel. JSON and streaming share the bounded service lifecycle.

```mermaid
flowchart LR
    A[Synthetic token IDs] --> B[Token and position embeddings]
    B --> C[Pre-norm decoder blocks]
    C --> D[Causal attention and MLP]
    D --> E[Final norm and vocabulary logits]
    E --> F[Greedy token selection]
    F --> H[Incremental token decode]
    H --> C
    C <--> I[Bounded per-layer KV cache]
    F --> G[Per-token latency and semantic report]
```

- Explicit causal mask prevents future-token attention.
- Full-context decoding is an intentionally unoptimized reference.
- Cached generation prefills once, then decodes one token at a time.
- Per-session KV allocation is checked against capacity and an optional byte budget.
- Greedy generation has a checked context and output-length budget.
- Benchmarks record warmups, seeds, runtime metadata, TTFT, TPOT, latency
  percentiles, output throughput, and parameter bytes.

See [architecture](docs/architecture.md), [baseline findings](docs/baseline-results.md),
[KV-cache experiment](docs/kv-cache-results.md),
[scheduling experiment](docs/scheduler-results.md),
[paged-cache experiment](docs/page-cache-results.md),
[wall-clock load experiment](docs/load-results.md),
[serving API](docs/serving.md),
and [engineering roadmap](docs/roadmap.md). See also [changelog](CHANGELOG.md).

## Limitations

Current measurements use small-scale, untrained models and in-process logical or wall-clock arrivals. No tokenizer, pretrained checkpoint, distributed execution, quantization, fused GPU kernel, or production security layer is implemented. Parameter and KV payload bytes are not peak runtime memory.
Hardware-specific measurements are not comparable without controlled workloads.

## Benchmark visualization and demonstration

![Measured benchmark chart](docs/benchmark-chart.svg)

Source: [benchmarks/reference/kv-numpy.json](benchmarks/reference/kv-numpy.json). 96 prompt / 16 output tokens; synthetic CPU paired benchmark.

[Watch the short demonstration / benchmark walkthrough](docs/demo.mp4). See [demonstration notes](docs/demo.md) for reproduction and scope.

[Security policy](SECURITY.md) · [Contributing](CONTRIBUTING.md)
