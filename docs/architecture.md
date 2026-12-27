# Baseline architecture and design decisions

![System overview](architecture.svg)

The single scheduler owner admits queued requests against context and KV budgets, prefills individually, and performs masked ragged decode. Contiguous and paged caches share model-specific semantics; the paged path gathers logical blocks, not a fused GPU kernel. JSON and streaming share the bounded service lifecycle.

The model is a pre-normalized decoder: learned position and token embeddings,
multi-head causal attention, residual projection, GELU feed-forward network,
and final layer normalization and vocabulary projection. No learned biases
are used for projections. Weights are deterministic float32 arrays.

The NumPy and PyTorch implementations share only configuration, deterministic
weight creation and input validation; attention and residual computation are
implemented independently. Unit tests include an analytically known attention
example, prefix invariance, batch isolation, greedy generation, malformed input,
and CPU tensor/logit parity. No tokenizer or pretrained checkpoint is needed.

A reference generation step recomputes all current positions each time. This
intentionally isolates the correctness and cost of the baseline before adding
incremental state. The context cap includes generated tokens.

TTFT is measured from the generation loop start to the first token selection.
TPOT measures the average interval between subsequent token selections and is
undefined for a single output token. Elapsed time includes token selection and
Python overhead. PyTorch's scalar extraction synchronizes the selected token.
The benchmark is a serial, offline workload, not HTTP serving latency.

Weight and workload hashes identify deterministic inputs; the semantic hash
includes generated tokens. Timing and platform metadata are not part of that
hash. Exact tokens can differ in near-tie numerical cases across hardware;
use logit tolerances to investigate parity, not claims of universally bitwise
identical execution.

## Incremental state

Prefill processes the prompt with causal attention and stores each layer's
projected keys and values. Decode embeds the next token at the cache cursor
and attends to the populated prefix plus the new token. Each request owns a
fixed-size, model-specific cache; the cursor advances only after all layers
complete. Failed writes at the uncommitted cursor can be overwritten on retry.

For batch B, layers L, capacity C, hidden width H and float32, the K/V
payload is 2 × B × L × C × H × 4 bytes. Allocation is checked before
creating arrays. This excludes parameters, temporary activations, allocator
overhead and device runtime memory. The cache is not thread-safe.

Prefill still performs quadratic attention in prompt length; a single decode
step attends linearly over the populated context, rather than recomputing
every previous position. The original contiguous cache uses absolute positional embeddings and
has no paging, prefix sharing or eviction. Independent concurrent sessions
must use separate caches.

## Request scheduler

The synchronous scheduler owns a FIFO queue, active sessions, and terminal
results. Submissions validate context and per-request cache cost; queued requests
do not allocate cache. Admission is constrained by active slots and aggregate
reserved KV payload. An expensive request at the head is not bypassed, preventing
starvation at the cost of head-of-line blocking. Each iteration admits at most
the available slot count, prefills admitted requests individually, and performs
one batched decode call for sessions active at the start of the iteration.

Static admission waits for a cohort to drain. Dynamic admission also waits for
the batch to fill or a bounded logical collection window to elapse. Continuous
admission fills available slots every iteration; completed and cancelled sessions
release their cache immediately. Cancellation is cooperative between iterations.
Backend failures terminate affected requests and release their allocations.
Terminal snapshots are retained until the caller calls forget; callers must
consume results to bound retained metadata. The scheduler is single-owner and
not thread safe.

Ragged decode uses a row-specific absolute position, projects one token per row,
then gathers each layer's populated KV prefix into padded scratch tensors.
A row-specific mask prevents attention to padding. Cached positions advance
only after all layers succeed. This is a correctness-first implementation:
scratch allocation and copies are not counted in persistent KV payload, and
this original contiguous path has no paged allocator. Neither model path has chunked
prefill or a GPU benchmark. The asynchronous HTTP layer is described below.

## Paged cache and prefix ownership

Each layer has a fixed physical pool of K and V pages, each page holding
a fixed number of token slots. A request page table maps logical block
indices to physical IDs; physical addresses need not be adjacent. Attention
gathers the populated prefix in logical order before masking and matrix
multiplication. This is a page-addressed reference implementation, not a
fused paged-attention kernel. Scratch allocation and page gathering can
add significant overhead.

Admission reserves the request's full context budget rounded to whole pages,
minus any reused full blocks. This avoids decode-time allocation failures
or deadlock at the expense of reserving future token slots. Pool exhaustion
defers FIFO admission; a request that can never fit is rejected. Page size
trades internal rounding against table/index overhead. No contiguous range
is necessary, so external fragmentation within the fixed-size pool does not
prevent allocation when enough pages are available.

The prefix index maps exact full token tuples to immutable committed pages.
At least the final prompt token is recomputed to obtain logits. Partial pages
and generated tokens are never indexed. Shared pages are never overwritten:
new writes land in private pages after the shared prefix boundary. An active
reference count and an independent index pin protect each page. Idle indexed
pages can be evicted in least-recently-used order; active pages cannot.
Cache admission is checked before mutating references or evicting. Failed
prefill does not publish or commit uninitialized KV. Completion, cancellation
and failure release active references; clear_idle releases idle index pins.

The pool belongs to one model/device and assumes immutable weights and a
single trusted tenant/domain. Exact token tuples are retained in the index;
use a separate pool for each trust domain and recreate it after any weight
or device change. This is not cross-tenant isolation. No thread safety,
preemption, spill, or secure erasure is provided. Physical memory is reserved
at pool construction; active occupancy, resident occupancy, page rounding and
total allocated payload are separate metrics. Peak process/device memory
also includes temporary tensors, model weights and allocator overhead.

## Wall-clock benchmark boundary

Requests have intended monotonic arrival timestamps. The load driver delivers
due arrivals between scheduler steps, and records delivery delay separately.
The scheduler records intended-arrival-to-admission time, token timestamps and
completion time relative to the intended arrival. A full queue rejects rather
than blocking or shifting the offered load. This avoids closed-loop pacing
that hides overload, but still has no HTTP, network or multi-threaded model
execution. Each trial starts a fresh process and performs a small warmup;
RSS is process high-water, distinct from the persistent KV payload, and timing
excludes process/model/pool setup. Latency percentiles are completed-only;
the completion fraction and SLO goodput disclose rejected requests.

Independent SDPA validation compares identical seeded model mathematics using
the PyTorch library attention primitive. The opt-in regression comparator
requires matching hardware/runtime/configuration, workload and semantic hashes;
timing thresholds are not CI pass criteria on shared runners.

## HTTP serving boundary

```mermaid
flowchart LR
    C[Local client] --> H[FastAPI JSON / SSE]
    H --> V[Body and context validation]
    V --> Q[Bounded live request registry]
    Q <--> S[Single scheduler worker]
    S --> P[Prefill and ragged decode]
    P <--> K[Contiguous or paged KV pool]
    P --> R[Token snapshots]
    R --> H
    H --> C
    S --> M[Counters and latency histograms]
    M --> E[Metrics endpoint]
```

All scheduler accesses are serialized via a condition. Async HTTP handlers
offload blocking operations to threads, and a single background worker owns
iteration scheduling and model execution. The worker releases the lock
between steps, allowing cancellation and admission. Completed snapshots
are removed from the scheduler immediately and retained only while a client
can consume them; terminal records expire after a bounded retention period.
Slow or disconnected readers cannot cause unbounded output buffering: each
request retains at most its validated token budget; live request count and
queue are bounded. JSON and SSE share the same engine and lifecycle.

Timeout, cancellation and shutdown are cooperative between model iterations,
not hard preemption. The process has no authenticated user identities, TLS,
tenant isolation or persistent storage. Prefix reuse is disabled by default
for serving. A deployment must provide authentication, TLS, rate limits,
network isolation and independent pools per trust domain before untrusted use.
The image runs non-root; local clients should publish only loopback.
