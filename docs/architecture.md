# Baseline architecture and design decisions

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
