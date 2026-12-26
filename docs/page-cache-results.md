# Paged KV cache: paired CPU experiment

## Protocol

Three cache modes use the same continuous scheduler: contiguous per-request
cache, paged cache without prefix sharing, and paged cache with prefix sharing.
Each workload has 12 requests with 35/37/39/41 prompt tokens and 8/16/24/4 output
tokens. Three requests arrive per logical tick. Shared workload uses a common
32-token prefix; unique workload uses independent prefixes. Batch limit 4,
192 KiB KV budget, page size 8 tokens, five trials and one warmup per mode.
Each replay begins with a fresh pool. Every output is checked against serial
cached generation. Execution order rotates across trials.

Reproduce:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 llm-inference-page-bench --output results/page-numpy.json
```

Environment: Linux-6.18.64-x86_64-with-glibc2.41; Python 3.12.16, NumPy 2.3.5.

| Prefixes | Mode | Output tokens/s | p95 latency (ms) | Peak active KV (KiB) | Peak resident KV (KiB) | Reused prompt tokens | Ticks |
|---|---|---:|---:|---:|---:|---:|---:|
| unique | contiguous | 3690 | 40.57 | 176 | n/a | 0 | 60 |
| unique | paged | 2977 | 50.18 | 184 | 184 | 0 | 60 |
| unique | paged_prefix | 3051 | 48.99 | 184 | 192 | 0 | 60 |
| shared | contiguous | 3369 | 42.04 | 176 | n/a | 0 | 60 |
| shared | paged | 3275 | 46.41 | 184 | 184 | 0 | 60 |
| shared | paged_prefix | 4370 | 32.34 | 144 | 152 | 352 | 48 |

## Findings

- Shared-prefix replay: 11 hits reused 352 of 456 prompt tokens (77.2%) per replay.
  The peak active physical page payload was 144 KiB vs 176 KiB for contiguous
  reservations (18.2% lower); throughput was 1.30x the contiguous path in this run.
- Unique-prefix replay: zero hits, 35 idle-prefix evictions per replay, and
  184 KiB peak active page occupancy vs 176 KiB contiguous. Page rounding and
  gather overhead make the paged implementation slower on this workload.
- Peak internal rounding overhead was 12 KiB for the unique replay and 18 KiB
  for the shared-prefix replay. This is the sum of unused tail slots in active
  reservations at the observed peak, not host allocator fragmentation.

All 360 measured request outputs matched the serial reference. The pool
preallocates 192 KiB in both paged modes; lower active occupancy does NOT
imply lower allocated process memory. Resident payload includes indexed idle
pages. Scratch tensors, index metadata, parameters and allocator overhead are
excluded. The page gather is a reference implementation, not a fused GPU
paged-attention kernel. These are logical-arrival CPU timings, not real-time
serving load tests.

[Reference JSON](../benchmarks/reference/page-numpy.json) retains aggregate
metrics and the first measured replay per mode and pattern. The CLI emits
all measured traces. CI verifies output hashes on both CPU backends.
