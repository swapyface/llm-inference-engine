"""Compare scheduling policies on identical synthetic, logical-arrival workloads."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import __version__
from .generation import generate_cached
from .kv_benchmark import digest
from .model import ModelConfig, NumpyDecoder, initialize, weight_digest
from .scheduler import Scheduler

POLICIES = ("serial", "static", "dynamic", "continuous")


def workload(cfg, seed, requests, pattern):
    rng = np.random.default_rng(seed)
    # Mix short/long generation lengths and heterogeneous context lengths.
    lengths = (8, 16, 32, 48)
    outputs = (4, 24, 8, 16)
    return [{"request_id": str(i), "arrival_tick": 0 if pattern == "burst" else i//2*2,
             "prompt": rng.integers(0, cfg.vocab_size, lengths[i % 4]).tolist(),
             "new_tokens": outputs[i % 4]} for i in range(requests)]


def replay(model, jobs, policy, max_batch, budget):
    scheduler = Scheduler(model, policy="continuous" if policy == "serial" else policy,
                          max_batch=1 if policy == "serial" else max_batch,
                          max_queue=len(jobs), max_cache_bytes=budget)
    waiting = iter(jobs)
    next_job = next(waiting, None)
    start = perf_counter()
    while next_job is not None or scheduler.pending:
        while next_job is not None and next_job["arrival_tick"] == scheduler.tick:
            scheduler.submit(next_job["request_id"], next_job["prompt"], next_job["new_tokens"])
            next_job = next(waiting, None)
        scheduler.step()
    elapsed = (perf_counter()-start)*1000
    records = [asdict(scheduler.result(j["request_id"])) for j in jobs]
    if any(r["status"] != "completed" for r in records):
        raise RuntimeError("scheduler did not complete replay")
    return {"elapsed_ms": elapsed, "ticks": scheduler.tick,
            "decode_calls": scheduler.decode_calls, "decode_rows": scheduler.decode_rows,
            "max_decode_batch": scheduler.max_decode_batch,
            "peak_cache_bytes": scheduler.peak_cache_bytes, "requests": records}


def run(backend="numpy", trials=5, warmups=1, requests=16, max_batch=4, seed=42):
    if backend not in {"numpy", "torch"}:
        raise ValueError("unsupported backend")
    if any(type(v) is not int or v < 1 for v in (trials, requests, max_batch)):
        raise ValueError("positive trial/request/batch counts required")
    if type(warmups) is not int or warmups < 0:
        raise ValueError("nonnegative warmups required")
    cfg = ModelConfig()
    weights = initialize(cfg, seed)
    if backend == "torch":
        import torch
        from .torch_model import TorchDecoder
        torch.set_num_threads(1)
        model = TorchDecoder(cfg, weights)
    else:
        model = NumpyDecoder(cfg, weights)
    budget = 2*cfg.layers*cfg.hidden_size*4*cfg.max_context*max_batch
    cells, semantics, workloads = [], [], []
    for idx, pattern in enumerate(("burst", "staggered")):
        jobs = workload(cfg, seed+1+idx, requests, pattern)
        workloads.append(jobs)
        reference = [generate_cached(model, j["prompt"], j["new_tokens"]).tokens for j in jobs]
        semantics.append(reference)
        records = {p: [] for p in POLICIES}
        for trial in range(warmups+trials):
            order = POLICIES[trial % len(POLICIES):]+POLICIES[:trial % len(POLICIES)]
            for policy in order:
                result = replay(model, jobs, policy, max_batch, budget)
                if [r["tokens"] for r in result["requests"]] != reference:
                    raise RuntimeError(f"{policy} diverged from serial cached generation")
                if trial >= warmups:
                    records[policy].append(result)
        metrics = {}
        n_tokens = sum(j["new_tokens"] for j in jobs)
        for policy, rows in records.items():
            rr = [r for row in rows for r in row["requests"]]
            ms = lambda key: {f"p{p}": float(np.percentile([r[key] for r in rr], p)) for p in (50,95)}
            metrics[policy] = {"output_tokens_per_second": n_tokens*trials*1000/sum(r["elapsed_ms"] for r in rows),
                               "elapsed_ms_p50": float(np.median([r["elapsed_ms"] for r in rows])),
                               "ttft_ms": ms("ttft_ms"), "latency_ms": ms("latency_ms"),
                               "queue_wait_ticks_p95": float(np.percentile([r["admitted_tick"]-r["arrival_tick"] for r in rr], 95)),
                               "completion_ticks": rows[0]["ticks"],
                               "mean_decode_batch": sum(r["decode_rows"] for r in rows)/max(1,sum(r["decode_calls"] for r in rows)),
                               "peak_cache_bytes": max(r["peak_cache_bytes"] for r in rows),
                               "matched_requests": trials*requests}
        cells.append({"pattern": pattern, "workload": jobs, "metrics": metrics, "records": records})
    return {"schema_version": 1, "version": __version__, "backend": backend, "device": "cpu",
            "seed": seed, "config": asdict(cfg), "trials": trials, "warmups": warmups,
            "requests": requests, "max_batch": max_batch, "max_cache_bytes": budget,
            "weights_sha256": weight_digest(weights), "workload_sha256": digest(workloads),
            "semantic_sha256": digest(semantics),
            "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
            "limitations": "Logical arrivals, not a real-time load generator. Per-request prefill; padded K/V gather and batched decode. Cache payload excludes scratch buffers and allocator overhead.",
            "cells": cells}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("numpy","torch"), default="numpy")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--max-batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        result = run(a.backend, a.trials, a.warmups, a.requests, a.max_batch, a.seed)
    except (ValueError, ImportError) as exc:
        p.error(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
    print(json.dumps({c["pattern"]: c["metrics"] for c in result["cells"]}, indent=2))


if __name__ == "__main__":
    main()
