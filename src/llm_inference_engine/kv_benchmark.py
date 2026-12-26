"""Paired offline experiment of full-context versus cached generation."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np

from . import __version__
from .generation import generate, generate_cached
from .model import ModelConfig, NumpyDecoder, initialize, weight_digest


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run(backend="numpy", device="cpu", lengths=(8, 32, 64, 96), new_tokens=16,
        trials=10, warmups=2, seed=42, threads=1, config=None, max_cache_bytes=None):
    cfg = config or ModelConfig()
    lengths = tuple(lengths)
    if not lengths or len(lengths) != len(set(lengths)) or any(
            type(n) is not int or n < 1 for n in (*lengths, new_tokens, trials, threads)):
        raise ValueError("unique positive prompt lengths and positive budgets required")
    if type(warmups) is not int or warmups < 0 or max(lengths) + new_tokens > cfg.max_context:
        raise ValueError("invalid warmups or context budget")
    required = 2*cfg.layers*cfg.hidden_size*4*(max(lengths)+new_tokens-1)
    if max_cache_bytes is not None and (type(max_cache_bytes) is not int or max_cache_bytes < required):
        raise ValueError("cache budget is below maximum planned trial allocation")
    weights = initialize(cfg, seed)
    if backend == "numpy" and device == "cpu":
        model = NumpyDecoder(cfg, weights)
    elif backend == "torch":
        import torch
        from .torch_model import TorchDecoder
        torch.set_num_threads(threads)
        model = TorchDecoder(cfg, weights, device)
    else:
        raise ValueError("unsupported backend/device")
    rng = np.random.default_rng(seed+1)
    cells, semantic, workload = [], [], []
    for length in lengths:
        prompts = rng.integers(0, cfg.vocab_size, (trials+warmups, length)).tolist()
        records = []
        for i, prompt in enumerate(prompts):
            order = ("uncached", "cached") if i % 2 == 0 else ("cached", "uncached")
            result = {}
            for mode in order:
                result[mode] = asdict(generate(model, prompt, new_tokens) if mode == "uncached" else
                                     generate_cached(model, prompt, new_tokens, max_cache_bytes=max_cache_bytes))
            if result["cached"]["tokens"] != result["uncached"]["tokens"]:
                raise RuntimeError("cached greedy output diverged from full-context reference")
            if i < warmups:
                continue
            row = {"trial": i-warmups, "prompt": prompt, "order": order, **result}
            records.append(row)
            workload.append({"length": length, "trial": i-warmups, "prompt": prompt})
            semantic.append({"length": length, "trial": i-warmups, "tokens": result["cached"]["tokens"]})
        metrics = {}
        for mode in ("uncached", "cached"):
            rows = [r[mode] for r in records]
            def stats(field):
                values = [r[field] for r in rows if r[field] is not None]
                return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95)} if values else None
            metrics[mode] = {"latency_ms": stats("elapsed_ms"), "ttft_ms": stats("ttft_ms"),
                             "tpot_ms": stats("tpot_ms"),
                             "output_tokens_per_second": new_tokens*trials*1000/sum(r["elapsed_ms"] for r in rows)}
        metrics["paired_median_speedup"] = float(np.median(
            [r["uncached"]["elapsed_ms"]/r["cached"]["elapsed_ms"] for r in records]))
        metrics["cache_allocated_bytes"] = records[0]["cached"]["cache_allocated_bytes"]
        metrics["output_matches"] = len(records)
        cells.append({"prompt_length": length, "metrics": metrics, "records": records})
    return {"schema_version": 1, "version": __version__, "backend": backend, "device": device,
            "config": asdict(cfg), "seed": seed, "weights_sha256": weight_digest(weights),
            "workload_sha256": digest(workload), "semantic_sha256": digest(semantic),
            "new_tokens": new_tokens, "trials_per_length": trials, "warmups_per_length": warmups,
            "cache_max_bytes": max_cache_bytes, "execution_order": "alternating by prompt index",
            "platform": platform.platform(), "machine": platform.machine(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": version("torch") if backend == "torch" else None},
            "thread_settings": {"torch_threads": threads if backend == "torch" else None,
                                **{k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
            "cells": cells,
            "limitations": "Synthetic untrained float32 decoder, serial paired trials. Cache bytes count K/V payload only; not peak runtime memory. Timing includes allocation and token selection."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8, 32, 64, 96])
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-cache-bytes", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.backend, args.device, args.lengths, args.new_tokens, args.trials,
                     args.warmups, args.seed, args.threads, max_cache_bytes=args.max_cache_bytes)
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({str(c["prompt_length"]): c["metrics"] for c in report["cells"]}, indent=2))


if __name__ == "__main__":
    main()
