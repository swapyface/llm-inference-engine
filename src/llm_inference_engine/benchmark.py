"""Reproducible offline baseline benchmark with synthetic tokens and weights."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from . import __version__
from .generation import generate
from .model import ModelConfig, NumpyDecoder, initialize, weight_digest


def run(backend="numpy", device="cpu", prompt_length=16, new_tokens=8, trials=5,
        warmups=2, seed=42, config=None, threads=1):
    config = config or ModelConfig()
    if any(type(v) is not int or v < 1 for v in (prompt_length, new_tokens, trials, threads)):
        raise ValueError("positive prompt, output, trial and thread counts required")
    if type(warmups) is not int or warmups < 0 or prompt_length + new_tokens > config.max_context:
        raise ValueError("invalid warmups or context budget")
    weights = initialize(config, seed)
    if backend == "numpy" and device == "cpu":
        model = NumpyDecoder(config, weights)
    elif backend == "torch":
        import torch
        from .torch_model import TorchDecoder
        torch.set_num_threads(threads)
        model = TorchDecoder(config, weights, device=device)
    else:
        raise ValueError("unsupported backend/device")
    rng = np.random.default_rng(seed+1)
    prompts = rng.integers(0, config.vocab_size, (warmups+trials, prompt_length)).tolist()
    for prompt in prompts[:warmups]:
        generate(model, prompt, new_tokens)
    records = []
    for i, prompt in enumerate(prompts[warmups:]):
        record = asdict(generate(model, prompt, new_tokens))
        records.append({"trial": i, "prompt": prompt, **record})
    latency = [r["elapsed_ms"] for r in records]
    first = [r["ttft_ms"] for r in records]
    per_token = [r["tpot_ms"] for r in records if r["tpot_ms"] is not None]
    def percentiles(values):
        return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)} if values else None
    stable = [{"prompt": r["prompt"], "tokens": r["tokens"]} for r in records]
    return {"schema_version": 1, "version": __version__, "backend": backend, "device": device,
            "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                         "processor": platform.processor() or None},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": version("torch") if backend == "torch" else None},
            "config": asdict(config), "weight_sha256": weight_digest(weights), "seed": seed,
            "prompt_length": prompt_length, "new_tokens": new_tokens, "trials": trials,
            "warmups": warmups, "torch_threads": threads if backend == "torch" else None,
            "workload_sha256": hashlib.sha256(json.dumps([r["prompt"] for r in records]).encode()).hexdigest(),
            "semantic_sha256": hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest(),
            "metrics": {"latency_ms": percentiles(latency), "ttft_ms": percentiles(first),
                        "tpot_ms": percentiles(per_token),
                        "output_tokens_per_second": new_tokens*trials/(sum(latency)/1000),
                        "parameter_bytes": sum(w.nbytes for w in weights.values())},
            "records": records,
            "limitations": "Untrained synthetic float32 decoder, serial requests and no KV cache. Model parameter bytes are not peak runtime memory."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--prompt-length", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = run(args.backend, args.device, args.prompt_length, args.new_tokens,
                     args.trials, args.warmups, args.seed, threads=args.threads)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
