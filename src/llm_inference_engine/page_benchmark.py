"""Paired contiguous/paged KV replay under equal cache payload budgets."""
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
from .paged_cache import PagePool
from .scheduler import Scheduler

MODES = ("contiguous", "paged", "paged_prefix")


def workload(cfg, seed, count, shared):
    rng = np.random.default_rng(seed)
    common = rng.integers(0, cfg.vocab_size, 32).tolist()
    return [{"request_id": str(i), "arrival_tick": i//3,
             "prompt": (common if shared else rng.integers(0,cfg.vocab_size,32).tolist())
                       +rng.integers(0,cfg.vocab_size, (3,5,7,9)[i%4]).tolist(),
             "new_tokens": (8,16,24,4)[i%4]} for i in range(count)]


def replay(model, jobs, mode, budget, block_size, batch):
    start = perf_counter()
    pool = None if mode == "contiguous" else PagePool(model, block_size=block_size,
                            max_bytes=budget, prefix_cache=mode=="paged_prefix")
    s = Scheduler(model, max_batch=batch, max_queue=len(jobs), max_cache_bytes=budget, page_pool=pool)
    todo = iter(jobs)
    job = next(todo,None)
    while job is not None or s.pending:
        while job is not None and job["arrival_tick"] == s.tick:
            s.submit(job["request_id"],job["prompt"],job["new_tokens"])
            job=next(todo,None)
        s.step()
    elapsed=(perf_counter()-start)*1000
    records=[asdict(s.result(j["request_id"])) for j in jobs]
    if any(r["status"]!="completed" for r in records) or s.allocated_bytes:
        raise RuntimeError("replay failed to finish/clean up")
    stats=asdict(pool.stats()) if pool is not None else None
    if stats and (stats["active_pages"] or stats["active_rounding_bytes"]):
        raise RuntimeError("pool leaked active reservations")
    return {"elapsed_ms":elapsed,"ticks":s.tick,"peak_active_bytes":s.peak_cache_bytes,
            "mean_decode_batch":s.decode_rows/max(1,s.decode_calls),"pool":stats,"requests":records}


def run(backend="numpy", trials=5, warmups=1, requests=12, block_size=8,
        budget_kib=192, max_batch=4, seed=42):
    if backend not in {"numpy","torch"} or any(type(v) is not int or v<1 for v in
            (trials,requests,block_size,budget_kib,max_batch)) or type(warmups) is not int or warmups<0:
        raise ValueError("invalid benchmark options")
    cfg=ModelConfig()
    weights=initialize(cfg,seed)
    if backend=="torch":
        import torch
        from .torch_model import TorchDecoder
        torch.set_num_threads(1)
        model=TorchDecoder(cfg,weights)
    else:
        model=NumpyDecoder(cfg,weights)
    budget=budget_kib*1024
    cells, semantics, workloads=[],[],[]
    for shared in (False,True):
        jobs=workload(cfg,seed+1,requests,shared)
        if max(len(j["prompt"])+j["new_tokens"] for j in jobs)>cfg.max_context:
            raise ValueError("workload exceeds context")
        per_token=2*cfg.layers*cfg.hidden_size*4
        if block_size>cfg.max_context or any(((len(j["prompt"])+j["new_tokens"]-1+block_size-1)//block_size)*block_size*per_token>budget for j in jobs):
            raise ValueError("budget cannot fit a single rounded request")
        reference=[generate_cached(model,j["prompt"],j["new_tokens"]).tokens for j in jobs]
        semantics.append(reference);workloads.append(jobs)
        records={m:[] for m in MODES}
        for t in range(trials+warmups):
            for mode in MODES[t%len(MODES):]+MODES[:t%len(MODES)]:
                r=replay(model,jobs,mode,budget,block_size,max_batch)
                if [x["tokens"] for x in r["requests"]]!=reference:
                    raise RuntimeError("paged replay differs from reference")
                if t>=warmups:records[mode].append(r)
        metrics={}
        for mode,rows in records.items():
            n=sum(j["new_tokens"] for j in jobs)
            pool=rows[0]["pool"]
            metrics[mode]={"output_tokens_per_second":n*trials*1000/sum(r["elapsed_ms"] for r in rows),
                           "p95_latency_ms":float(np.percentile([q["latency_ms"] for r in rows for q in r["requests"]],95)),
                           "completion_ticks":rows[0]["ticks"],"peak_active_bytes":max(r["peak_active_bytes"] for r in rows),
                           "pool_reserved_bytes":pool["allocated_bytes"] if pool else None,
                           "peak_resident_bytes":pool["peak_resident_bytes"] if pool else None,
                           "peak_rounding_bytes":pool["peak_rounding_bytes"] if pool else 0,
                           "idle_prefix_pages":pool["idle_prefix_pages"] if pool else 0,
                           "reused_tokens":pool["reused_tokens"] if pool else 0,
                           "prefix_hits":pool["prefix_hits"] if pool else 0,
                           "evictions":pool["evictions"] if pool else 0,
                           "matched_requests":trials*requests}
        cells.append({"pattern":"shared" if shared else "unique","workload":jobs,"metrics":metrics,"records":records})
    return {"schema_version":1,"version":__version__,"backend":backend,"device":"cpu",
            "seed":seed,"trials":trials,"warmups":warmups,"requests":requests,"block_size":block_size,
            "budget_bytes":budget,"max_batch":max_batch,"config":asdict(cfg),
            "weights_sha256":weight_digest(weights),"workload_sha256":digest(workloads),
            "semantic_sha256":digest(semantics),"platform":platform.platform(),
            "python":platform.python_version(),"numpy":np.__version__,
            "threads":{k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
            "limitations":"Fixed reserved pool, active occupancy excludes idle prefix pages and scratch; logical arrivals; reference page gather, not a fused attention kernel.",
            "cells":cells}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=("numpy","torch"),default="numpy")
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--warmups",type=int,default=1)
    p.add_argument("--requests",type=int,default=12)
    p.add_argument("--block-size",type=int,default=8)
    p.add_argument("--budget-kib",type=int,default=192)
    p.add_argument("--max-batch",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        r=run(a.backend,a.trials,a.warmups,a.requests,a.block_size,a.budget_kib,a.max_batch,a.seed)
    except (ValueError,ImportError) as exc:
        p.error(str(exc))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps({c["pattern"]:c["metrics"] for c in r["cells"]},indent=2))


if __name__=="__main__":
    main()
