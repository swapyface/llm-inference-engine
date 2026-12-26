"""Open-loop wall-clock request replay, overload accounting and isolated RSS."""
import argparse
from dataclasses import asdict
import json
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter, sleep

import numpy as np

from . import __version__
from .generation import generate_cached
from .kv_benchmark import digest
from .model import ModelConfig, NumpyDecoder, initialize, weight_digest
from .paged_cache import PagePool
from .scheduler import Scheduler

MODES = ("contiguous", "paged_prefix")


def model_for(backend, cfg, weights):
    if backend == "numpy":
        return NumpyDecoder(cfg, weights)
    if backend == "torch":
        import torch
        from .torch_model import TorchDecoder
        torch.set_num_threads(1)
        return TorchDecoder(cfg, weights)
    raise ValueError("unknown backend")


def environment(backend):
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    torch_version = None
    if backend == "torch":
        import torch
        torch_version = torch.__version__
    return {"platform": platform.platform(), "cpu": cpu, "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch_version,
            "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count(),
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}


def peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports KiB. Other platforms unverified.
        if platform.system() == "Darwin":
            return int(value)
        if platform.system() == "Linux":
            return int(value)*1024
    except (ImportError, OSError):
        pass
    return None


def make_jobs(cfg, seed, count):
    rng = np.random.default_rng(seed)
    common = rng.integers(0,cfg.vocab_size,32).tolist()
    return [{"request_id":str(i),"prompt": (common if i%4 else rng.integers(0,cfg.vocab_size,32).tolist())
                           +rng.integers(0,cfg.vocab_size,(3,5,7,9)[i%4]).tolist(),
             "new_tokens":(8,16,24,4)[i%4]} for i in range(count)]


def replay(model, jobs, rate, mode, *, max_batch, max_queue, budget_bytes,
           reference, ttft_slo_ms, latency_slo_ms, clock=perf_counter, pause=sleep):
    """Single owner receives due arrivals between steps, preserving intended timestamps.

    Offered arrivals are fixed in wall-clock time even when model execution
    prevents delivery until the next iteration. No waiting for a response
    before scheduling the next arrival (open loop).
    """
    if not isfinite(rate) or rate<=0:
        raise ValueError("positive finite request rate required")
    pool = PagePool(model,block_size=8,max_bytes=budget_bytes) if mode=="paged_prefix" else None
    s = Scheduler(model,max_batch=max_batch,max_queue=max_queue,
                  max_cache_bytes=budget_bytes,page_pool=pool,clock=clock)
    start=clock()
    idx=0
    accepted={}
    records={}
    max_pending=0
    last_due=(len(jobs)-1)/rate
    while idx<len(jobs) or s.pending:
        now=clock()
        while idx<len(jobs) and now>=start+idx/rate:
            j=jobs[idx]
            arrival=start+idx/rate
            rid=j["request_id"]
            delivery_ms=(clock()-arrival)*1000
            try:
                s.submit(rid,j["prompt"],j["new_tokens"],arrival_time=arrival)
                accepted[rid]=delivery_ms
                max_pending=max(max_pending,s.pending)
            except OverflowError:
                records[rid]={"request_id":rid,"status":"rejected","delivery_lag_ms":delivery_ms,
                              "offered_offset_ms":idx/rate*1000,"tokens":[]}
            idx+=1
            now=clock()
        if s.pending:
            for snap in s.step():
                if snap.status in {"completed","failed","cancelled"}:
                    record=asdict(s.forget(snap.request_id))
                    record["delivery_lag_ms"]=accepted.pop(snap.request_id)
                    records[snap.request_id]=record
        elif idx<len(jobs):
            delay=start+idx/rate-clock()
            if delay>0: pause(delay)
    elapsed=clock()-start
    if accepted or s.allocated_bytes:
        raise RuntimeError("unfinished request or cache leak")
    rows=[]
    for i,j in enumerate(jobs):
        record=records[j["request_id"]]
        record["offered_offset_ms"]=i/rate*1000
        if record["status"]=="completed":
            if tuple(record["tokens"])!=tuple(reference[i]):
                raise RuntimeError("load output differs from serial cached reference")
            if record["ttft_ms"] is None or record["latency_ms"] is None:
                raise RuntimeError("missing completion timing")
            token_times=record["token_elapsed_ms"]
            if len(token_times)!=j["new_tokens"]:
                raise RuntimeError("missing token timing")
            record["tpot_ms"]=(token_times[-1]-token_times[0])/(len(token_times)-1) if len(token_times)>1 else None
            record["slo_met"]=record["ttft_ms"]<=ttft_slo_ms and record["latency_ms"]<=latency_slo_ms
        rows.append(record)
    if any(r["status"] not in {"completed","rejected"} for r in rows):
        raise RuntimeError("backend failure during load")
    return {"elapsed_s":elapsed,"offered_window_s":last_due,"max_pending":max_pending,
            "peak_active_kv_bytes":s.peak_cache_bytes,"pool_stats":asdict(pool.stats()) if pool else None,
            "requests":rows}


def _worker(conn, params):
    try:
        model=model_for(params["backend"],ModelConfig(),initialize(ModelConfig(),params["seed"]))
        # Warm kernel/allocator path independently in each fresh process.
        generate_cached(model,params["jobs"][0]["prompt"],params["jobs"][0]["new_tokens"])
        before=peak_rss_bytes()
        result=replay(model,params["jobs"],params["rate"],params["mode"],
                      max_batch=params["max_batch"],max_queue=params["max_queue"],
                      budget_bytes=params["budget_bytes"],reference=params["reference"],
                      ttft_slo_ms=params["ttft_slo_ms"],latency_slo_ms=params["latency_slo_ms"])
        result["process_peak_rss_before_bytes"]=before
        result["process_peak_rss_after_bytes"]=peak_rss_bytes()
        conn.send(("ok",result))
    except Exception as exc:
        conn.send(("error",f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def isolated_replay(params, timeout=120):
    ctx=mp.get_context("spawn")
    recv,send=ctx.Pipe(duplex=False)
    child=ctx.Process(target=_worker,args=(send,params))
    child.start()
    send.close()
    try:
        if not recv.poll(timeout):
            raise RuntimeError("load worker timeout")
        status,value=recv.recv()
        if status!="ok":
            raise RuntimeError(value)
        return value
    finally:
        recv.close()
        child.join(5)
        if child.is_alive():
            child.terminate()
            child.join()


def summarize(rows):
    requests=[r for row in rows for r in row["requests"]]
    done=[r for r in requests if r["status"]=="completed"]
    elapsed=sum(r["elapsed_s"] for r in rows)
    def quantiles(key):
        values=[r[key] for r in done if r.get(key) is not None]
        return {f"p{p}":float(np.percentile(values,p)) for p in (50,95,99)} if values else None
    def optional_max(key):
        values=[r[key] for r in rows if r.get(key) is not None]
        return max(values) if values else None
    return {"offered":len(requests),"completed":len(done),"rejected":len(requests)-len(done),
            "completion_fraction":len(done)/len(requests),
            "requests_per_second":len(done)/elapsed,
            "output_tokens_per_second":sum(len(r["tokens"]) for r in done)/elapsed,
            "slo_goodput_rps":sum(r["slo_met"] for r in done)/elapsed,
            "slo_fraction_offered":sum(r["slo_met"] for r in done)/len(requests),
            "ttft_ms":quantiles("ttft_ms"),"tpot_ms":quantiles("tpot_ms"),
            "latency_ms":quantiles("latency_ms"),"queue_ms":quantiles("queue_ms"),
            "delivery_lag_ms":quantiles("delivery_lag_ms"),
            "max_pending":max(r["max_pending"] for r in rows),
            "peak_active_kv_bytes":max(r["peak_active_kv_bytes"] for r in rows),
            "peak_process_rss_bytes":optional_max("process_peak_rss_after_bytes")}


def run(backend="numpy",rates=(30,150,1000),trials=3,requests=24,max_batch=4,
        max_queue=8,budget_kib=192,seed=42,ttft_slo_ms=50,latency_slo_ms=120):
    if backend not in {"numpy","torch"} or any(type(v) is not int or v<1 for v in
            (trials,requests,max_batch,max_queue,budget_kib)) or not rates or len(set(rates))!=len(rates):
        raise ValueError("invalid configuration")
    # Bound child runtime; CLI offers finite-sized experiments, not unconstrained services.
    if any(not isfinite(r) or r<=0 or (requests-1)/r>60 for r in rates):
        raise ValueError("rates must be positive finite and each arrival window <=60 seconds")
    if any(not isfinite(v) or v<=0 for v in (ttft_slo_ms,latency_slo_ms)):
        raise ValueError("positive finite SLOs required")
    cfg=ModelConfig();weights=initialize(cfg,seed);model=model_for(backend,cfg,weights)
    jobs=make_jobs(cfg,seed+1,requests)
    per_token=2*cfg.layers*cfg.hidden_size*4
    if max(((len(j["prompt"])+j["new_tokens"]-1+7)//8)*8*per_token for j in jobs)>budget_kib*1024:
        raise ValueError("budget cannot fit largest rounded request")
    reference=[generate_cached(model,j["prompt"],j["new_tokens"]).tokens for j in jobs]
    cells=[]
    for rate in rates:
        records={m:[] for m in MODES}
        for trial in range(trials):
            for mode in MODES[trial%2:]+MODES[:trial%2]:
                p=dict(backend=backend,seed=seed,jobs=jobs,reference=reference,rate=rate,mode=mode,
                       max_batch=max_batch,max_queue=max_queue,budget_bytes=budget_kib*1024,
                       ttft_slo_ms=ttft_slo_ms,latency_slo_ms=latency_slo_ms)
                records[mode].append(isolated_replay(p))
        cells.append({"offered_rps":rate,"metrics":{m:summarize(v) for m,v in records.items()},"records":records})
    return {"schema_version":1,"version":__version__,"backend":backend,"device":"cpu",
            "environment":environment(backend),"config":asdict(cfg),"seed":seed,
            "settings":{"rates":list(rates),"trials":trials,"requests":requests,"max_batch":max_batch,
                        "max_queue":max_queue,"budget_kib":budget_kib,"ttft_slo_ms":ttft_slo_ms,
                        "latency_slo_ms":latency_slo_ms},
            "weights_sha256":weight_digest(weights),"workload_sha256":digest(jobs),
            "semantic_sha256":digest(reference),"workload":jobs,"reference_tokens":reference,"cells":cells,
            "limitations":"In-process open-loop arrivals, delivered between iteration boundaries; no network. Completed-only latency; rejected requests count against offered SLO fraction. RSS is fresh child process high-water, including setup and warmup, not KV-only and not portable."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=("numpy","torch"),default="numpy")
    p.add_argument("--rates",type=float,nargs="+",default=[30,150,1000])
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--requests",type=int,default=24)
    p.add_argument("--max-batch",type=int,default=4)
    p.add_argument("--max-queue",type=int,default=8)
    p.add_argument("--budget-kib",type=int,default=192)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--ttft-slo-ms",type=float,default=50)
    p.add_argument("--latency-slo-ms",type=float,default=120)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        r=run(a.backend,a.rates,a.trials,a.requests,a.max_batch,a.max_queue,a.budget_kib,a.seed,
              a.ttft_slo_ms,a.latency_slo_ms)
    except (ValueError,RuntimeError,ImportError) as exc:
        p.error(str(exc))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps({str(c["offered_rps"]):c["metrics"] for c in r["cells"]},indent=2))


if __name__=="__main__":
    main()
