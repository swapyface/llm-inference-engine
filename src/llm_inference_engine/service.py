"""Bounded single-worker serving engine; scheduler state is never accessed concurrently."""
from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite
from threading import Condition, Thread
from time import monotonic, sleep

from .scheduler import Scheduler, RequestResult
from .paged_cache import PagePool

TERMINAL = {"completed", "cancelled", "failed", "timed_out"}
BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1., 2.5, 5., 10.)


@dataclass
class _Job:
    result: RequestResult
    deadline: float


class _Histogram:
    def __init__(self):
        self.counts = [0]*len(BUCKETS)
        self.count = 0
        self.total = 0.

    def observe(self, value):
        self.count += 1
        self.total += value
        for i,b in enumerate(BUCKETS):
            self.counts[i] += value <= b

    def render(self, name):
        lines = [f"# TYPE {name} histogram"]
        lines.extend(f'{name}_bucket{{le="{b:g}"}} {n}' for b,n in zip(BUCKETS,self.counts))
        lines.extend([f'{name}_bucket{{le="+Inf"}} {self.count}',
                      f"{name}_sum {self.total:.9g}", f"{name}_count {self.count}"])
        return lines


class Engine:
    """Single-owner scheduler worker; bounded retained response state.

    The condition serializes scheduler operations. HTTP callers must offload
    potentially blocking operations to threads, never block their event loop.
    """
    def __init__(self, model, *, max_batch=4, max_queue=16, budget_bytes=512*1024,
                 cache_mode="paged", timeout_s=15.0, retention_s=5.0):
        if cache_mode not in {"contiguous","paged","paged_prefix"}:
            raise ValueError("invalid cache mode")
        if not isfinite(timeout_s) or timeout_s<=0 or not isfinite(retention_s) or retention_s<=0:
            raise ValueError("positive finite timeout required")
        self.model=model
        self.pool=None if cache_mode=="contiguous" else PagePool(
            model,block_size=8,max_bytes=budget_bytes,prefix_cache=cache_mode=="paged_prefix")
        self.scheduler=Scheduler(model,max_batch=max_batch,max_queue=max_queue,
                                 max_cache_bytes=budget_bytes,page_pool=self.pool,clock=monotonic)
        self.max_live=max_batch+max_queue
        self.timeout_s=timeout_s
        self.retention_s=retention_s
        self.cache_mode=cache_mode
        self._condition=Condition()
        self._jobs={}
        self._closed=False
        self._fatal=False
        self._counters=Counter()
        self._ttft=_Histogram()
        self._latency=_Histogram()
        self._worker=Thread(target=self._loop,name="inference-worker",daemon=True)
        self._worker.start()

    def _ready_locked(self):
        return not self._closed and not self._fatal and self._worker.is_alive()

    def ready(self):
        with self._condition:
            return self._ready_locked()

    def submit(self, request_id, prompt, max_new_tokens):
        with self._condition:
            if not self._ready_locked():
                raise RuntimeError("engine unavailable")
            if len(self._jobs)>=self.max_live:
                self._counters["rejected"]+=1
                raise OverflowError("live request limit reached")
            try:
                result=self.scheduler.submit(request_id,prompt,max_new_tokens)
            except OverflowError:
                self._counters["rejected"]+=1
                raise
            self._jobs[request_id]=_Job(result,monotonic()+self.timeout_s)
            self._counters["submitted"]+=1
            self._condition.notify_all()
            return result

    def _record(self, result):
        job=self._jobs[result.request_id]
        self._counters["output_tokens"]+=len(result.tokens)-len(job.result.tokens)
        job.result=result
        if result.status in TERMINAL:
            self._counters[result.status]+=1
            if result.status=="completed":
                self._ttft.observe(result.ttft_ms/1000)
                self._latency.observe(result.latency_ms/1000)

    def _cancel_locked(self, rid, status="cancelled"):
        job=self._jobs.get(rid)
        if job is None or job.result.status in TERMINAL:
            return False
        self.scheduler.cancel(rid)
        result=self.scheduler.forget(rid)
        self._record(replace(result,status=status))
        self._condition.notify_all()
        return True

    def cancel(self,rid):
        with self._condition:
            if rid not in self._jobs:
                raise KeyError(rid)
            return self._cancel_locked(rid)

    def release(self,rid):
        """Release retained response state; cancel work if still pending."""
        with self._condition:
            self._cancel_locked(rid)
            self._jobs.pop(rid,None)
            self._condition.notify_all()

    def wait_update(self,rid,cursor,timeout=.1):
        with self._condition:
            def changed():
                job=self._jobs.get(rid)
                return job is None or len(job.result.tokens)>cursor or job.result.status in TERMINAL
            self._condition.wait_for(changed,timeout)
            job=self._jobs.get(rid)
            return job.result if job is not None else None

    def _loop(self):
        while True:
            with self._condition:
                if not self.scheduler.pending and not self._closed:
                    self._condition.wait(timeout=.1 if self._jobs else None)
                if self._closed:
                    return
                try:
                    for rid,job in list(self._jobs.items()):
                        if job.result.status not in TERMINAL and monotonic()>=job.deadline:
                            self._cancel_locked(rid,"timed_out")
                        elif job.result.status in TERMINAL and monotonic()>=job.deadline+self.retention_s:
                            self._jobs.pop(rid,None)
                            self._condition.notify_all()
                    if self.scheduler.pending:
                        for result in self.scheduler.step():
                            if result.status in TERMINAL:
                                result=self.scheduler.forget(result.request_id)
                            self._record(result)
                        self._condition.notify_all()
                except Exception:
                    # Unexpected scheduler-level failure: stop admitting work,
                    # terminate all remaining requests without exposing internals.
                    self._fatal=True
                    for rid in list(self._jobs):
                        self._cancel_locked(rid,"failed")
                    self._condition.notify_all()
                    return
            # Let waiting handlers acquire the condition between iterations.
            sleep(0)

    def close(self):
        with self._condition:
            if not self._closed:
                self._closed=True
                for rid in list(self._jobs):
                    self._cancel_locked(rid)
                self._condition.notify_all()
        self._worker.join(timeout=5)

    def metrics(self):
        with self._condition:
            lines=[]
            def metric(name,kind,value):
                lines.extend([f"# TYPE {name} {kind}",f"{name} {value}"])
            for key in ("submitted","rejected","completed","cancelled","failed","timed_out","output_tokens"):
                metric(f"inference_{key}_total","counter",self._counters[key])
            metric("inference_live_requests","gauge",len(self._jobs))
            metric("inference_queued_requests","gauge",len(self.scheduler._queued))
            metric("inference_active_requests","gauge",len(self.scheduler._active))
            metric("inference_active_kv_bytes","gauge",self.scheduler.allocated_bytes)
            metric("inference_peak_active_kv_bytes","gauge",self.scheduler.peak_cache_bytes)
            metric("inference_ready","gauge",int(self._ready_locked()))
            if self.pool is not None:
                p=self.pool.stats()
                metric("inference_pool_reserved_bytes","gauge",p.allocated_bytes)
                metric("inference_pool_resident_bytes","gauge",p.resident_bytes)
                metric("inference_prefix_hits_total","counter",p.prefix_hits)
                metric("inference_prefix_reused_tokens_total","counter",p.reused_tokens)
                metric("inference_prefix_evictions_total","counter",p.evictions)
            lines.extend(self._ttft.render("inference_ttft_seconds"))
            lines.extend(self._latency.render("inference_latency_seconds"))
            return "\n".join(lines)+"\n"
