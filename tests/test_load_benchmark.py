import importlib.util
import unittest

from llm_inference_engine.generation import generate_cached
from llm_inference_engine.load_benchmark import make_jobs,replay,summarize
from llm_inference_engine.model import ModelConfig,NumpyDecoder,initialize
from llm_inference_engine.scheduler import Scheduler


class Clock:
    def __init__(self):
        self.now=0.
    def __call__(self):
        self.now+=.001
        return self.now
    def sleep(self,duration):
        self.now+=duration


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.cfg=ModelConfig()
        self.model=NumpyDecoder(self.cfg,initialize(self.cfg))
        self.jobs=make_jobs(self.cfg,43,6)
        self.ref=[generate_cached(self.model,j["prompt"],j["new_tokens"]).tokens for j in self.jobs]

    def test_open_loop_rejection_and_timing(self):
        for mode in ("contiguous","paged_prefix"):
            clock=Clock()
            r=replay(self.model,self.jobs,10000,mode,max_batch=2,max_queue=1,budget_bytes=192*1024,
                     reference=self.ref,ttft_slo_ms=1000,latency_slo_ms=1000,clock=clock,pause=clock.sleep)
            m=summarize([r])
            self.assertEqual(m["offered"],6)
            self.assertGreater(m["rejected"],0)
            self.assertGreater(m["completed"],0)
            self.assertEqual(m["completed"]+m["rejected"],6)
            self.assertGreater(m["ttft_ms"]["p95"],0)
            self.assertLessEqual(m["slo_fraction_offered"],m["completion_fraction"])
            for i,x in enumerate(r["requests"]):
                self.assertAlmostEqual(x["offered_offset_ms"],i/10000*1000)
                if x["status"]=="completed":
                    self.assertEqual(tuple(x["tokens"]),self.ref[i])
                    self.assertGreaterEqual(x["ttft_ms"],x["queue_ms"])
                    self.assertGreaterEqual(x["queue_ms"],x["delivery_lag_ms"])
                    self.assertEqual(x["ttft_ms"],x["token_elapsed_ms"][0])
                    self.assertEqual(sorted(x["token_elapsed_ms"]),list(x["token_elapsed_ms"]))

    def test_low_rate_all_complete(self):
        clock=Clock()
        r=replay(self.model,self.jobs,1,"contiguous",max_batch=2,max_queue=2,budget_bytes=192*1024,
                 reference=self.ref,ttft_slo_ms=1000,latency_slo_ms=1000,clock=clock,pause=clock.sleep)
        m=summarize([r])
        self.assertEqual(m["completed"],6)
        self.assertEqual(m["rejected"],0)
        self.assertGreaterEqual(r["elapsed_s"],r["offered_window_s"])

    def test_scheduler_arrival_time_validation(self):
        clock=Clock()
        s=Scheduler(self.model,clock=clock)
        for bad in (float("nan"),float("inf"),100,True):
            with self.assertRaises(ValueError):
                s.submit("bad",[1],2,arrival_time=bad)
        s.submit("a",[1],2,arrival_time=-1)
        while s.pending:s.step()
        x=s.result("a")
        self.assertGreater(x.ttft_ms,1000)
        self.assertEqual(len(x.token_elapsed_ms),2)
        self.assertGreaterEqual(x.latency_ms,x.token_elapsed_ms[-1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed locally")
    def test_independent_sdpa(self):
        from llm_inference_engine.reference import run
        r=run()
        self.assertEqual(len(r["logit_cases"]),8)
        self.assertEqual(len(r["greedy_cases"]),3)
        self.assertLess(max(r["max_abs_error"].values()),1e-5)
