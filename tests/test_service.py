import time
import unittest
from unittest.mock import patch

from llm_inference_engine.generation import generate_cached
from llm_inference_engine.model import ModelConfig,NumpyDecoder,initialize
from llm_inference_engine.service import Engine,TERMINAL


def wait_terminal(e,rid,seconds=4):
    deadline=time.monotonic()+seconds
    cursor=0
    while time.monotonic()<deadline:
        r=e.wait_update(rid,cursor,.05)
        if r is not None:
            cursor=len(r.tokens)
            if r.status in TERMINAL:return r
    raise AssertionError("request never terminated")


class EngineTests(unittest.TestCase):
    def setUp(self):
        cfg=ModelConfig()
        self.model=NumpyDecoder(cfg,initialize(cfg))

    def make(self,**kw):
        e=Engine(self.model,**kw)
        self.addCleanup(e.close)
        return e

    def test_concurrent_results_and_metrics(self):
        e=self.make(cache_mode="paged_prefix")
        prompts=[[1]*9+[2],[1]*9+[3],[7,8]]
        for i,p in enumerate(prompts):
            e.submit(str(i),p,8)
        for i,p in enumerate(prompts):
            r=wait_terminal(e,str(i))
            self.assertEqual(r.tokens,generate_cached(self.model,p,8).tokens)
            self.assertEqual(r.status,"completed")
            e.release(str(i))
        m=e.metrics()
        for key in ("inference_completed_total 3","inference_output_tokens_total 24",
                    "inference_live_requests 0","inference_active_kv_bytes 0",
                    "inference_ttft_seconds_count 3","inference_latency_seconds_count 3"):
            self.assertIn(key,m)
        self.assertTrue(e.ready())

    def test_live_limit_and_release(self):
        # Completed-but-unconsumed responses count against the live budget.
        e=self.make(max_batch=1,max_queue=1)
        for rid in ("a","b"):
            e.submit(rid,[1],1)
            wait_terminal(e,rid)
        with self.assertRaises(OverflowError):e.submit("c",[1],1)
        e.release("a")
        e.submit("c",[1],1)
        wait_terminal(e,"c")
        self.assertIn("inference_rejected_total 1",e.metrics())

    def test_cancel_releases_cache(self):
        original=self.model.decode
        def slow(*a,**kw):
            time.sleep(.01)
            return original(*a,**kw)
        with patch.object(self.model,"decode",side_effect=slow):
            e=self.make(max_batch=1)
            e.submit("a",[1],60)
            r=e.wait_update("a",0,1)
            self.assertIsNotNone(r)
            self.assertTrue(e.cancel("a"))
            self.assertEqual(wait_terminal(e,"a").status,"cancelled")
            self.assertFalse(e.cancel("a"))
            self.assertIn("inference_active_kv_bytes 0",e.metrics())
            self.assertIn("inference_cancelled_total 1",e.metrics())
            e.release("a")
            with self.assertRaises(KeyError):e.cancel("a")

    def test_timeout_and_failure(self):
        original=self.model.decode
        def slow(*a,**kw):
            time.sleep(.025)
            return original(*a,**kw)
        with patch.object(self.model,"decode",side_effect=slow):
            e=self.make(timeout_s=.01,max_batch=1)
            e.submit("a",[1],20)
            self.assertEqual(wait_terminal(e,"a").status,"timed_out")
            self.assertIn("inference_active_kv_bytes 0",e.metrics())
            e.release("a")
            e.close()
        with patch.object(self.model,"prefill",side_effect=RuntimeError("internal")):
            e=self.make()
            e.submit("b",[1],2)
            r=wait_terminal(e,"b")
            self.assertEqual(r.status,"failed")
            self.assertIn("inference_failed_total 1",e.metrics())
            self.assertIn("inference_active_kv_bytes 0",e.metrics())
            e.release("b")

    def test_abandoned_terminal_state_expires(self):
        e=self.make(timeout_s=.05,retention_s=.05)
        e.submit("a",[1],1)
        wait_terminal(e,"a")
        until=time.monotonic()+2
        while time.monotonic()<until and e.wait_update("a",1,.01) is not None:
            time.sleep(.02)
        self.assertIsNone(e.wait_update("a",1,.01))
        self.assertIn("inference_live_requests 0",e.metrics())

    def test_shutdown(self):
        e=self.make()
        e.close()
        self.assertFalse(e.ready())
        with self.assertRaises(RuntimeError):e.submit("a",[1],1)
