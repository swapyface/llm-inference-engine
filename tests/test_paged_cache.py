import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from llm_inference_engine.model import ModelConfig, NumpyDecoder, initialize
from llm_inference_engine.paged_cache import PagePool
from llm_inference_engine.scheduler import Scheduler
from llm_inference_engine.generation import generate_cached


class PagedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(vocab_size=31, max_context=32, hidden_size=16,
                               heads=4, layers=2, intermediate_size=32)
        self.weights = initialize(self.cfg, 7)
        self.model = NumpyDecoder(self.cfg, self.weights)
        self.unit = 2*self.cfg.layers*self.cfg.hidden_size*4

    def pool(self, pages=8, *, prefix=True, model=None):
        return PagePool(model or self.model, block_size=4, max_bytes=pages*4*self.unit,
                        prefix_cache=prefix)

    def assert_invariants(self, pool):
        s = pool.stats()
        self.assertEqual(s.free_pages+s.active_pages+s.idle_prefix_pages, s.total_pages)
        self.assertEqual(s.resident_bytes, s.active_bytes+s.idle_prefix_pages*pool.page_bytes)
        self.assertLessEqual(s.peak_resident_bytes, s.allocated_bytes)
        self.assertEqual(len(pool._index), len(set(pool._index.values())))
        self.assertTrue(all(pool._refs[p] == 0 and p not in pool._indexed for p in pool._free))

    def prefill(self, model, cache):
        return model.prefill([cache.prompt[cache.prefix_tokens:]], cache)

    def host(self, a):
        return a if isinstance(a, np.ndarray) else a.cpu().numpy()

    def check_parity(self, model):
        pool = self.pool(model=model)
        a = pool.try_open([1,2,3,4,5,6], 12)
        np.testing.assert_allclose(self.host(self.prefill(model,a)), model.logits([a.prompt]),
                                   rtol=1e-4, atol=2e-6)
        b = pool.try_open([1,2,3,4,7], 10)
        self.assertEqual(b.prefix_tokens, 4)
        self.assertEqual(a.page_table[0], b.page_table[0])
        self.assertEqual(pool.stats().active_page_references, 6)
        self.assertEqual(pool.stats().active_pages, 5)
        np.testing.assert_allclose(self.host(self.prefill(model,b)), model.logits([b.prompt])[:,4:],
                                   rtol=1e-4, atol=2e-6)
        pa, pb = list(a.prompt), list(b.prompt)
        for x,y in ((8,9),(10,11),(12,13),(14,15)):
            pa.append(x); pb.append(y)
            logits = self.host(model.decode_batch([[x],[y]], [a,b]))
            for row, prompt in enumerate((pa,pb)):
                np.testing.assert_allclose(logits[row], model.logits([prompt])[0,-1:],
                                           rtol=1e-4, atol=2e-6)
        a.close()
        self.assert_invariants(pool)
        self.assertEqual(pool._refs[b.page_table[0]], 1)
        b.close(); b.close()
        self.assertEqual(pool.stats().active_pages, 0)
        self.assertEqual(pool.stats().idle_prefix_pages, 1)
        self.assert_invariants(pool)
        pool.clear_idle()
        self.assertEqual(pool.stats().free_pages, pool.total_pages)

    def test_numpy_paged_parity(self):
        self.check_parity(self.model)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed locally")
    def test_torch_paged_parity_and_scheduler(self):
        import torch
        from llm_inference_engine.torch_model import TorchDecoder
        torch.set_num_threads(1)
        m = TorchDecoder(self.cfg, self.weights)
        self.check_parity(m)
        self.check_scheduler(m)

    def test_exact_prompt_boundary_and_validation(self):
        p = self.pool()
        prompt = [1,2,3,4,5,6,7,8]
        a = p.try_open(prompt, 8)
        self.prefill(self.model,a); a.close()
        b = p.try_open(prompt, 8)
        self.assertEqual(b.prefix_tokens, 4)  # must compute final prompt token
        with self.assertRaises(ValueError):
            self.model.prefill([[5,6,7,9]], b)
        with self.assertRaises(ValueError):
            self.model.decode([[1]], b)
        self.assertEqual(b.position, 4)
        np.testing.assert_allclose(self.prefill(self.model,b), self.model.logits([prompt])[:,4:],
                                   rtol=1e-4, atol=2e-6)
        with self.assertRaises(ValueError):
            self.model.decode([[1]], b)
        b.close()
        with self.assertRaises(ValueError):
            self.model.prefill([[5,6,7,8]], b)

    def test_no_cross_model_or_prefix_collision(self):
        p = self.pool()
        a = p.try_open([1,2,3,4,5], 8)
        self.prefill(self.model,a); a.close()
        b = p.try_open([2,1,3,4,5], 8)
        self.assertEqual(b.prefix_tokens, 0)
        other = NumpyDecoder(self.cfg, self.weights)
        with self.assertRaises(ValueError):
            self.prefill(other,b)
        b.close()
        self.assert_invariants(p)

    def test_lru_eviction_refcounts_and_atomic_rejection(self):
        p = self.pool(3)
        a = p.try_open([1,2,3,4,5], 8)
        self.prefill(self.model,a)
        # Two active pages; a two-page unrelated request cannot fit.
        before = p.stats()
        self.assertIsNone(p.try_open([6,7,8,9,10], 8))
        self.assertEqual(before,p.stats())
        b = p.try_open([1,2,3,4,6], 8)
        self.assertIsNotNone(b)
        self.prefill(self.model,b)
        p.clear_idle()
        self.assertEqual(p.stats().active_pages, 3)
        a.close(); b.close()
        c = p.try_open([6,7,8,9,10,11,12,13,14], 12)
        self.assertEqual(p.stats().evictions, 1)
        self.assertEqual(c.prefix_tokens, 0)
        self.prefill(self.model,c)
        c.close()
        self.assert_invariants(p)
        self.assertEqual(p.stats().idle_prefix_pages, 2)

    def test_nonadjacent_pages_and_prefix_disabled(self):
        p = self.pool(5, prefix=False)
        a=p.try_open([1],4); b=p.try_open([2],4); c=p.try_open([3],4)
        a.close(); c.close()
        d=p.try_open([1,2,3,4,5],9)
        self.assertEqual(d.page_table,(0,2,3))
        self.assertFalse(d.prefix_tokens)
        np.testing.assert_allclose(self.prefill(self.model,d),self.model.logits([d.prompt]),
                                   atol=2e-6,rtol=1e-4)
        d.close(); b.close()
        self.assertEqual(p.stats().free_pages,5)

    def test_failed_prefill_no_publish_or_commit(self):
        p=self.pool()
        a=p.try_open([1,2,3,4,5],8)
        old=self.model.weights.pop("1_qkv")
        try:
            with self.assertRaises(KeyError):
                self.prefill(self.model,a)
        finally:
            self.model.weights["1_qkv"]=old
        self.assertEqual(a.position,0)
        self.assertEqual(p.stats().indexed_pages,0)
        self.prefill(self.model,a); a.close()
        self.assertEqual(p.stats().indexed_pages,1)

    def check_scheduler(self, model):
        p=self.pool(6,model=model)
        s=Scheduler(model,max_batch=3,page_pool=p,max_cache_bytes=p.stats().allocated_bytes)
        jobs=[([1,2,3,4,5],5),([1,2,3,4,6],4),([1,2,3,4,7],2),
              ([8,9,10,11,12],4)]
        for i,(prompt,n) in enumerate(jobs):
            s.submit(str(i),prompt,n)
        for _ in range(40):
            if not s.pending:break
            s.step(); self.assert_invariants(p)
        self.assertEqual(s.pending,0)
        self.assertGreater(p.stats().prefix_hits,0)
        self.assertEqual(s.allocated_bytes,0)
        for i,(prompt,n) in enumerate(jobs):
            self.assertEqual(s.result(str(i)).tokens,generate_cached(model,prompt,n).tokens)
        self.assertEqual(p.stats().active_pages,0)

    def test_numpy_scheduler(self):
        self.check_scheduler(self.model)

    def test_cancel_and_failure_cleanup(self):
        p=self.pool()
        s=Scheduler(self.model,page_pool=p,max_cache_bytes=p.stats().allocated_bytes)
        s.submit("a",[1,2,3,4,5],4)
        s.submit("b",[1,2,3,4,6],4)
        s.step()
        self.assertTrue(s.cancel("a"))
        with patch.object(self.model,"decode",side_effect=RuntimeError):
            s.step()
        self.assertEqual(s.result("b").status,"failed")
        self.assertEqual(p.stats().active_pages,0)
        s.submit("c",[7,8,9,10,11],3)
        with patch.object(self.model,"prefill",side_effect=RuntimeError):
            s.step()
        self.assertEqual(s.result("c").status,"failed")
        self.assertEqual(p.stats().active_pages,0)
        self.assert_invariants(p)

    def test_capacity_rounding_and_limits(self):
        p=self.pool(2)
        self.assertEqual(p.pages_for(5),2)
        with self.assertRaises(ValueError):
            p.try_open([1],9)
        with self.assertRaises(ValueError):
            Scheduler(self.model,page_pool=p,max_cache_bytes=p.stats().allocated_bytes-1)
        s=Scheduler(self.model,page_pool=p,max_cache_bytes=p.stats().allocated_bytes)
        with self.assertRaises(ValueError):
            s.submit("a",[1],10)
        self.assertEqual(p.stats().free_pages,2)

    def test_lru_touches_and_evicts_oldest_idle(self):
        p=self.pool(4)
        for prompt in ([1,2,3,4,5],[6,7,8,9,10]):
            a=p.try_open(prompt,5)
            self.prefill(self.model,a); a.close()
        a=p.try_open([1,2,3,4,11],5)
        self.prefill(self.model,a);a.close()
        b=p.try_open([12,13,14,15,16,17,18,19,20],12)
        self.assertNotIn((6,7,8,9),p._index)
        self.assertIn((1,2,3,4),p._index)
        b.close()
        self.assert_invariants(p)

    def test_rounding_accounting(self):
        p=self.pool(4)
        a=p.try_open([1,2,3],5)
        self.assertEqual(p.stats().active_rounding_bytes,3*self.unit)
        a.close()
        self.assertEqual(p.stats().active_rounding_bytes,0)
        self.assertEqual(p.stats().peak_rounding_bytes,3*self.unit)
