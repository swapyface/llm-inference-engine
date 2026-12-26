import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from llm_inference_engine.model import ModelConfig, NumpyDecoder, initialize
from llm_inference_engine.scheduler import Scheduler
from llm_inference_engine.generation import generate_cached


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(vocab_size=31, max_context=32, hidden_size=16,
                               heads=4, layers=2, intermediate_size=32)
        self.weights = initialize(self.cfg, 7)
        self.model = NumpyDecoder(self.cfg, self.weights)

    def check_ragged(self, model):
        prompts = [[1, 2], [3, 4, 5, 6], [7]]
        caches = [model.new_cache(1, 8) for _ in prompts]
        for prompt, cache in zip(prompts, caches):
            model.prefill([prompt], cache)
        for tokens in ([8, 9, 10], [11, 12, 13]):
            logits = model.decode_batch([[t] for t in tokens], caches)
            if not isinstance(logits, np.ndarray):
                logits = logits.cpu().numpy()
            for i, (prompt, token, cache) in enumerate(zip(prompts, tokens, caches)):
                prompt.append(token)
                np.testing.assert_allclose(logits[i], model.logits([prompt])[0, -1:],
                                           rtol=1e-4, atol=2e-6)
                self.assertEqual(cache.position, len(prompt))
        before = [c.position for c in caches]
        for ids, cs in (([[1], [2]], [caches[0]]*2),
                        ([[1], [2]], [caches[0], model.new_cache(1, 8)]),
                        ([[1, 2], [3, 4]], caches[:2])):
            with self.assertRaises(ValueError):
                model.decode_batch(ids, cs)
        self.assertEqual(before, [c.position for c in caches])

    def test_numpy_ragged_batch(self):
        self.check_ragged(self.model)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed locally")
    def test_torch_ragged_batch_and_schedule(self):
        from llm_inference_engine.torch_model import TorchDecoder
        import torch
        torch.set_num_threads(1)
        m = TorchDecoder(self.cfg, self.weights)
        self.check_ragged(m)
        self.check_policies(m)

    def check_policies(self, model):
        for policy in ("static", "dynamic", "continuous"):
            s = Scheduler(model, policy=policy, max_batch=3)
            data = [(0, [1, 2], 5), (0, [3, 4, 5], 2), (1, [7], 4),
                    (2, [9, 10, 11, 12], 1), (3, [14, 15], 3)]
            for tick in range(50):
                for i, (arrival, prompt, count) in enumerate(data):
                    if arrival == tick:
                        s.submit(str(i), prompt, count)
                s.step()
                if tick >= 3 and not s.pending:
                    break
            self.assertFalse(s.pending)
            self.assertEqual(s.allocated_bytes, 0)
            self.assertGreaterEqual(s.max_decode_batch, 2)
            for i, (_, prompt, count) in enumerate(data):
                r = s.result(str(i))
                self.assertEqual(r.status, "completed")
                self.assertEqual(r.tokens, generate_cached(model, prompt, count).tokens)
                self.assertGreaterEqual(r.admitted_tick, r.arrival_tick)
                self.assertGreaterEqual(r.finished_tick, r.first_token_tick)

    def test_numpy_policies(self):
        self.check_policies(self.model)

    def test_continuous_refills_before_static(self):
        admissions = {}
        for policy in ("static", "continuous"):
            s = Scheduler(self.model, policy=policy, max_batch=2)
            s.submit("long", [1, 2], 6)
            s.submit("short", [3], 2)
            s.step()
            s.submit("next", [4, 5], 3)
            while s.pending:
                s.step()
            admissions[policy] = s.result("next").admitted_tick
        self.assertEqual(admissions, {"static": 6, "continuous": 2})

    def test_dynamic_wait_limit(self):
        s = Scheduler(self.model, policy="dynamic", max_batch=3, wait_ticks=2)
        s.submit("one", [1], 1)
        s.step()
        s.step()
        self.assertEqual(s.result("one").status, "queued")
        s.step()
        self.assertEqual(s.result("one").admitted_tick, 2)
        for i in range(3):
            s.submit(str(i), [1], 1)
        s.step()
        self.assertEqual(s.result("0").admitted_tick, 3)

    def test_budget_fifo_cancel_and_forget(self):
        unit = 2*self.cfg.layers*self.cfg.hidden_size*4
        s = Scheduler(self.model, max_batch=3, max_queue=3, max_cache_bytes=unit*5)
        s.submit("a", [1, 2], 4)  # fills budget
        s.submit("b", [3, 4], 3)
        s.submit("c", [5], 1)
        with self.assertRaises(OverflowError):
            s.submit("d", [6], 1)
        with self.assertRaises(ValueError):
            s.submit("huge", [1]*6, 1)
        s.step()
        self.assertEqual(s.allocated_bytes, unit*5)
        self.assertEqual(s.result("c").status, "queued")
        self.assertTrue(s.cancel("b"))
        self.assertFalse(s.cancel("b"))
        self.assertTrue(s.cancel("a"))
        self.assertEqual(s.allocated_bytes, 0)
        self.assertEqual(s.result("a").status, "cancelled")
        self.assertEqual(len(s.result("a").tokens), 1)
        s.step()
        self.assertEqual(s.result("c").status, "completed")
        self.assertEqual(s.peak_cache_bytes, unit*5)
        self.assertEqual(s.forget("a").status, "cancelled")
        with self.assertRaises(KeyError):
            s.result("a")

    def test_backend_failure_releases_cache(self):
        s = Scheduler(self.model, max_batch=2)
        s.submit("a", [1], 4)
        s.submit("b", [2, 3], 4)
        s.step()
        with patch.object(self.model, "decode_batch", side_effect=RuntimeError):
            s.step()
        self.assertEqual(s.allocated_bytes, 0)
        self.assertFalse(s.pending)
        self.assertEqual(s.result("a").status, "failed")
        self.assertEqual(s.result("b").error, "RuntimeError")
        s.submit("c", [1], 2)
        with patch.object(self.model, "prefill", side_effect=RuntimeError):
            s.step()
        self.assertEqual(s.result("c").status, "failed")
        self.assertEqual(s.allocated_bytes, 0)

    def test_invalid_and_duplicate_requests(self):
        s = Scheduler(self.model)
        s.submit("a", [1], 2)
        for rid, prompt, n in (("a",[2],1), ("",[1],1), ("b",[],1),
                               ("b",[1],0), ("b",[1]*32,1), ("b",[-1],1)):
            with self.assertRaises(ValueError):
                s.submit(rid,prompt,n)
        with self.assertRaises(ValueError):
            s.forget("a")

    def test_ragged_failure_does_not_commit_any_cursor(self):
        caches = [self.model.new_cache(1, 5) for _ in range(2)]
        for c in caches:
            self.model.prefill([[1]], c)
        old = self.model.weights.pop("1_qkv")
        try:
            with self.assertRaises(KeyError):
                self.model.decode_batch([[2], [3]], caches)
        finally:
            self.model.weights["1_qkv"] = old
        self.assertEqual([c.position for c in caches], [1, 1])
        out = self.model.decode_batch([[2], [3]], caches)
        np.testing.assert_allclose(out, self.model.logits([[1,2],[1,3]])[:, -1:],
                                   atol=2e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
