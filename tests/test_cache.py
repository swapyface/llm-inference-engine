import importlib.util
import unittest

import numpy as np

from llm_inference_engine.generation import generate, generate_cached
from llm_inference_engine.model import ModelConfig, NumpyDecoder, initialize


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(vocab_size=31, max_context=24, hidden_size=16,
                               heads=4, layers=3, intermediate_size=24)
        self.weights = initialize(self.cfg, 7)
        self.model = NumpyDecoder(self.cfg, self.weights)

    def check_incremental(self, model):
        prompt = [[1, 2, 3], [6, 7, 8]]
        cache = model.new_cache(2, 6)
        def host(x):
            return x if isinstance(x, np.ndarray) else x.cpu().numpy()
        np.testing.assert_allclose(host(model.prefill(prompt, cache)), model.logits(prompt),
                                   rtol=1e-4, atol=2e-6)
        allocations = tuple(id(x) for pair in cache._layers for x in pair)
        for tokens in ([4, 9], [5, 10], [11, 12]):
            for row, token in zip(prompt, tokens):
                row.append(token)
            logits = host(model.decode([[t] for t in tokens], cache))
            np.testing.assert_allclose(logits, model.logits(prompt)[:, -1:, :],
                                       rtol=1e-4, atol=2e-6)
        self.assertEqual(cache.position, 6)
        self.assertEqual(cache.allocated_bytes, 2*3*2*6*16*4)
        self.assertEqual(cache.used_bytes, cache.allocated_bytes)
        self.assertEqual(allocations, tuple(id(x) for pair in cache._layers for x in pair))
        with self.assertRaises(ValueError):
            model.decode([[1], [2]], cache)
        self.assertEqual(cache.position, 6)

    def test_numpy_incremental_parity(self):
        self.check_incremental(self.model)

    def test_cached_greedy_and_exact_budget(self):
        prompt = [1, 2, 3, 4]
        result = generate_cached(self.model, prompt, 5)
        self.assertEqual(result.tokens, generate(self.model, prompt, 5).tokens)
        self.assertEqual(result.cache_tokens, len(prompt)+5-1)
        expected_bytes = 2*3*8*16*4
        self.assertEqual(result.cache_allocated_bytes, expected_bytes)
        self.assertEqual(result.cache_used_bytes, expected_bytes)
        self.assertEqual(generate_cached(self.model, prompt, 5, max_cache_bytes=expected_bytes).tokens,
                         result.tokens)
        with self.assertRaises(ValueError):
            generate_cached(self.model, prompt, 5, max_cache_bytes=expected_bytes-1)
        one = generate_cached(self.model, [1]*23, 1)
        self.assertIsNone(one.tpot_ms)
        self.assertEqual(one.cache_tokens, 23)

    def test_cache_lifecycle_and_rejection_preserves_cursor(self):
        cache = self.model.new_cache(1, 4)
        for fn, ids in ((self.model.decode, [[1]]), (self.model.prefill, [[1], [2]]),
                        (self.model.prefill, [[1]*5]), (self.model.prefill, [[-1]])):
            with self.assertRaises(ValueError):
                fn(ids, cache)
            self.assertEqual(cache.position, 0)
        self.model.prefill([[1, 2]], cache)
        for fn, ids in ((self.model.prefill, [[3]]), (self.model.decode, [[3, 4]]),
                        (self.model.decode, [[3], [4]]), (self.model.decode, [[99]])):
            with self.assertRaises(ValueError):
                fn(ids, cache)
            self.assertEqual(cache.position, 2)
        np.testing.assert_allclose(self.model.decode([[3]], cache), self.model.logits([[1,2,3]])[:, -1:],
                                   atol=2e-6)
        other = NumpyDecoder(self.cfg, self.weights)
        with self.assertRaises(ValueError):
            other.decode([[4]], cache)

    def test_independent_interleaved_sessions(self):
        a = self.model.new_cache(1, 4)
        b = self.model.new_cache(1, 4)
        self.model.prefill([[1, 2]], a)
        self.model.prefill([[9, 10]], b)
        np.testing.assert_allclose(self.model.decode([[3]], a), self.model.logits([[1,2,3]])[:, -1:], atol=2e-6)
        np.testing.assert_allclose(self.model.decode([[11]], b), self.model.logits([[9,10,11]])[:, -1:], atol=2e-6)
        self.assertNotEqual(id(a._layers[0][0]), id(b._layers[0][0]))

    def test_allocation_validated_before_allocating(self):
        for batch, capacity, budget in ((0, 3, None), (1, 25, None), (1, 3, True), (1, 3, 0)):
            with self.assertRaises(ValueError):
                self.model.new_cache(batch, capacity, max_bytes=budget)

    def test_failed_layer_does_not_commit_cursor(self):
        # Fail after writing one layer. Uncommitted values are overwritten on retry.
        cache = self.model.new_cache(1, 4)
        self.model.prefill([[1, 2]], cache)
        old = self.model.weights.pop("1_qkv")
        try:
            with self.assertRaises(KeyError):
                self.model.decode([[3]], cache)
        finally:
            self.model.weights["1_qkv"] = old
        self.assertEqual(cache.position, 2)
        np.testing.assert_allclose(self.model.decode([[3]], cache), self.model.logits([[1,2,3]])[:, -1:],
                                   atol=2e-6)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed locally")
    def test_torch_incremental_parity(self):
        import torch
        from llm_inference_engine.torch_model import TorchDecoder
        torch.set_num_threads(1)
        m = TorchDecoder(self.cfg, self.weights)
        self.check_incremental(m)
        prompt = [1, 2, 3, 4]
        self.assertEqual(generate_cached(m, prompt, 5).tokens, generate(m, prompt, 5).tokens)
        self.assertEqual(generate_cached(m, prompt, 5).tokens, generate_cached(self.model, prompt, 5).tokens)


if __name__ == "__main__":
    unittest.main()
