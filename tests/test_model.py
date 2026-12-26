import importlib.util
import unittest

import numpy as np

from llm_inference_engine.generation import generate
from llm_inference_engine.model import (
    ModelConfig, NumpyDecoder, causal_attention, initialize, weight_digest,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(vocab_size=31, max_context=24, hidden_size=16,
                                  heads=4, layers=2, intermediate_size=24)
        self.weights = initialize(self.config, 17)
        self.model = NumpyDecoder(self.config, self.weights)

    def test_configuration_and_weights(self):
        with self.assertRaises(ValueError):
            ModelConfig(hidden_size=10, heads=3)
        with self.assertRaises(ValueError):
            ModelConfig(layers=0)
        self.assertEqual(weight_digest(self.weights), weight_digest(initialize(self.config, 17)))
        self.assertNotEqual(weight_digest(self.weights), weight_digest(initialize(self.config, 18)))
        broken = dict(self.weights, token=np.zeros((2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            NumpyDecoder(self.config, broken)

    def test_known_attention(self):
        q = k = np.zeros((1, 1, 3, 1), np.float32)
        v = np.array([[[[2.], [4.], [9.]]]], dtype=np.float32)
        expected = np.array([[[[2.], [3.], [5.]]]], dtype=np.float32)
        np.testing.assert_allclose(causal_attention(q, k, v), expected, atol=1e-6)

    def test_batch_shape_and_isolation(self):
        first = [1, 2, 3]
        batch = self.model.logits([first, [4, 5, 6]])
        self.assertEqual(batch.shape, (2, 3, 31))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.isfinite(batch).all())
        np.testing.assert_allclose(batch[0], self.model.logits([first])[0], atol=1e-6)
        altered = self.model.logits([first, [9, 8, 7]])
        np.testing.assert_array_equal(batch[0], altered[0])

    def test_causal_prefix_invariance(self):
        prefix = [1, 2, 3]
        full = self.model.logits([prefix + [7, 8, 9]])[0, :3]
        np.testing.assert_allclose(full, self.model.logits([prefix])[0], atol=1e-6)
        changed = self.model.logits([prefix + [9, 7, 8]])[0, :3]
        np.testing.assert_allclose(full, changed, atol=1e-6)

    def test_greedy_generation_matches_full_context(self):
        prompt = [1, 5, 9]
        result = generate(self.model, prompt, 4)
        expected = []
        for _ in range(4):
            expected.append(int(self.model.logits([prompt + expected])[0, -1].argmax()))
        self.assertEqual(result.tokens, tuple(expected))
        self.assertEqual(len(result.token_elapsed_ms), 4)
        self.assertEqual(result.token_elapsed_ms, tuple(sorted(result.token_elapsed_ms)))
        self.assertLessEqual(result.ttft_ms, result.elapsed_ms)
        self.assertIsNotNone(result.tpot_ms)
        self.assertIsNone(generate(self.model, prompt, 1).tpot_ms)

    def test_invalid_inputs(self):
        for ids in ([], [[]], [[-1]], [[31]], [[1.2]], [[True]], [[0]*25]):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    self.model.logits(ids)
        for new in (0, -1, True, 25):
            with self.assertRaises(ValueError):
                generate(self.model, [1], new)
        self.assertEqual(len(generate(self.model, [1]*23, 1).tokens), 1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch optional dependency not installed")
    def test_torch_cpu_parity(self):
        import torch
        from llm_inference_engine.torch_model import TorchDecoder
        torch.set_num_threads(1)
        model = TorchDecoder(self.config, self.weights)
        tokens = [[1, 2, 3], [7, 8, 9]]
        np.testing.assert_allclose(model.logits(tokens), self.model.logits(tokens), rtol=1e-4, atol=2e-6)
        self.assertEqual(generate(model, tokens[0], 5).tokens,
                         generate(self.model, tokens[0], 5).tokens)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
