import json
import unittest

from llm_inference_engine.benchmark import run
from llm_inference_engine.model import ModelConfig


class BenchmarkTests(unittest.TestCase):
    def test_reproducible_workload_and_metrics(self):
        cfg = ModelConfig(vocab_size=16, max_context=16, hidden_size=8, heads=2,
                          layers=1, intermediate_size=16)
        a = run(prompt_length=4, new_tokens=3, trials=3, warmups=1, seed=9, config=cfg)
        b = run(prompt_length=4, new_tokens=3, trials=3, warmups=1, seed=9, config=cfg)
        self.assertEqual(a["workload_sha256"], b["workload_sha256"])
        self.assertEqual(a["weight_sha256"], b["weight_sha256"])
        self.assertEqual(a["semantic_sha256"], b["semantic_sha256"])
        self.assertEqual(len(a["records"]), 3)
        self.assertGreater(a["metrics"]["output_tokens_per_second"], 0)
        self.assertGreater(a["metrics"]["parameter_bytes"], 0)
        for r in a["records"]:
            self.assertEqual(len(r["prompt"]), 4)
            self.assertEqual(len(r["tokens"]), 3)
            self.assertLessEqual(r["ttft_ms"], r["elapsed_ms"])
        json.dumps(a, allow_nan=False)

    def test_invalid_workload(self):
        for kwargs in ({"trials": 0}, {"warmups": -1}, {"prompt_length": 128}, {"threads": 0}):
            with self.assertRaises(ValueError):
                run(**kwargs)

    def test_one_token_has_no_tpot(self):
        result = run(prompt_length=2, new_tokens=1, trials=1, warmups=0)
        self.assertIsNone(result["metrics"]["tpot_ms"])


if __name__ == "__main__":
    unittest.main()
