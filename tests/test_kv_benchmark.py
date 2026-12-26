import json
import unittest

from llm_inference_engine.kv_benchmark import run
from llm_inference_engine.model import ModelConfig


class KVBenchmarkTests(unittest.TestCase):
    def test_paired_reproducibility(self):
        cfg = ModelConfig(vocab_size=16, max_context=16, hidden_size=8, heads=2,
                          layers=1, intermediate_size=16)
        kwargs = dict(lengths=(2, 8), new_tokens=3, trials=2, warmups=1, seed=9, config=cfg)
        a, b = run(**kwargs), run(**kwargs)
        for field in ("workload_sha256", "semantic_sha256", "weights_sha256"):
            self.assertEqual(a[field], b[field])
        for cell in a["cells"]:
            self.assertEqual(cell["metrics"]["output_matches"], 2)
            self.assertGreater(cell["metrics"]["paired_median_speedup"], 0)
            for row in cell["records"]:
                self.assertEqual(row["cached"]["tokens"], row["uncached"]["tokens"])
                self.assertEqual(row["cached"]["cache_tokens"], cell["prompt_length"]+2)
            self.assertNotEqual(cell["records"][0]["order"], cell["records"][1]["order"])
        json.dumps(a, allow_nan=False)

    def test_invalid_configuration(self):
        for kwargs in ({"lengths": (4,4)}, {"lengths": (128,)}, {"trials": 0},
                       {"max_cache_bytes": 1}, {"warmups": -1}):
            with self.assertRaises(ValueError):
                run(**kwargs)

    def test_single_token_tpot_is_undefined(self):
        r = run(lengths=(2,), new_tokens=1, trials=1, warmups=0)
        for mode in ("cached", "uncached"):
            self.assertIsNone(r["cells"][0]["metrics"][mode]["tpot_ms"])


if __name__ == "__main__":
    unittest.main()
