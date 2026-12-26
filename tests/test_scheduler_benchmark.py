import unittest
from llm_inference_engine.scheduler_benchmark import run


class SchedulerBenchmarkTests(unittest.TestCase):
    def test_replay_and_digests(self):
        a = run(trials=1, warmups=0, requests=4, max_batch=2)
        b = run(trials=1, warmups=0, requests=4, max_batch=2)
        for k in ("weights_sha256", "workload_sha256", "semantic_sha256"):
            self.assertEqual(a[k], b[k])
        for c in a["cells"]:
            for m in c["metrics"].values():
                self.assertEqual(m["matched_requests"], 4)
                self.assertLessEqual(m["peak_cache_bytes"], a["max_cache_bytes"])
                self.assertGreater(m["output_tokens_per_second"], 0)
            self.assertEqual(c["metrics"]["serial"]["mean_decode_batch"], 1)
            self.assertGreater(c["metrics"]["continuous"]["mean_decode_batch"], 1)

    def test_invalid_config(self):
        for args in ({"trials":0}, {"requests":0}, {"max_batch":0}, {"warmups":-1}, {"backend":"bad"}):
            with self.assertRaises(ValueError):
                run(**args)
