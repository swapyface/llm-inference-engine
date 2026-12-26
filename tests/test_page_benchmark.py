import unittest
from llm_inference_engine.page_benchmark import run


class PageBenchmarkTests(unittest.TestCase):
    def test_paired_replay(self):
        r=run(trials=1,warmups=0,requests=6)
        for c in r["cells"]:
            for m in c["metrics"].values():
                self.assertEqual(m["matched_requests"],6)
                self.assertLessEqual(m["peak_active_bytes"],r["budget_bytes"])
            self.assertEqual(c["metrics"]["paged"]["reused_tokens"],0)
        self.assertGreater(r["cells"][1]["metrics"]["paged_prefix"]["reused_tokens"],0)
        self.assertEqual(r["cells"][0]["metrics"]["paged_prefix"]["reused_tokens"],0)

    def test_invalid_options(self):
        for kwargs in ({"trials":0},{"budget_kib":1},{"block_size":0},{"max_batch":0}):
            with self.assertRaises(ValueError):
                run(**kwargs)
