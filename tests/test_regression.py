import copy
import unittest

from llm_inference_engine.regression import compare


def report():
    return {"schema_version":1,"backend":"numpy","device":"cpu","environment":{"cpu":"test"},
            "config":{"layers":2},"settings":{"rates":[100]},"weights_sha256":"w",
            "workload_sha256":"j","semantic_sha256":"s",
            "cells":[{"offered_rps":100,"metrics":{"contiguous":{
                "output_tokens_per_second":1000,"latency_ms":{"p95":100},
                "ttft_ms":{"p95":30},"offered":100,"rejected":10}}}]}


class RegressionTests(unittest.TestCase):
    def test_identical_and_improved(self):
        a=report();b=copy.deepcopy(a)
        self.assertTrue(compare(a,b)["passed"])
        b["cells"][0]["metrics"]["contiguous"]["output_tokens_per_second"]=1100
        self.assertTrue(compare(a,b)["passed"])

    def test_detects_each_regression(self):
        a=report();b=copy.deepcopy(a)
        m=b["cells"][0]["metrics"]["contiguous"]
        m.update(output_tokens_per_second=700,ttft_ms={"p95":50},latency_ms={"p95":150},rejected=25)
        result=compare(a,b)
        self.assertFalse(result["passed"])
        self.assertEqual(sum(not c["passed"] for c in result["checks"]),4)

    def test_rejects_incomparable(self):
        a=report()
        for key,value in (("environment",{"cpu":"other"}),("settings",{}),("semantic_sha256","different")):
            b=copy.deepcopy(a);b[key]=value
            with self.assertRaises(ValueError):compare(a,b)
        with self.assertRaises(ValueError):compare(a,a,max_throughput_drop=float("nan"))
