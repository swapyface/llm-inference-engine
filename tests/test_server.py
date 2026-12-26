import importlib.util
import json
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

from llm_inference_engine.model import ModelConfig,NumpyDecoder,initialize
from llm_inference_engine.generation import generate_cached

AVAILABLE=all(importlib.util.find_spec(m) for m in ("fastapi","httpx"))


@unittest.skipUnless(AVAILABLE,"Serving/test extras not installed")
class APITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from llm_inference_engine.server import create_app
        cfg=ModelConfig()
        self.model=NumpyDecoder(cfg,initialize(cfg))
        self.app=create_app(model=self.model,cache_mode="paged")
        self.client=TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)

    def test_json_and_sse_match(self):
        p={"prompt":[1,2,3],"max_new_tokens":6}
        expected=list(generate_cached(self.model,p["prompt"],p["max_new_tokens"]).tokens)
        r=self.client.post("/v1/generate",json=p)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["tokens"],expected)
        self.assertEqual(r.headers["X-Request-ID"],r.json()["request_id"])
        r=self.client.post("/v1/generate",json={**p,"stream":True})
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        data=[json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        self.assertEqual([x["token"] for x in data[1:-1]],expected)
        self.assertEqual([x["index"] for x in data[1:-1]],list(range(6)))
        self.assertEqual(data[-1]["status"],"completed")
        self.assertEqual(data[-1]["tokens"],expected)
        self.assertIn("event: done",r.text)
        self.assertIn("inference_live_requests 0",self.client.get("/metrics").text)

    def test_health_and_input_limits(self):
        c=self.client
        self.assertEqual(c.get("/healthz").status_code,200)
        self.assertTrue(c.get("/readyz").json()["ready"])
        for body in ({},{"prompt":[True],"max_new_tokens":1},{"prompt":[128],"max_new_tokens":1},
                     {"prompt":[1]*128,"max_new_tokens":1},{"prompt":[1],"max_new_tokens":True},
                     {"prompt":[1],"max_new_tokens":1,"stream":"true"},
                     {"prompt":[],"max_new_tokens":1},{"prompt":[1],"max_new_tokens":1,"other":2}):
            self.assertEqual(c.post("/v1/generate",json=body).status_code,422)
        self.assertEqual(c.post("/v1/generate",content="x",headers={"Content-Type":"application/json"}).status_code,400)
        self.assertEqual(c.post("/v1/generate",content="x"*17000,headers={"Content-Type":"application/json"}).status_code,413)
        self.assertEqual(c.post("/v1/generate",content="x").status_code,415)
        self.assertEqual(c.delete("/v1/requests/no-such-id").status_code,404)

    def test_overload_429(self):
        with patch.object(self.app.state.engine,"submit",side_effect=OverflowError):
            r=self.client.post("/v1/generate",json={"prompt":[1],"max_new_tokens":1})
        self.assertEqual(r.status_code,429)
        self.assertEqual(r.headers["retry-after"],"1")

    def test_independent_concurrent_requests(self):
        jobs=[{"prompt":[i+1,i+2],"max_new_tokens":7} for i in range(6)]
        with ThreadPoolExecutor(max_workers=6) as ex:
            rs=list(ex.map(lambda p:self.client.post("/v1/generate",json=p),jobs))
        for r,j in zip(rs,jobs):
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["tokens"],list(generate_cached(self.model,j["prompt"],7).tokens))
        self.assertEqual(len({r.json()["request_id"] for r in rs}),6)

    def test_failure_no_internal_error_exposed(self):
        with patch.object(self.model,"prefill",side_effect=RuntimeError("private details")):
            r=self.client.post("/v1/generate",json={"prompt":[1],"max_new_tokens":1})
            self.assertEqual(r.status_code,503)
            self.assertNotIn("private details",r.text)
            r=self.client.post("/v1/generate",json={"prompt":[1],"max_new_tokens":1,"stream":True})
            self.assertEqual(r.status_code,200)
            self.assertIn("event: error",r.text)
            self.assertNotIn("private details",r.text)

    def test_cancel_endpoint(self):
        import time
        engine=self.app.state.engine
        original=self.model.decode
        def slow(*a,**kw):
            time.sleep(.01)
            return original(*a,**kw)
        with patch.object(self.model,"decode",side_effect=slow):
            engine.submit("cancel-test",[1],60)
            engine.wait_update("cancel-test",0,1)
            r=self.client.delete("/v1/requests/cancel-test")
            self.assertEqual(r.status_code,200)
            self.assertTrue(r.json()["cancelled"])
            self.assertEqual(engine.wait_update("cancel-test",0,1).status,"cancelled")
            engine.release("cancel-test")
