"""Socket-level smoke tests for a running default-seed service/container."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from llm_inference_engine.generation import generate_cached
from llm_inference_engine.model import ModelConfig,NumpyDecoder,initialize


def run(base):
    base=base.rstrip("/")
    def send(path,payload=None,method=None):
        headers={"Content-Type":"application/json"} if payload is not None else {}
        body=json.dumps(payload).encode() if payload is not None else None
        return urlopen(Request(base+path,data=body,headers=headers,method=method),timeout=10)
    end=time.monotonic()+45
    while True:
        try:
            with send("/readyz") as r:
                assert json.load(r)["ready"]
            break
        except OSError:
            # Docker can accept a TCP connection while the app is still
            # starting, then reset it before Uvicorn begins listening.
            if time.monotonic()>=end:
                raise
            time.sleep(.25)
    cfg=ModelConfig();model=NumpyDecoder(cfg,initialize(cfg))
    jobs=[{"prompt":[i+1,2,3],"max_new_tokens":8} for i in range(8)]
    def generate(job):
        with send("/v1/generate",job) as r:
            data=json.load(r)
            assert data["request_id"]==r.headers["X-Request-ID"]
            assert data["status"]=="completed"
            assert data["tokens"]==list(generate_cached(model,job["prompt"],job["max_new_tokens"]).tokens)
        return data["request_id"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        ids=list(ex.map(generate,jobs))
    assert len(set(ids))==8
    with send("/v1/generate",{**jobs[0],"stream":True}) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        events=[json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: ")]
        assert events[0]["request_id"]==r.headers["X-Request-ID"]
        assert events[-1]["status"]=="completed"
        assert [d["token"] for d in events[1:-1]]==list(generate_cached(model,jobs[0]["prompt"],8).tokens)
    # Close a real streaming connection after the initial event. The worker
    # may complete before the disconnect is observed; both paths must clean up.
    with send("/v1/generate",{"prompt":[1,2,3],"max_new_tokens":100,"stream":True}) as r:
        assert r.readline().decode().strip()=="event: start"
    try:
        with send("/v1/generate",{"prompt":[-1],"max_new_tokens":1}):
            raise AssertionError("invalid input accepted")
    except HTTPError as e:
        assert e.code==422
    end=time.monotonic()+10
    while True:
        with send("/metrics") as r:
            metrics=r.read().decode()
        if "inference_live_requests 0\n" in metrics and "inference_active_kv_bytes 0\n" in metrics:
            break
        if time.monotonic()>=end:
            raise AssertionError("request or cache state did not clean up")
        time.sleep(.05)
    assert "inference_ttft_seconds_count " in metrics
    assert "inference_output_tokens_total " in metrics
    print("HTTP smoke passed: 8 concurrent JSON requests, SSE output, disconnect cleanup, input and metrics checks.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8000")
    run(p.parse_args().base)
