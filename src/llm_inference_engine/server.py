"""Local experimental JSON/SSE API for synthetic integer token IDs."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from . import __version__
from .load_benchmark import model_for
from .model import ModelConfig, initialize
from .service import Engine, TERMINAL

MAX_BODY=16*1024


async def _payload(request, config):
    if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
        raise HTTPException(415,"application/json required")
    body=bytearray()
    async for chunk in request.stream():
        if len(body)+len(chunk)>MAX_BODY:
            raise HTTPException(413,"request body exceeds limit")
        body.extend(chunk)
    try:
        value=json.loads(body)
    except (ValueError,UnicodeError,RecursionError):
        raise HTTPException(400,"invalid JSON")
    if not isinstance(value,dict) or not {"prompt","max_new_tokens"}<=value.keys() or value.keys()-{"prompt","max_new_tokens","stream"}:
        raise HTTPException(422,"expected prompt, max_new_tokens, optional stream")
    prompt,n,stream=value["prompt"],value["max_new_tokens"],value.get("stream",False)
    if (not isinstance(prompt,list) or not prompt or len(prompt)>config.max_context or
        any(type(t) is not int or not 0<=t<config.vocab_size for t in prompt) or
        type(n) is not int or n<1 or len(prompt)+n>config.max_context or type(stream) is not bool):
        raise HTTPException(422,"invalid token IDs, stream flag or context/output budget")
    return prompt,n,stream


def _event(name,data):
    return f"event: {name}\ndata: {json.dumps(data,separators=(',',':'),allow_nan=False)}\n\n"


def _result(r):
    return {"request_id":r.request_id,"status":r.status,"tokens":list(r.tokens),
            "ttft_ms":r.ttft_ms,"latency_ms":r.latency_ms,"queue_ms":r.queue_ms}


def create_app(*, backend="numpy", cache_mode="paged", max_batch=4, max_queue=16,
               budget_bytes=512*1024, timeout_s=15., seed=42, model=None):
    """One model and scheduler per process; local/trusted clients only."""
    @asynccontextmanager
    async def lifespan(app):
        cfg=ModelConfig()
        runtime=model if model is not None else model_for(backend,cfg,initialize(cfg,seed))
        app.state.engine=Engine(runtime,max_batch=max_batch,max_queue=max_queue,budget_bytes=budget_bytes,
                                cache_mode=cache_mode,timeout_s=timeout_s)
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.engine.close)

    app=FastAPI(title="Experimental token inference API",version=__version__,lifespan=lifespan,
                docs_url=None,redoc_url=None,openapi_url=None)

    @app.get("/healthz")
    async def health():
        return {"status":"ok","version":__version__}

    @app.get("/readyz")
    async def ready(request:Request):
        ready=await asyncio.to_thread(request.app.state.engine.ready)
        return JSONResponse({"ready":ready},status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics(request:Request):
        data=await asyncio.to_thread(request.app.state.engine.metrics)
        return Response(data,media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.delete("/v1/requests/{request_id}")
    async def cancel(request_id:str,request:Request):
        try:
            cancelled=await asyncio.to_thread(request.app.state.engine.cancel,request_id)
        except KeyError:
            raise HTTPException(404,"request not found")
        return {"request_id":request_id,"cancelled":cancelled}

    @app.post("/v1/generate")
    async def generate(request:Request):
        engine=request.app.state.engine
        prompt,n,stream=await _payload(request,engine.model.config)
        rid=uuid4().hex
        # Shield submission so cancellation cannot abandon a successful thread
        # submission before the handler can release it.
        submit=asyncio.create_task(asyncio.to_thread(engine.submit,rid,prompt,n))
        try:
            await asyncio.shield(submit)
        except asyncio.CancelledError:
            def cleanup(task):
                try:
                    task.result()
                except (Exception,asyncio.CancelledError):
                    return
                asyncio.create_task(asyncio.to_thread(engine.release,rid))
            submit.add_done_callback(cleanup)
            raise
        except OverflowError:
            raise HTTPException(429,"request queue full",headers={"Retry-After":"1"})
        except ValueError:
            raise HTTPException(422,"request exceeds engine limits")
        except RuntimeError:
            raise HTTPException(503,"engine unavailable")
        headers={"X-Request-ID":rid,"Cache-Control":"no-store"}
        if stream:
            async def events():
                cursor=0
                try:
                    yield _event("start",{"request_id":rid})
                    while True:
                        if await request.is_disconnected():
                            return
                        r=await asyncio.to_thread(engine.wait_update,rid,cursor)
                        if r is None:
                            return
                        for token in r.tokens[cursor:]:
                            yield _event("token",{"request_id":rid,"index":cursor,"token":token})
                            cursor+=1
                        if r.status in TERMINAL:
                            name="done" if r.status=="completed" else "error"
                            yield _event(name,_result(r))
                            return
                finally:
                    await asyncio.shield(asyncio.to_thread(engine.release,rid))
            return StreamingResponse(events(),media_type="text/event-stream",
                                     headers={**headers,"X-Accel-Buffering":"no"},
                                     background=BackgroundTask(engine.release,rid))
        try:
            cursor=0
            while True:
                if await request.is_disconnected():
                    return Response(status_code=499)
                r=await asyncio.to_thread(engine.wait_update,rid,cursor)
                if r is None:
                    raise HTTPException(503,"request unavailable")
                cursor=len(r.tokens)
                if r.status in TERMINAL:
                    code={"completed":200,"cancelled":409,"timed_out":504,"failed":503}[r.status]
                    return JSONResponse(_result(r),status_code=code,headers=headers)
        finally:
            await asyncio.shield(asyncio.to_thread(engine.release,rid))
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--backend",choices=("numpy","torch"),default="numpy")
    p.add_argument("--cache-mode",choices=("contiguous","paged","paged_prefix"),default="paged")
    p.add_argument("--max-batch",type=int,default=4)
    p.add_argument("--max-queue",type=int,default=16)
    p.add_argument("--budget-kib",type=int,default=512)
    p.add_argument("--timeout-s",type=float,default=15.)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    import uvicorn
    uvicorn.run(create_app(backend=a.backend,cache_mode=a.cache_mode,max_batch=a.max_batch,max_queue=a.max_queue,
                           budget_bytes=a.budget_kib*1024,timeout_s=a.timeout_s,seed=a.seed),
                host=a.host,port=a.port,workers=1,limit_concurrency=a.max_batch+a.max_queue+16,
                timeout_keep_alive=5,timeout_graceful_shutdown=20)


if __name__=="__main__":
    main()
