"""Greedy generation with measured per-token completion times."""
from dataclasses import dataclass
from time import perf_counter

from .model import normalize_ids


@dataclass(frozen=True)
class Generation:
    tokens: tuple[int, ...]
    elapsed_ms: float
    ttft_ms: float
    tpot_ms: float | None
    token_elapsed_ms: tuple[float, ...]


def generate(model, prompt, new_tokens):
    ids = normalize_ids([prompt], model.config)[0].tolist()
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError("new_tokens must be a positive integer")
    if len(ids) + new_tokens > model.config.max_context:
        raise ValueError("prompt plus generation exceeds context")
    result, times = [], []
    start = perf_counter()
    for _ in range(new_tokens):
        token = model.next_token(ids)
        if type(token) is not int or not 0 <= token < model.config.vocab_size:
            raise RuntimeError("backend emitted an invalid token")
        ids.append(token)
        result.append(token)
        times.append((perf_counter() - start)*1000)
    elapsed = (perf_counter() - start)*1000
    return Generation(tuple(result), elapsed, times[0],
                      (times[-1]-times[0])/(len(times)-1) if len(times)>1 else None,
                      tuple(times))


@dataclass(frozen=True)
class CachedGeneration(Generation):
    cache_allocated_bytes: int
    cache_used_bytes: int
    cache_tokens: int
    prefill_ms: float


def generate_cached(model, prompt, new_tokens, *, max_cache_bytes=None):
    ids = normalize_ids([prompt], model.config)[0].tolist()
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError("new_tokens must be a positive integer")
    if len(ids) + new_tokens > model.config.max_context:
        raise ValueError("prompt plus generation exceeds context")
    result, times = [], []
    start = perf_counter()
    # Last sampled token is not fed back unless another prediction is requested.
    cache = model.new_cache(1, len(ids) + new_tokens - 1, max_bytes=max_cache_bytes)
    before_prefill = perf_counter()
    for i in range(new_tokens):
        logits = model.prefill([ids], cache) if i == 0 else model.decode([[result[-1]]], cache)
        token = int(logits[0, -1].argmax().item())
        if not 0 <= token < model.config.vocab_size:
            raise RuntimeError("backend emitted an invalid token")
        result.append(token)
        now = perf_counter()
        times.append((now - start)*1000)
        if i == 0:
            prefill_ms = (now - before_prefill)*1000
    elapsed = (perf_counter() - start)*1000
    return CachedGeneration(tuple(result), elapsed, times[0],
                            (times[-1]-times[0])/(len(times)-1) if len(times)>1 else None,
                            tuple(times), cache.allocated_bytes, cache.used_bytes,
                            cache.position, prefill_ms)
