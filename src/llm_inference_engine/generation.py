"""Uncached greedy generation with measured per-token completion times."""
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
