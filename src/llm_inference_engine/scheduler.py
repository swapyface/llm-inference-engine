"""Single-threaded iteration scheduler with FIFO admission and bounded KV payload."""
from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from math import isfinite

from .model import normalize_ids


@dataclass(frozen=True)
class RequestResult:
    request_id: str
    status: str
    tokens: tuple[int, ...]
    arrival_tick: int
    admitted_tick: int | None
    first_token_tick: int | None
    finished_tick: int | None
    ttft_ms: float | None
    latency_ms: float | None
    error: str | None
    queue_ms: float | None = None
    token_elapsed_ms: tuple[float, ...] = ()


@dataclass
class _Request:
    request_id: str
    prompt: tuple[int, ...]
    new_tokens: int
    cost: int
    arrival_tick: int
    arrival_time: float
    status: str = "queued"
    tokens: list[int] = field(default_factory=list)
    cache: object = None
    admitted_tick: int | None = None
    first_token_tick: int | None = None
    finished_tick: int | None = None
    ttft_ms: float | None = None
    latency_ms: float | None = None
    error: str | None = None
    queue_ms: float | None = None
    token_elapsed_ms: list[float] = field(default_factory=list)

    def snapshot(self):
        return RequestResult(self.request_id, self.status, tuple(self.tokens),
                             self.arrival_tick, self.admitted_tick, self.first_token_tick,
                             self.finished_tick, self.ttft_ms, self.latency_ms, self.error,
                             self.queue_ms, tuple(self.token_elapsed_ms))


class Scheduler:
    """Single-owner synchronous scheduler; submit/cancel between step calls.

    Static drains a cohort before admission; dynamic also waits a bounded
    number of ticks to collect a cohort; continuous admits into freed slots
    every iteration. Prefill is per request; decode is genuinely batched.
    """
    def __init__(self, model, *, policy="continuous", max_batch=4, max_queue=64,
                 max_cache_bytes=16*1024*1024, wait_ticks=2, clock=perf_counter, page_pool=None):
        if policy not in {"static", "dynamic", "continuous"}:
            raise ValueError("unknown scheduling policy")
        if any(type(n) is not int or n < 1 for n in (max_batch, max_queue, max_cache_bytes)):
            raise ValueError("positive integer limits required")
        if type(wait_ticks) is not int or wait_ticks < 0:
            raise ValueError("nonnegative wait ticks required")
        self.model, self.policy = model, policy
        self.max_batch, self.max_queue = max_batch, max_queue
        self.max_cache_bytes, self.wait_ticks = max_cache_bytes, wait_ticks
        if page_pool is not None and (page_pool.model is not model or page_pool.stats().allocated_bytes > max_cache_bytes):
            raise ValueError("page pool must belong to model and fit scheduler budget")
        self.page_pool = page_pool
        self.clock = clock
        self.tick = 0
        self._queued, self._active, self._requests = deque(), {}, {}
        self.allocated_bytes = self.peak_cache_bytes = 0
        self.decode_calls = self.decode_rows = self.prefill_calls = 0
        self.max_decode_batch = 0

    @property
    def pending(self):
        return len(self._queued) + len(self._active)

    def submit(self, request_id, prompt, new_tokens, *, arrival_time=None):
        if not isinstance(request_id, str) or not request_id or request_id in self._requests:
            raise ValueError("nonempty unique request ID required")
        ids = tuple(normalize_ids([prompt], self.model.config)[0].tolist())
        if type(new_tokens) is not int or new_tokens < 1 or len(ids)+new_tokens > self.model.config.max_context:
            raise ValueError("invalid output or context budget")
        c = self.model.config
        cost = 2*c.layers*c.hidden_size*4*(len(ids)+new_tokens-1)
        if self.page_pool is not None and self.page_pool.pages_for(len(ids)+new_tokens-1) > self.page_pool.total_pages:
            raise ValueError("request exceeds page pool capacity")
        if cost > self.max_cache_bytes:
            raise ValueError("request exceeds total cache budget")
        if len(self._queued) >= self.max_queue:
            raise OverflowError("request queue full")
        now = self.clock()
        if arrival_time is not None and (type(arrival_time) not in (int, float)
                or not isfinite(arrival_time) or arrival_time > now):
            raise ValueError("arrival_time must be finite and no later than current clock")
        r = _Request(request_id, ids, new_tokens, cost, self.tick, now if arrival_time is None else arrival_time)
        self._requests[request_id] = r
        self._queued.append(r)
        return r.snapshot()

    def result(self, request_id):
        return self._requests[request_id].snapshot()

    def forget(self, request_id):
        r = self._requests[request_id]
        if r.status in {"queued", "active"}:
            raise ValueError("cannot forget a pending request")
        return self._requests.pop(request_id).snapshot()

    def _finish(self, r, status, *, end_tick, error=None):
        if r.cache is not None:
            if self.page_pool is not None:
                r.cache.close()
                self.allocated_bytes = self.page_pool.stats().active_bytes
            else:
                self.allocated_bytes -= r.cost
            r.cache = None
        self._active.pop(r.request_id, None)
        r.status, r.finished_tick, r.error = status, end_tick, error
        r.latency_ms = (self.clock() - r.arrival_time)*1000

    def cancel(self, request_id):
        r = self._requests[request_id]
        if r.status not in {"queued", "active"}:
            return False
        if r.status == "queued":
            self._queued.remove(r)
        self._finish(r, "cancelled", end_tick=self.tick)
        return True

    def _emit(self, r, token):
        r.tokens.append(int(token))
        r.token_elapsed_ms.append((self.clock()-r.arrival_time)*1000)
        if len(r.tokens) == 1:
            r.first_token_tick = self.tick + 1
            r.ttft_ms = r.token_elapsed_ms[0]
        if len(r.tokens) == r.new_tokens:
            self._finish(r, "completed", end_tick=self.tick+1)

    def _admit(self):
        if self.policy != "continuous" and self._active:
            return
        if self.policy == "dynamic" and self._queued and len(self._queued) < self.max_batch:
            if self.tick - self._queued[0].arrival_tick < self.wait_ticks:
                return
        # Snapshot the available slots: one-token requests cannot cause unbounded
        # extra prefill work in the same iteration.
        for _ in range(self.max_batch-len(self._active)):
            if not self._queued:
                break
            r = self._queued[0]
            if self.page_pool is not None:
                reserved = self.page_pool.try_open(r.prompt, len(r.prompt)+r.new_tokens-1)
                if reserved is None:
                    break
            else:
                reserved = None
                if self.allocated_bytes+r.cost > self.max_cache_bytes:
                    break  # no bypass: preserve FIFO even under memory pressure
            self._queued.popleft()
            r.status, r.admitted_tick = "active", self.tick
            r.queue_ms = (self.clock()-r.arrival_time)*1000
            self._active[r.request_id] = r
            try:
                if reserved is not None:
                    r.cache = reserved
                    self.allocated_bytes = self.page_pool.stats().active_bytes
                else:
                    r.cache = self.model.new_cache(1, len(r.prompt)+r.new_tokens-1, max_bytes=r.cost)
                    self.allocated_bytes += r.cost
                self.peak_cache_bytes = max(self.peak_cache_bytes, self.allocated_bytes)
                self.prefill_calls += 1
                suffix = r.prompt[r.cache.prefix_tokens:] if reserved is not None else r.prompt
                logits = self.model.prefill([suffix], r.cache)
                self._emit(r, logits[0, -1].argmax().item())
            except Exception as exc:
                self._finish(r, "failed", end_tick=self.tick+1, error=type(exc).__name__)

    def step(self):
        """Advance one logical tick; return immutable snapshots of changed requests."""
        changed = {r.request_id: len(r.tokens) for r in (*self._queued, *self._active.values())}
        # Keep cohort semantics by admitting before decoding existing sessions.
        existing = list(self._active.values())
        self._admit()
        if existing:
            self.decode_calls += 1
            self.decode_rows += len(existing)
            self.max_decode_batch = max(self.max_decode_batch, len(existing))
            try:
                ids = [[r.tokens[-1]] for r in existing]
                if len(existing) == 1:
                    logits = self.model.decode(ids, existing[0].cache)
                else:
                    logits = self.model.decode_batch(ids, [r.cache for r in existing])
                tokens = logits[:, -1].argmax(-1).tolist()
                if len(tokens) != len(existing) or any(not 0 <= t < self.model.config.vocab_size for t in tokens):
                    raise RuntimeError("invalid backend batch output")
                for r, token in zip(existing, tokens):
                    self._emit(r, token)
            except Exception as exc:
                for r in existing:
                    if r.status == "active":
                        self._finish(r, "failed", end_tick=self.tick+1, error=type(exc).__name__)
        self.tick += 1
        return tuple(self.result(k) for k, n in changed.items()
                     if len(self._requests[k].tokens) != n or
                     self._requests[k].status in {"failed", "completed"})
