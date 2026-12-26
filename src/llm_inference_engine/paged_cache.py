"""Fixed-size physical KV pages, immutable full-prefix sharing and LRU eviction."""
from collections import OrderedDict
from dataclasses import dataclass
from math import ceil

import numpy as np

from .cache import KVCache
from .model import normalize_ids


@dataclass(frozen=True)
class PoolStats:
    total_pages: int
    free_pages: int
    active_pages: int
    idle_prefix_pages: int
    active_page_references: int
    indexed_pages: int
    allocated_bytes: int
    active_bytes: int
    resident_bytes: int
    peak_active_bytes: int
    peak_resident_bytes: int
    prefix_hits: int
    reused_tokens: int
    evictions: int
    active_rounding_bytes: int
    peak_rounding_bytes: int


class PagePool:
    """One model/device/trust domain, single owner, fixed physical allocation.

    Reserve all remaining pages at admission (no decode-time OOM or
    preemption). Full committed prefix pages may be shared; partial pages
    remain private. A page is recycled only when neither active nor indexed.
    """
    def __init__(self, model, *, block_size=8, max_bytes=512*1024, prefix_cache=True):
        if type(block_size) is not int or not 1 <= block_size <= model.config.max_context:
            raise ValueError("invalid page size")
        if type(max_bytes) is not int or max_bytes < 1 or type(prefix_cache) is not bool:
            raise ValueError("invalid pool options")
        self.model, self.block_size, self.prefix_cache = model, block_size, prefix_cache
        cfg = model.config
        self.bytes_per_token = 2*cfg.layers*cfg.hidden_size*4
        self.page_bytes = block_size*self.bytes_per_token
        self.total_pages = max_bytes//self.page_bytes
        if not self.total_pages:
            raise ValueError("budget must fit at least one page")
        shape = (self.total_pages, cfg.heads, block_size, cfg.hidden_size//cfg.heads)
        if model.backend == "numpy":
            self.device = "cpu"
            allocate = lambda shape: np.empty(shape, dtype=np.float32)
        elif model.backend == "torch":
            import torch
            if model.token.dtype != torch.float32:
                raise ValueError("float32 model required")
            self.device = str(model.token.device)
            allocate = lambda shape: torch.empty(shape, device=self.device, dtype=torch.float32)
        else:
            raise ValueError("unsupported backend")
        self._layers = tuple((allocate(shape), allocate(shape)) for _ in range(cfg.layers))
        self._free = set(range(self.total_pages))
        self._refs = [0]*self.total_pages
        self._index = OrderedDict()  # exact full token prefix -> page
        self._indexed = set()
        self._peak_active = self._peak_resident = 0
        self.prefix_hits = self.reused_tokens = self.evictions = 0
        self._rounding = self._peak_rounding = 0

    def pages_for(self, capacity):
        if type(capacity) is not int or not 1 <= capacity <= self.model.config.max_context:
            raise ValueError("capacity must be within context")
        return ceil(capacity/self.block_size)

    def _update_peaks(self):
        self._peak_active = max(self._peak_active, sum(r > 0 for r in self._refs))
        self._peak_resident = max(self._peak_resident, self.total_pages-len(self._free))

    def stats(self):
        active = sum(r > 0 for r in self._refs)
        idle = sum(self._refs[p] == 0 for p in self._indexed)
        return PoolStats(self.total_pages, len(self._free), active, idle, sum(self._refs),
                         len(self._index), self.total_pages*self.page_bytes, active*self.page_bytes,
                         (self.total_pages-len(self._free))*self.page_bytes, self._peak_active*self.page_bytes,
                         self._peak_resident*self.page_bytes, self.prefix_hits, self.reused_tokens, self.evictions, self._rounding, self._peak_rounding)

    def _lookup(self, prompt):
        hits = []
        # Always compute at least the final prompt token to obtain next-token logits.
        for end in range(self.block_size, len(prompt), self.block_size):
            key = prompt[:end]
            if key not in self._index:
                break
            hits.append((key, self._index[key]))
        return hits

    def try_open(self, prompt, capacity):
        """Return a reserved session or None under temporary memory pressure.

        Prompt is immutable and bound to the session. No state mutates on
        unsuccessful admission. Prefixes are looked up by exact token tuples.
        """
        prompt = tuple(normalize_ids([prompt], self.model.config)[0].tolist())
        required = self.pages_for(capacity)
        if capacity < len(prompt) or required > self.total_pages:
            raise ValueError("request does not fit pool")
        hits = self._lookup(prompt) if self.prefix_cache else []
        hit_pages = {p for _, p in hits}
        need = required-len(hits)
        victims = [(key, p) for key, p in self._index.items()
                   if self._refs[p] == 0 and p not in hit_pages]
        if need > len(self._free)+len(victims):
            return None
        for key, page in hits:
            self._refs[page] += 1
            self._index.move_to_end(key)
        for key, page in victims[:max(0, need-len(self._free))]:
            del self._index[key]
            self._indexed.remove(page)
            self._free.add(page)
            self.evictions += 1
        private = sorted(self._free)[:need]
        for page in private:
            self._free.remove(page)
            self._refs[page] = 1
        if hits:
            self.prefix_hits += 1
            self.reused_tokens += len(hits)*self.block_size
        self._rounding += required*self.page_bytes-capacity*self.bytes_per_token
        self._peak_rounding = max(self._peak_rounding,self._rounding)
        self._update_peaks()
        return PagedCache(self, prompt, capacity, [p for _, p in hits]+private, len(hits))

    def _publish(self, cache):
        if not self.prefix_cache:
            return
        # Only fully committed prompt blocks; never generated tokens or partial pages.
        for end in range(self.block_size, len(cache.prompt)+1, self.block_size):
            key = cache.prompt[:end]
            if key in self._index:
                self._index.move_to_end(key)
                continue
            page = cache._pages[end//self.block_size-1]
            if page in self._indexed:
                raise RuntimeError("page already indexed with another prefix")
            self._index[key] = page
            self._indexed.add(page)

    def _release(self, cache):
        self._rounding -= cache.allocated_bytes-cache.capacity*self.bytes_per_token
        for page in cache._pages:
            self._refs[page] -= 1
            if self._refs[page] == 0 and page not in self._indexed:
                self._free.add(page)

    def clear_idle(self):
        """Evict idle prefix pages, preserving all active references."""
        for key, page in list(self._index.items()):
            if self._refs[page] == 0:
                del self._index[key]
                self._indexed.remove(page)
                self._free.add(page)
                self.evictions += 1


class PagedCache(KVCache):
    """Single-sequence handle with a logical-to-physical block table."""
    def __init__(self, pool, prompt, capacity, pages, shared):
        self.pool, self.prompt, self._pages = pool, prompt, tuple(pages)
        self._owner, self._device = pool.model, pool.device
        self._batch, self._capacity = 1, capacity
        self._bytes_per_token = pool.bytes_per_token
        self._position = shared*pool.block_size
        self._shared = shared
        self._prefilled = self._closed = False

    @property
    def prefix_tokens(self):
        return self._shared*self.pool.block_size

    @property
    def allocated_bytes(self):
        """Per-handle page footprint (includes shared pages)."""
        return len(self._pages)*self.pool.page_bytes

    @property
    def page_table(self):
        return self._pages

    def _validate(self, owner, shape, *, prefill, device):
        if self._closed or owner is not self._owner or str(device) != self._device:
            raise ValueError("closed cache or wrong model/device")
        batch, length = shape
        if batch != 1 or self.position+length > self.capacity:
            raise ValueError("invalid page cache shape/capacity")
        if prefill:
            if self._prefilled or self.position+length != len(self.prompt):
                raise ValueError("prefill requires exact uncached prompt suffix")
        elif not self._prefilled or length != 1:
            raise ValueError("decode requires completed prefill and one token")
        return self.position, self.position+length

    def _validate_tokens(self, ids, *, prefill):
        if prefill and tuple(ids[0].tolist()) != self.prompt[self.position:]:
            raise ValueError("suffix does not match reserved prompt")

    def _write_layer(self, layer, start, end, k, v):
        if start < self.prefix_tokens:
            raise RuntimeError("shared pages are immutable")
        block = self.pool.block_size
        keys, values = self.pool._layers[layer]
        pos = start
        while pos < end:
            page, offset = self._pages[pos//block], pos%block
            count = min(end-pos, block-offset)
            keys[page:page+1, :, offset:offset+count, :] = k[:, :, pos-start:pos-start+count, :]
            values[page:page+1, :, offset:offset+count, :] = v[:, :, pos-start:pos-start+count, :]
            pos += count

    def _read_layer(self, layer, end):
        block = self.pool.block_size
        keys, values = self.pool._layers[layer]
        pages = self._pages[:ceil(end/block)]
        def gather(x):
            # Physical pages can be nonadjacent. Gather in logical order and
            # trim the uninitialized tail before attention.
            if self._owner.backend == "numpy":
                return x[list(pages)].transpose(1, 0, 2, 3).reshape(1, x.shape[1], -1, x.shape[-1])[:, :, :end, :]
            import torch
            idx = torch.tensor(pages, device=x.device, dtype=torch.long)
            return x.index_select(0, idx).transpose(0, 1).reshape(1, x.shape[1], -1, x.shape[-1])[:, :, :end, :]
        return gather(keys), gather(values)

    def _commit(self, end):
        self._position = end
        if not self._prefilled:
            self._prefilled = True
            self.pool._publish(self)

    def close(self):
        if not self._closed:
            self.pool._release(self)
            self._closed = True
