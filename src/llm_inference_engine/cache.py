"""Bounded per-session KV state for the synthetic float32 decoder."""
from typing import Callable, Any


class KVCache:
    """Fixed-capacity, model-owned state. One caller and fixed batch size.

    The cursor is committed only after every layer returns successfully.
    Entries beyond the cursor are uninitialized or uncommitted and never read.
    """
    __slots__ = ("_owner", "_batch", "_capacity", "_position", "_layers", "_bytes_per_token", "_device")

    def __init__(self, owner, batch_size: int, capacity: int, allocate: Callable[[tuple], Any],
                 *, max_bytes: int | None = None, device="cpu"):
        cfg = owner.config
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch size must be a positive integer")
        if type(capacity) is not int or not 1 <= capacity <= cfg.max_context:
            raise ValueError("cache capacity must be within model context")
        self._bytes_per_token = 2 * cfg.layers * batch_size * cfg.hidden_size * 4
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("cache byte budget must be a nonnegative integer")
        if max_bytes is not None and capacity * self._bytes_per_token > max_bytes:
            raise ValueError("cache allocation exceeds byte budget")
        self._owner = owner
        self._batch = batch_size
        self._capacity = capacity
        self._device = str(device)
        self._position = 0
        shape = (batch_size, cfg.heads, capacity, cfg.hidden_size // cfg.heads)
        self._layers = tuple((allocate(shape), allocate(shape)) for _ in range(cfg.layers))

    @property
    def batch_size(self):
        return self._batch

    @property
    def capacity(self):
        return self._capacity

    @property
    def position(self):
        return self._position

    @property
    def allocated_bytes(self):
        return self._capacity * self._bytes_per_token

    @property
    def used_bytes(self):
        return self._position * self._bytes_per_token

    def _validate(self, owner, shape, *, prefill, device):
        if self._owner is not owner or self._device != str(device):
            raise ValueError("cache belongs to a different model or device")
        batch, length = shape
        if batch != self._batch:
            raise ValueError("cache batch mismatch")
        if prefill and self._position != 0:
            raise ValueError("prefill requires an empty cache")
        if not prefill and (self._position == 0 or length != 1):
            raise ValueError("decode requires a prefilled cache and one token per sequence")
        if self._position + length > self._capacity:
            raise ValueError("cache capacity exceeded")
        return self._position, self._position + length

    def _validate_tokens(self, ids, *, prefill):
        pass

    def _write_layer(self, layer, start, end, k, v):
        keys, values = self._layers[layer]
        keys[:, :, start:end, :] = k
        values[:, :, start:end, :] = v

    def _read_layer(self, layer, end):
        keys, values = self._layers[layer]
        return keys[:, :, :end, :], values[:, :, :end, :]

    def _commit(self, end):
        self._position = end


def validate_decode_batch(owner, ids, caches, device):
    """Validate the entire ragged decode batch before any cache writes."""
    caches = tuple(caches)
    if len(caches) != len(ids) or ids.shape[1] != 1:
        raise ValueError("one single-token row per cache required")
    if len({id(c) for c in caches}) != len(caches):
        raise ValueError("duplicate cache in decode batch")
    if not all(isinstance(c, KVCache) for c in caches):
        raise ValueError("expected KVCache instances")
    positions = [c._validate(owner, (1, 1), prefill=False, device=device)[0] for c in caches]
    for cache, row in zip(caches, ids):
        cache._validate_tokens(row[None, :], prefill=False)
    return caches, positions
