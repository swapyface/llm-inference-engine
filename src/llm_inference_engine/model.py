"""Shared reference weights and an explicit decoder-only NumPy implementation."""
from dataclasses import dataclass
import hashlib

import numpy as np

from .cache import KVCache, validate_decode_batch


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 128
    max_context: int = 128
    hidden_size: int = 64
    heads: int = 4
    layers: int = 2
    intermediate_size: int = 128

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in self.__dict__.values()):
            raise ValueError("configuration dimensions must be positive integers")
        if self.vocab_size < 2 or self.hidden_size % self.heads:
            raise ValueError("vocabulary >= 2 and hidden size divisible by heads required")


def initialize(config: ModelConfig, seed: int = 42) -> dict[str, np.ndarray]:
    """Deterministic, untrained float32 weights; no downloaded model."""
    rng = np.random.default_rng(seed)
    h, f = config.hidden_size, config.intermediate_size

    def normal(shape):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(0.02)).astype(np.float32)

    weights = {
        "token": normal((config.vocab_size, h)),
        "position": normal((config.max_context, h)),
        "final_scale": np.ones(h, np.float32),
        "final_bias": np.zeros(h, np.float32),
        "lm_head": normal((h, config.vocab_size)),
    }
    for i in range(config.layers):
        for name, shape in (("qkv", (h, 3*h)), ("attention_out", (h, h)),
                            ("mlp_in", (h, f)), ("mlp_out", (f, h))):
            weights[f"{i}_{name}"] = normal(shape)
        for name in ("attention", "mlp"):
            weights[f"{i}_{name}_scale"] = np.ones(h, np.float32)
            weights[f"{i}_{name}_bias"] = np.zeros(h, np.float32)
    return weights


def weight_digest(weights):
    digest = hashlib.sha256()
    for key in sorted(weights):
        value = np.asarray(weights[key], dtype="<f4", order="C")
        digest.update(key.encode("ascii") + b"\0")
        digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def checked_weights(config, weights):
    expected = initialize(config, 0)
    if set(expected) != set(weights):
        raise ValueError("weight names do not match configuration")
    result = {}
    for key, shape in expected.items():
        value = np.asarray(weights[key])
        if value.shape != shape.shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"invalid weight: {key}")
        result[key] = value.copy()
    return result


def normalize_ids(token_ids, config):
    x = np.asarray(token_ids)
    if x.ndim != 2 or x.shape[0] < 1 or not 1 <= x.shape[1] <= config.max_context:
        raise ValueError("token IDs must be a nonempty [batch, sequence] within context")
    if x.dtype.kind not in ("i", "u") or np.any(x < 0) or np.any(x >= config.vocab_size):
        raise ValueError("integer token IDs must be within vocabulary")
    return x.astype(np.int64, copy=False)


def layer_norm(x, scale, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + np.float32(1e-5)) * scale + bias


def gelu(x):
    return np.float32(0.5) * x * (np.float32(1) + np.tanh(np.float32(np.sqrt(2/np.pi)) *
            (x + np.float32(0.044715) * x**3)))


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def causal_attention(q, k, v):
    """Shapes [batch, heads, sequence, head_dim]. Never attend to future tokens."""
    scores = (q @ k.swapaxes(-1, -2)) * np.float32(q.shape[-1] ** -0.5)
    mask = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    return softmax(scores) @ v


class NumpyDecoder:
    backend = "numpy"
    device = "cpu"

    def __init__(self, config: ModelConfig, weights):
        self.config = config
        self.weights = checked_weights(config, weights)

    def logits(self, token_ids):
        ids = normalize_ids(token_ids, self.config)
        b, t = ids.shape
        h, n = self.config.hidden_size, self.config.heads
        w = self.weights
        x = w["token"][ids] + w["position"][:t]
        for i in range(self.config.layers):
            a = layer_norm(x, w[f"{i}_attention_scale"], w[f"{i}_attention_bias"])
            q, k, v = np.split(a @ w[f"{i}_qkv"], 3, axis=-1)
            q, k, v = (z.reshape(b, t, n, h//n).transpose(0, 2, 1, 3) for z in (q, k, v))
            attended = causal_attention(q, k, v).transpose(0, 2, 1, 3).reshape(b, t, h)
            x = x + attended @ w[f"{i}_attention_out"]
            a = layer_norm(x, w[f"{i}_mlp_scale"], w[f"{i}_mlp_bias"])
            x = x + gelu(a @ w[f"{i}_mlp_in"]) @ w[f"{i}_mlp_out"]
        return layer_norm(x, w["final_scale"], w["final_bias"]) @ w["lm_head"]

    def next_token(self, ids):
        return int(self.logits([ids])[0, -1].argmax())

    def new_cache(self, batch_size, capacity, *, max_bytes=None):
        return KVCache(self, batch_size, capacity, lambda shape: np.empty(shape, np.float32),
                       max_bytes=max_bytes, device=self.device)

    def prefill(self, token_ids, cache):
        """Populate an empty session; returns logits for every input token."""
        return self._cached_logits(token_ids, cache, prefill=True)

    def decode(self, token_ids, cache):
        """Append exactly one token per sequence; returns only new logits."""
        return self._cached_logits(token_ids, cache, prefill=False)

    def _cached_logits(self, token_ids, cache, *, prefill):
        if not isinstance(cache, KVCache):
            raise ValueError("expected a KVCache")
        ids = normalize_ids(token_ids, self.config)
        b, t = ids.shape
        start, end = cache._validate(self, ids.shape, prefill=prefill, device=self.device)
        h, n = self.config.hidden_size, self.config.heads
        w = self.weights
        x = w["token"][ids] + w["position"][start:end]
        mask = np.arange(end)[None, :] > np.arange(start, end)[:, None] if prefill else None
        for i in range(self.config.layers):
            a = layer_norm(x, w[f"{i}_attention_scale"], w[f"{i}_attention_bias"])
            q, k, v = np.split(a @ w[f"{i}_qkv"], 3, axis=-1)
            q, k, v = (z.reshape(b, t, n, h//n).transpose(0, 2, 1, 3) for z in (q, k, v))
            keys, values = cache._layers[i]
            keys[:, :, start:end, :] = k
            values[:, :, start:end, :] = v
            scores = (q @ keys[:, :, :end, :].swapaxes(-1, -2)) * np.float32((h//n)**-0.5)
            if mask is not None:
                scores = np.where(mask, -np.inf, scores)
            attended = (softmax(scores) @ values[:, :, :end, :]).transpose(0, 2, 1, 3).reshape(b, t, h)
            x = x + attended @ w[f"{i}_attention_out"]
            a = layer_norm(x, w[f"{i}_mlp_scale"], w[f"{i}_mlp_bias"])
            x = x + gelu(a @ w[f"{i}_mlp_in"]) @ w[f"{i}_mlp_out"]
        logits = layer_norm(x, w["final_scale"], w["final_bias"]) @ w["lm_head"]
        cache._commit(end)
        return logits

    def decode_batch(self, token_ids, caches):
        """One batched decode step over independent, possibly ragged sessions."""
        ids = normalize_ids(token_ids, self.config)
        caches, positions = validate_decode_batch(self, ids, caches, self.device)
        b = len(caches)
        h, n = self.config.hidden_size, self.config.heads
        end = max(positions) + 1
        w = self.weights
        x = w["token"][ids] + w["position"][positions, None, :]
        mask = np.arange(end)[None, None, None, :] > np.asarray(positions)[:, None, None, None]
        for i in range(self.config.layers):
            a = layer_norm(x, w[f"{i}_attention_scale"], w[f"{i}_attention_bias"])
            q, k, v = np.split(a @ w[f"{i}_qkv"], 3, axis=-1)
            q, k, v = (z.reshape(b, 1, n, h//n).transpose(0, 2, 1, 3) for z in (q, k, v))
            keys = np.zeros((b, n, end, h//n), np.float32)
            values = np.zeros_like(keys)
            for row, (cache, pos) in enumerate(zip(caches, positions)):
                ck, cv = cache._layers[i]
                ck[0, :, pos:pos+1] = k[row]
                cv[0, :, pos:pos+1] = v[row]
                keys[row, :, :pos+1] = ck[0, :, :pos+1]
                values[row, :, :pos+1] = cv[0, :, :pos+1]
            scores = (q @ keys.swapaxes(-1, -2)) * np.float32((h//n)**-0.5)
            attended = (softmax(np.where(mask, -np.inf, scores)) @ values).transpose(0, 2, 1, 3).reshape(b, 1, h)
            x = x + attended @ w[f"{i}_attention_out"]
            a = layer_norm(x, w[f"{i}_mlp_scale"], w[f"{i}_mlp_bias"])
            x = x + gelu(a @ w[f"{i}_mlp_in"]) @ w[f"{i}_mlp_out"]
        logits = layer_norm(x, w["final_scale"], w["final_bias"]) @ w["lm_head"]
        for cache, pos in zip(caches, positions):
            cache._commit(pos + 1)
        return logits
