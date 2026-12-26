"""PyTorch execution of the same explicit decoder; optional dependency."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelConfig, checked_weights, normalize_ids
from .cache import KVCache, validate_decode_batch


class TorchDecoder(nn.Module):
    backend = "torch"

    def __init__(self, config: ModelConfig, weights, device="cpu"):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "mps", "cuda"):
            raise ValueError("supported devices: cpu, mps, cuda")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available")
        for key, value in checked_weights(config, weights).items():
            self.register_buffer(key, torch.from_numpy(value).to(self.device))
        self.eval()

    @torch.inference_mode()
    def forward(self, token_ids):
        ids = torch.as_tensor(normalize_ids(token_ids, self.config),
                              device=self.token.device, dtype=torch.long)
        b, t = ids.shape
        h, n = self.config.hidden_size, self.config.heads
        x = self.token[ids] + self.position[:t]
        # A boolean causal mask is shared across batches and heads.
        mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        def get(i, name):
            return getattr(self, f"{i}_{name}")

        for i in range(self.config.layers):
            a = F.layer_norm(x, (h,), get(i, "attention_scale"), get(i, "attention_bias"), 1e-5)
            q, k, v = (z.reshape(b, t, n, h//n).transpose(1, 2)
                       for z in (a @ get(i, "qkv")).chunk(3, dim=-1))
            scores = (q @ k.transpose(-1, -2)) * ((h//n) ** -0.5)
            probs = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
            attended = (probs @ v).transpose(1, 2).reshape(b, t, h)
            x = x + attended @ get(i, "attention_out")
            a = F.layer_norm(x, (h,), get(i, "mlp_scale"), get(i, "mlp_bias"), 1e-5)
            x = x + F.gelu(a @ get(i, "mlp_in"), approximate="tanh") @ get(i, "mlp_out")
        return F.layer_norm(x, (h,), self.final_scale, self.final_bias, 1e-5) @ self.lm_head

    def logits(self, token_ids) -> np.ndarray:
        return self.forward(token_ids).cpu().numpy()

    def next_token(self, ids):
        # item() waits for the device result; end-to-end latency includes the transfer.
        return int(self.forward([ids])[0, -1].argmax().item())

    def new_cache(self, batch_size, capacity, *, max_bytes=None):
        if self.token.dtype != torch.float32:
            raise ValueError("KV cache currently supports float32 weights only")
        return KVCache(self, batch_size, capacity,
                       lambda shape: torch.empty(shape, device=self.token.device, dtype=torch.float32),
                       max_bytes=max_bytes, device=self.token.device)

    def prefill(self, token_ids, cache):
        return self._cached_logits(token_ids, cache, prefill=True)

    def decode(self, token_ids, cache):
        return self._cached_logits(token_ids, cache, prefill=False)

    @torch.inference_mode()
    def _cached_logits(self, token_ids, cache, *, prefill):
        if not isinstance(cache, KVCache) or self.token.dtype != torch.float32:
            raise ValueError("expected a float32 KVCache")
        validated = normalize_ids(token_ids, self.config)
        start, end = cache._validate(self, validated.shape, prefill=prefill, device=self.token.device)
        ids = torch.as_tensor(validated, device=self.token.device, dtype=torch.long)
        b, t = ids.shape
        h, n = self.config.hidden_size, self.config.heads
        x = self.token[ids] + self.position[start:end]
        mask = (torch.arange(end, device=x.device)[None, :] >
                torch.arange(start, end, device=x.device)[:, None]) if prefill else None

        def get(i, name):
            return getattr(self, f"{i}_{name}")

        for i in range(self.config.layers):
            a = F.layer_norm(x, (h,), get(i, "attention_scale"), get(i, "attention_bias"), 1e-5)
            q, k, v = (z.reshape(b, t, n, h//n).transpose(1, 2)
                       for z in (a @ get(i, "qkv")).chunk(3, dim=-1))
            keys, values = cache._layers[i]
            keys[:, :, start:end, :] = k
            values[:, :, start:end, :] = v
            scores = (q @ keys[:, :, :end, :].transpose(-1, -2)) * ((h//n)**-0.5)
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            attended = (scores.softmax(dim=-1) @ values[:, :, :end, :]).transpose(1, 2).reshape(b, t, h)
            x = x + attended @ get(i, "attention_out")
            a = F.layer_norm(x, (h,), get(i, "mlp_scale"), get(i, "mlp_bias"), 1e-5)
            x = x + F.gelu(a @ get(i, "mlp_in"), approximate="tanh") @ get(i, "mlp_out")
        logits = F.layer_norm(x, (h,), self.final_scale, self.final_bias, 1e-5) @ self.lm_head
        cache._commit(end)
        return logits

    @torch.inference_mode()
    def decode_batch(self, token_ids, caches):
        if self.token.dtype != torch.float32:
            raise ValueError("KV cache currently supports float32 weights only")
        ids = normalize_ids(token_ids, self.config)
        caches, positions = validate_decode_batch(self, ids, caches, self.token.device)
        b = len(caches)
        h, n = self.config.hidden_size, self.config.heads
        end = max(positions) + 1
        ids = torch.as_tensor(ids, device=self.token.device, dtype=torch.long)
        pos_ids = torch.tensor(positions, device=ids.device)
        x = self.token[ids] + self.position[pos_ids, None, :]
        mask = torch.arange(end, device=x.device)[None, None, None, :] > pos_ids[:, None, None, None]
        def get(i, name):
            return getattr(self, f"{i}_{name}")
        for i in range(self.config.layers):
            a = F.layer_norm(x, (h,), get(i, "attention_scale"), get(i, "attention_bias"), 1e-5)
            q, k, v = (z.reshape(b, 1, n, h//n).transpose(1, 2)
                       for z in (a @ get(i, "qkv")).chunk(3, dim=-1))
            keys = torch.zeros((b, n, end, h//n), device=x.device, dtype=x.dtype)
            values = torch.zeros_like(keys)
            for row, (cache, pos) in enumerate(zip(caches, positions)):
                ck, cv = cache._layers[i]
                ck[0, :, pos:pos+1] = k[row]
                cv[0, :, pos:pos+1] = v[row]
                keys[row, :, :pos+1] = ck[0, :, :pos+1]
                values[row, :, :pos+1] = cv[0, :, :pos+1]
            scores = (q @ keys.transpose(-1, -2)) * ((h//n)**-0.5)
            attended = (scores.masked_fill(mask, float("-inf")).softmax(dim=-1) @ values).transpose(1, 2).reshape(b, 1, h)
            x = x + attended @ get(i, "attention_out")
            a = F.layer_norm(x, (h,), get(i, "mlp_scale"), get(i, "mlp_bias"), 1e-5)
            x = x + F.gelu(a @ get(i, "mlp_in"), approximate="tanh") @ get(i, "mlp_out")
        logits = F.layer_norm(x, (h,), self.final_scale, self.final_bias, 1e-5) @ self.lm_head
        for cache, pos in zip(caches, positions):
            cache._commit(pos + 1)
        return logits
