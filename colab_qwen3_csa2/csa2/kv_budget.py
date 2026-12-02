"""Analytic KV-cache accounting, following the three factors of DeepSeek-V4.1 §2.3.

M(N) = native dense layers + per-layer local windows
       + sum over Full layers of floor(N/m) x (main entry bytes + indexer-K bytes).

Layer-wise compression reduces how many layers own entries (only Full layers),
sequence-wise compression divides the entry count by m, and entry-wise
compression (latent_dim, FP8) shrinks the bytes of one entry.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class QwenShape:
    layers: int = 28
    kv_heads: int = 8
    head_dim: int = 128

    @classmethod
    def from_config(cls, config):
        return cls(config.num_hidden_layers, config.num_key_value_heads,
                   getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)


def entry_bytes(cfg, shape=QwenShape(), dtype_bytes=2):
    """Bytes of one global entry: main KV (or latent) plus its indexer key."""
    width = cfg.latent_dim or 2 * shape.kv_heads * shape.head_dim
    if cfg.kv_fp8:
        block = 128 if width % 128 == 0 else width
        main = width + 4 * (width // block)  # uint8 payload + FP32 scale per block
    else:
        main = width * dtype_bytes
    return main, cfg.index_dim * dtype_bytes


def kv_breakdown(cfg, n_tokens, shape=QwenShape(), dtype_bytes=2, batch=1):
    """Byte counts by component for one request of n_tokens (batch rows multiply)."""
    per_token_layer = 2 * shape.kv_heads * shape.head_dim * dtype_bytes
    modes = tuple(cfg.layer_modes)
    native_layers = shape.layers - len(modes)
    full_layers = sum(mode == "full" for mode in modes)
    cap = cfg.window + cfg.m - 1
    main, index = entry_bytes(cfg, shape, dtype_bytes)
    entries = n_tokens // cfg.m
    parts = {
        "native_dense": native_layers * n_tokens * per_token_layer,
        "local_windows": len(modes) * min(n_tokens, cap) * per_token_layer if modes else 0,
        "global_main": full_layers * entries * main,
        "global_indexer_k": full_layers * entries * index,
    }
    parts = {key: value * batch for key, value in parts.items()}
    parts["total"] = sum(parts.values())
    parts["native_reference"] = shape.layers * n_tokens * per_token_layer * batch
    parts["compression_ratio"] = parts["native_reference"] / parts["total"] if parts["total"] else None
    parts["saving_fraction"] = 1 - parts["total"] / parts["native_reference"] if n_tokens else None
    return parts


def asymptotic_bytes_per_token(cfg, shape=QwenShape(), dtype_bytes=2):
    """Bytes added per extra token once windows are full (DeepSeek's headline unit)."""
    per_token_layer = 2 * shape.kv_heads * shape.head_dim * dtype_bytes
    modes = tuple(cfg.layer_modes)
    main, index = entry_bytes(cfg, shape, dtype_bytes)
    full_layers = sum(mode == "full" for mode in modes)
    return (shape.layers - len(modes)) * per_token_layer + full_layers * (main + index) / cfg.m


def max_tokens_in_budget(cfg, budget_bytes, shape=QwenShape(), dtype_bytes=2):
    """Largest context (summed over a batch) whose cache fits a byte budget."""
    per = asymptotic_bytes_per_token(cfg, shape, dtype_bytes)
    modes = tuple(cfg.layer_modes)
    fixed = len(modes) * (cfg.window + cfg.m - 1) * 2 * shape.kv_heads * shape.head_dim * dtype_bytes
    return max(0, int((budget_bytes - fixed) / per))
