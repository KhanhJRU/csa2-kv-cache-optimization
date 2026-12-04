"""Analytic KV-cache accounting, following the three factors of DeepSeek-V4.1 §2.3 & §2.4.4.

M(N) = native dense layers + per-layer local windows
       + sum over Full layers l of floor(N / m_l) x (main entry bytes + indexer-K bytes).

Layer-wise compression reduces how many layers own entries (only Full layers),
sequence-wise compression divides each Full layer's entry count by m_l, and
entry-wise compression (latent_dim, FP8, or §2.4.4 FP4 E2M1 + E4M3/16ch) shrinks
the bytes of one entry.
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


def effective_quant(cfg):
    quant = getattr(cfg, "kv_quant", None)
    if quant is not None:
        return quant
    return "fp8" if getattr(cfg, "kv_fp8", False) else "none"


def effective_layer_m(cfg):
    modes = tuple(cfg.layer_modes)
    layer_m = getattr(cfg, "layer_m", None)
    if layer_m is not None:
        return tuple(layer_m)
    return (cfg.m,) * len(modes)


def entry_bytes(cfg, shape=QwenShape(), dtype_bytes=2):
    """Bytes of one global entry: main KV (or latent) plus its indexer key."""
    width = cfg.latent_dim or 2 * shape.kv_heads * shape.head_dim
    quant = effective_quant(cfg)
    if quant == "fp4":
        if width % 2 != 0:
            raise ValueError(f"FP4 E2M1 packing requires an even entry width, got {width}.")
        block = 16 if width % 16 == 0 else width
        # 2 E2M1 nibbles per uint8 byte + 1 E4M3 (1-byte) scale per 16 channels (§2.4.4).
        main = (width // 2) + (width // block)
    elif quant == "fp8":
        block = 128 if width % 128 == 0 else width
        main = width + 4 * (width // block)  # uint8 payload + FP32 scale per block
    else:
        main = width * dtype_bytes
    return main, cfg.index_dim * dtype_bytes


def kv_breakdown(cfg, n_tokens, shape=QwenShape(), dtype_bytes=2, batch=1):
    """Byte counts by component for one request of n_tokens (batch rows multiply)."""
    per_token_layer = 2 * shape.kv_heads * shape.head_dim * dtype_bytes
    modes = tuple(cfg.layer_modes)
    ms = effective_layer_m(cfg)
    unmodified_layers = shape.layers - len(modes)
    native_adapted = sum(mode == "native" for mode in modes)
    main, index = entry_bytes(cfg, shape, dtype_bytes)

    local_windows = 0
    global_main = 0
    global_indexer_k = 0
    for mode, m_l in zip(modes, ms):
        if mode == "native":
            continue
        cap = cfg.window + m_l - 1
        local_windows += min(n_tokens, cap) * per_token_layer
        if mode == "full":
            entries = n_tokens // m_l
            global_main += entries * main
            global_indexer_k += entries * index

    parts = {
        "native_dense": (unmodified_layers + native_adapted) * n_tokens * per_token_layer,
        "local_windows": local_windows,
        "global_main": global_main,
        "global_indexer_k": global_indexer_k,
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
    ms = effective_layer_m(cfg)
    main, index = entry_bytes(cfg, shape, dtype_bytes)
    native_layers = (shape.layers - len(modes)) + sum(mode == "native" for mode in modes)
    global_rate = sum((main + index) / m_l for mode, m_l in zip(modes, ms) if mode == "full")
    return native_layers * per_token_layer + global_rate


def max_tokens_in_budget(cfg, budget_bytes, shape=QwenShape(), dtype_bytes=2):
    """Largest context (summed over a batch) whose cache fits a byte budget."""
    per = asymptotic_bytes_per_token(cfg, shape, dtype_bytes)
    modes = tuple(cfg.layer_modes)
    ms = effective_layer_m(cfg)
    per_token_layer = 2 * shape.kv_heads * shape.head_dim * dtype_bytes
    fixed = sum(
        (cfg.window + m_l - 1) * per_token_layer
        for mode, m_l in zip(modes, ms)
        if mode != "native"
    )
    return max(0, int((budget_bytes - fixed) / per)) if per > 0 else 0
