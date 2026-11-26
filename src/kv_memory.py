"""
kv_memory.py — Công thức tính bộ nhớ KV cache lý thuyết.

Tham chiếu:
- DeepSeek-V4.1-Flash, Phụ lục A — bytes/token formula
- §2.3.1 — Cross-layer reuse memory reduction
"""

from typing import Dict, Optional


def compute_baseline_memory(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_length: int,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """
    Tính bộ nhớ KV cache baseline (full attention, không nén).

    Formula: 2 × L × H_kv × d × b × N

    Returns:
        Dict: total_bytes, bytes_per_token, mib
    """
    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
    total = bytes_per_token * context_length

    return {
        "total_bytes": total,
        "bytes_per_token": bytes_per_token,
        "mib": total / (1024 ** 2),
    }


def compute_csa2_memory(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_length: int,
    m: int = 2,
    K: int = 128,
    n_win: int = 128,
    dtype_bytes: int = 2,
    n_swa_layers: int = 0,
    n_full_layers: Optional[int] = None,
    n_reindex_layers: int = 0,
    n_reuse_layers: Optional[int] = None,
) -> Dict[str, float]:
    """
    Tính bộ nhớ KV cache với CSA2 (mỗi layer giống nhau, không cross-layer).

    Mỗi layer CSA2 lưu:
    - Selected entries: 2 × K × H_kv × d × b (compressed, selected)
    - Window: 2 × n_win × H_kv × d × b (thô)

    Nếu có cross-layer:
    - Full layers: lưu full compressed KV (N/m entries)
    - Reindex: tái sử dụng compressed KV, chỉ lưu indices
    - Reuse: tái sử dụng hoàn toàn

    Returns:
        Dict: total_bytes, bytes_per_token, mib, compression_ratio
    """
    if n_full_layers is None:
        n_full_layers = num_layers - n_swa_layers
    if n_reuse_layers is None:
        n_reuse_layers = num_layers - n_swa_layers - n_full_layers - n_reindex_layers

    n_groups = context_length // m if m > 1 else context_length
    entry_bytes = 2 * num_kv_heads * head_dim * dtype_bytes  # 1 K+V entry
    win_bytes_per_layer = entry_bytes * n_win

    # SWA layers: chỉ window
    swa_total = n_swa_layers * win_bytes_per_layer

    # Full layers: compressed KV + window
    full_total = n_full_layers * (entry_bytes * n_groups + win_bytes_per_layer)

    # Reindex layers: reuse compressed KV, nhưng compute new indices → vẫn cần window
    reindex_total = n_reindex_layers * (K * 4 + win_bytes_per_layer)  # indices + window

    # Reuse layers: KHÔNG lưu KV, chỉ window
    reuse_total = n_reuse_layers * win_bytes_per_layer

    total = swa_total + full_total + reindex_total + reuse_total

    baseline = compute_baseline_memory(
        num_layers, num_kv_heads, head_dim, context_length, dtype_bytes
    )

    return {
        "total_bytes": total,
        "bytes_per_token": total / context_length if context_length > 0 else 0,
        "mib": total / (1024 ** 2),
        "baseline_mib": baseline["mib"],
        "compression_ratio": baseline["total_bytes"] / total if total > 0 else float("inf"),
        "savings_percent": (1 - total / baseline["total_bytes"]) * 100 if baseline["total_bytes"] > 0 else 0,
        "breakdown": {
            "swa_bytes": swa_total,
            "full_bytes": full_total,
            "reindex_bytes": reindex_total,
            "reuse_bytes": reuse_total,
        },
        "layer_counts": {
            "swa": n_swa_layers,
            "full": n_full_layers,
            "reindex": n_reindex_layers,
            "reuse": n_reuse_layers,
        },
    }


# Qwen3-0.6B constants
QWEN3_PARAMS = {
    "num_layers": 28,
    "num_kv_heads": 8,
    "head_dim": 128,
    "dtype_bytes": 2,
}


def qwen3_baseline_memory(N: int) -> Dict:
    return compute_baseline_memory(**QWEN3_PARAMS, context_length=N)


def qwen3_csa2_memory(
    N: int,
    m: int = 2,
    K: int = 128,
    n_win: int = 128,
    n_swa_layers: int = 2,
    n_full_layers: int = 4,
    n_reindex_layers: int = 2,
    n_reuse_layers: int = 20,
) -> Dict:
    return compute_csa2_memory(
        **QWEN3_PARAMS,
        context_length=N,
        m=m, K=K, n_win=n_win,
        n_swa_layers=n_swa_layers,
        n_full_layers=n_full_layers,
        n_reindex_layers=n_reindex_layers,
        n_reuse_layers=n_reuse_layers,
    )


if __name__ == "__main__":
    print("=" * 60)
    print("KV Memory Analysis — Qwen3-0.6B")
    print("=" * 60)

    for N in [1024, 2048, 4096]:
        base = qwen3_baseline_memory(N)
        csa2 = qwen3_csa2_memory(N)
        print(f"\nN={N}:")
        print(f"  Baseline: {base['mib']:.1f} MiB ({base['bytes_per_token']:,} bytes/token)")
        print(f"  CSA2:     {csa2['mib']:.1f} MiB ({csa2['bytes_per_token']:.0f} bytes/token)")
        print(f"  Ratio:    {csa2['compression_ratio']:.1f}x, Savings: {csa2['savings_percent']:.1f}%")
        print(f"  Layers:   {csa2['layer_counts']}")

