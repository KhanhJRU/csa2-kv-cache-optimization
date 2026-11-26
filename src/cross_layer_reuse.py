"""
cross_layer_reuse.py — Cross-Layer KV Cache Reuse.

Tham chiếu: DeepSeek-V4.1-Flash §2.3.1
  - Full: Compute own KV + indexer + Top-K indices
  - Reindex: Reuse KV from nearest Full layer, recompute Top-K
  - Reuse: Reuse KV AND Top-K indices from nearest Full/Reindex

"Cross-layer sharing is the most critical technique for reducing
 KV cache memory in CSA2." — §2.3.1
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import yaml

from .csa2_lite import compress_kv, topk_select, SCORERS


@dataclass
class LayerMode:
    """Cấu hình 1 layer."""
    mode: str         # "swa", "full", "reindex", "reuse"
    m: Optional[int]  # compression ratio (None for SWA)


@dataclass
class CrossLayerState:
    """
    State lưu trữ KV cache giữa các layers.
    Chỉ Full layers store KV; Reindex/Reuse layers tái sử dụng.
    """
    # Compressed KV từ Full layer gần nhất
    compressed_K: Optional[torch.Tensor] = None  # (B, H_kv, n_groups, d)
    compressed_V: Optional[torch.Tensor] = None

    # Top-K indices từ Full/Reindex layer gần nhất
    topk_indices: Optional[torch.Tensor] = None   # (B, 1, K)

    # Scorer scores (để reindex layer có thể so sánh)
    scores: Optional[torch.Tensor] = None          # (B, 1, n_groups)

    # Metadata
    source_layer: int = -1   # Layer đã tạo compressed KV
    index_layer: int = -1    # Layer đã tạo topk_indices


def load_layer_modes(config_path: str = "configs/layer_modes.yaml") -> Dict[int, LayerMode]:
    """
    Đọc cấu hình layer modes từ YAML.

    Returns:
        Dict[layer_idx → LayerMode]
    """
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    modes = {}
    for layer_idx, cfg in data["layers"].items():
        modes[int(layer_idx)] = LayerMode(
            mode=cfg["mode"],
            m=cfg.get("m", None),
        )
    return modes


def process_layer(
    layer_idx: int,
    mode: LayerMode,
    query: torch.Tensor,       # (B, H_q, 1, d) — current query
    key: torch.Tensor,         # (B, H_kv, N, d) — full KV (prefix only)
    value: torch.Tensor,       # (B, H_kv, N, d)
    state: CrossLayerState,
    K: int = 128,
    scorer_name: str = "relu_sum",
    scaling: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, CrossLayerState]:
    """
    Xử lý 1 layer theo mode.

    Args:
        layer_idx: Index layer.
        mode: LayerMode.
        query: Current query.
        key, value: Prefix KV (trước window).
        state: CrossLayerState hiện tại.
        K: Top-K.
        scorer_name: Scorer.
        scaling: 1/√d.

    Returns:
        sel_K: (B, H_kv, K', d) — selected compressed keys
        sel_V: (B, H_kv, K', d) — selected compressed values
        sel_idx: (B, 1, K') — selected indices
        new_state: Updated state
    """
    B, H_q, _, d = query.shape

    if scaling is None:
        scaling = d ** -0.5

    new_state = CrossLayerState(
        compressed_K=state.compressed_K,
        compressed_V=state.compressed_V,
        topk_indices=state.topk_indices,
        scores=state.scores,
        source_layer=state.source_layer,
        index_layer=state.index_layer,
    )

    if mode.mode == "swa":
        # SWA: không có compressed KV, chỉ dùng window
        # Return empty tensors
        empty_K = key.new_zeros(B, key.shape[1], 0, d)
        empty_V = value.new_zeros(B, value.shape[1], 0, d)
        empty_idx = torch.zeros(B, 1, 0, dtype=torch.long, device=key.device)
        return empty_K, empty_V, empty_idx, new_state

    m = mode.m if mode.m is not None else 1

    if mode.mode == "full":
        # FULL: Compute own compressed KV + score + Top-K
        C_K, C_V = compress_kv(key, value, m)
        scorer_fn = SCORERS[scorer_name]
        scores = scorer_fn(query, C_K, scaling)
        sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, K)

        new_state.compressed_K = C_K
        new_state.compressed_V = C_V
        new_state.topk_indices = sel_idx
        new_state.scores = scores
        new_state.source_layer = layer_idx
        new_state.index_layer = layer_idx

        return sel_K, sel_V, sel_idx, new_state

    elif mode.mode == "reindex":
        # REINDEX: Reuse compressed KV, recompute Top-K
        if state.compressed_K is None:
            raise RuntimeError(
                f"Layer {layer_idx} is reindex but no compressed KV from previous full layer"
            )

        C_K = state.compressed_K
        C_V = state.compressed_V

        scorer_fn = SCORERS[scorer_name]
        scores = scorer_fn(query, C_K, scaling)
        sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, K)

        new_state.topk_indices = sel_idx
        new_state.scores = scores
        new_state.index_layer = layer_idx

        return sel_K, sel_V, sel_idx, new_state

    elif mode.mode == "reuse":
        # REUSE: Reuse compressed KV AND Top-K indices
        if state.compressed_K is None:
            raise RuntimeError(
                f"Layer {layer_idx} is reuse but no compressed KV available"
            )
        if state.topk_indices is None:
            raise RuntimeError(
                f"Layer {layer_idx} is reuse but no Top-K indices available"
            )

        C_K = state.compressed_K
        C_V = state.compressed_V
        sel_idx = state.topk_indices

        # Gather using reused indices
        actual_K = sel_idx.shape[2]
        H_kv = C_K.shape[1]
        idx_expanded = sel_idx.expand(B, H_kv, actual_K)

        sel_K = torch.gather(
            C_K, dim=2,
            index=idx_expanded.unsqueeze(-1).expand(B, H_kv, actual_K, d)
        )
        sel_V = torch.gather(
            C_V, dim=2,
            index=idx_expanded.unsqueeze(-1).expand(B, H_kv, actual_K, d)
        )

        # State không thay đổi
        return sel_K, sel_V, sel_idx, new_state

    else:
        raise ValueError(f"Unknown mode: {mode.mode}")


def compute_cross_layer_kv_memory(
    layer_modes: Dict[int, LayerMode],
    H_kv: int,
    d: int,
    N: int,
    K: int,
    n_win: int,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """
    Tính bộ nhớ KV cache lý thuyết với cross-layer reuse.

    Returns:
        Dict: total_bytes, bytes_per_token, compression_ratio, breakdown
    """
    full_bytes_per_token = 2 * len(layer_modes) * H_kv * d * dtype_bytes  # baseline

    # Đếm layers theo mode
    counts = {"swa": 0, "full": 0, "reindex": 0, "reuse": 0}
    for lm in layer_modes.values():
        counts[lm.mode] = counts.get(lm.mode, 0) + 1

    # SWA layers: chỉ lưu n_win tokens
    swa_bytes = counts["swa"] * 2 * H_kv * d * dtype_bytes * n_win

    # Full layers: lưu compressed KV (N/m entries) + indexer scores
    full_bytes = 0
    for lm in layer_modes.values():
        if lm.mode == "full":
            m = lm.m if lm.m else 1
            n_groups = N // m
            # Compressed KV
            full_bytes += 2 * H_kv * d * dtype_bytes * n_groups
            # Window
            full_bytes += 2 * H_kv * d * dtype_bytes * n_win

    # Reindex layers: reuse compressed KV nhưng lưu indices
    reindex_bytes = 0
    for lm in layer_modes.values():
        if lm.mode == "reindex":
            # Chỉ lưu Top-K indices (nhỏ) + window
            reindex_bytes += K * 4  # int32 indices
            reindex_bytes += 2 * H_kv * d * dtype_bytes * n_win

    # Reuse layers: KHÔNG lưu gì (tái sử dụng hoàn toàn)
    reuse_bytes = 0
    for lm in layer_modes.values():
        if lm.mode == "reuse":
            # Chỉ cần window
            reuse_bytes += 2 * H_kv * d * dtype_bytes * n_win

    total_bytes = swa_bytes + full_bytes + reindex_bytes + reuse_bytes

    return {
        "total_bytes": total_bytes,
        "bytes_per_token": total_bytes / N if N > 0 else 0,
        "full_baseline_bytes": full_bytes_per_token * N,
        "compression_ratio": (full_bytes_per_token * N) / total_bytes if total_bytes > 0 else float("inf"),
        "breakdown": {
            "swa_bytes": swa_bytes,
            "full_bytes": full_bytes,
            "reindex_bytes": reindex_bytes,
            "reuse_bytes": reuse_bytes,
        },
        "layer_counts": counts,
    }

