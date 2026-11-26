"""
csa2_lite.py — CSA2 Core: Nén chuỗi, Scorer, Top-K Selection, Sparse Attention.

Tham chiếu:
- DeepSeek-V4.1-Flash (arXiv:2609.19969), §2.3 CSA2
  + Nén chuỗi: m tokens → 1 KV entry (mean pooling)
  + Sparse Indexer: I_j = (1/H_q) * Σ_h ReLU(q_h · C_K_j / √d)
  + Top-K selection: chọn K mục KV có score cao nhất
  + SWA: giữ n_win token gần nhất (thô, chưa nén)
"""

from typing import Tuple, Optional

import torch
import torch.nn.functional as F


# ───────────────────────────────────────────────────────────────
# 1. Nén chuỗi (Sequence Compression)
# ───────────────────────────────────────────────────────────────

def compress_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    m: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Nén KV cache: mỗi m token liên tiếp → 1 mục (mean pooling).

    Tham chiếu: §2.3 — "CSA2 compresses every m consecutive tokens
    into a single KV entry"

    Args:
        key:   (B, H_kv, N, d)
        value: (B, H_kv, N, d)
        m:     compression ratio

    Returns:
        C_K: (B, H_kv, N//m, d) — compressed keys
        C_V: (B, H_kv, N//m, d) — compressed values

    Lưu ý:
        - Nếu m=1: C_K = key, C_V = value (không nén)
        - Nếu N không chia hết cho m: bỏ token thừa cuối
    """
    if m == 1:
        return key.clone(), value.clone()

    B, H, N, d = key.shape
    # Bỏ phần dư: lấy n_groups * m tokens
    n_groups = N // m
    if n_groups == 0:
        raise ValueError(f"N={N} too short for m={m}")

    # Reshape → (B, H, n_groups, m, d) → mean over dim=3
    K_trimmed = key[:, :, :n_groups * m, :]
    V_trimmed = value[:, :, :n_groups * m, :]

    C_K = K_trimmed.view(B, H, n_groups, m, d).mean(dim=3)  # (B, H, n_groups, d)
    C_V = V_trimmed.view(B, H, n_groups, m, d).mean(dim=3)

    return C_K, C_V


# ───────────────────────────────────────────────────────────────
# 2. Scorer (Indexer)
# ───────────────────────────────────────────────────────────────

def scorer_relu_sum(
    query: torch.Tensor,
    C_K: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """
    relu_sum scorer — công thức chính trong bài báo CSA2.

    Tham chiếu: §2.3.2 Hierarchical Indexer (simplified)
        I_j = (1/H_q) * Σ_h ReLU(q_h · C_K_j / √d)

    Args:
        query: (B, H_q, 1, d) — query hiện tại
        C_K:   (B, H_kv, n_groups, d) — compressed keys
        scaling: 1/√d

    Returns:
        scores: (B, 1, n_groups) — importance score cho mỗi group
    """
    B, H_q, _, d = query.shape
    B, H_kv, n_groups, d = C_K.shape

    # GQA: nhóm Q heads → KV groups
    n_rep = H_q // H_kv  # e.g., 2 for Qwen3-0.6B

    # Expand C_K cho GQA: (B, H_kv, 1, n_groups, d) → (B, H_kv, n_rep, n_groups, d) → (B, H_q, n_groups, d)
    C_K_expanded = C_K.unsqueeze(2).expand(B, H_kv, n_rep, n_groups, d)
    C_K_expanded = C_K_expanded.reshape(B, H_q, n_groups, d)

    # q · C_K^T / √d: (B, H_q, 1, d) × (B, H_q, d, n_groups) → (B, H_q, 1, n_groups)
    attn_scores = torch.matmul(query, C_K_expanded.transpose(-2, -1)) * scaling
    # (B, H_q, 1, n_groups)

    # ReLU + sum over heads → (B, 1, n_groups)
    relu_scores = F.relu(attn_scores)  # (B, H_q, 1, n_groups)
    scores = relu_scores.mean(dim=1)   # (B, 1, n_groups) — mean over H_q

    return scores


def scorer_random(
    query: torch.Tensor,
    C_K: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """
    Random scorer — baseline để so sánh với relu_sum.
    Nếu relu_sum không tốt hơn random → kỹ thuật CSA2 không hiệu quả.
    """
    B, H_kv, n_groups, d = C_K.shape
    scores = torch.rand(B, 1, n_groups, device=C_K.device, dtype=C_K.dtype)
    return scores


def scorer_recency(
    query: torch.Tensor,
    C_K: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """
    Recency scorer — ưu tiên token gần nhất.
    Score = position index (tăng dần).
    """
    B, H_kv, n_groups, d = C_K.shape
    scores = torch.arange(n_groups, device=C_K.device, dtype=C_K.dtype)
    scores = scores.unsqueeze(0).unsqueeze(0).expand(B, 1, n_groups)
    return scores


SCORERS = {
    "relu_sum": scorer_relu_sum,
    "random": scorer_random,
    "recency": scorer_recency,
}


# ───────────────────────────────────────────────────────────────
# 3. Top-K Selection
# ───────────────────────────────────────────────────────────────

def topk_select(
    C_K: torch.Tensor,
    C_V: torch.Tensor,
    scores: torch.Tensor,
    K: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chọn Top-K mục KV có score cao nhất.

    Tham chiếu: §2.3 — "select top-K entries"

    Args:
        C_K:    (B, H_kv, n_groups, d)
        C_V:    (B, H_kv, n_groups, d)
        scores: (B, 1, n_groups)
        K:      số mục cần chọn

    Returns:
        sel_K:    (B, H_kv, K, d)
        sel_V:    (B, H_kv, K, d)
        sel_idx:  (B, 1, K) — indices đã chọn
    """
    B, H_kv, n_groups, d = C_K.shape

    # Nếu K >= n_groups → chọn hết
    if K >= n_groups:
        idx = torch.arange(n_groups, device=scores.device).unsqueeze(0).unsqueeze(0).expand(B, 1, n_groups)
        return C_K, C_V, idx

    # Top-K indices: (B, 1, K)
    _, topk_idx = scores.topk(K, dim=-1, largest=True, sorted=True)

    # Expand indices cho H_kv heads
    idx_expanded = topk_idx.expand(B, H_kv, K)  # (B, H_kv, K)

    # Gather: (B, H_kv, K, d)
    sel_K = torch.gather(
        C_K, dim=2,
        index=idx_expanded.unsqueeze(-1).expand(B, H_kv, K, d)
    )
    sel_V = torch.gather(
        C_V, dim=2,
        index=idx_expanded.unsqueeze(-1).expand(B, H_kv, K, d)
    )

    return sel_K, sel_V, topk_idx


# ───────────────────────────────────────────────────────────────
# 4. CSA2 Sparse Attention (single layer)
# ───────────────────────────────────────────────────────────────

def csa2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    m: int = 2,
    K: int = 128,
    n_win: int = 128,
    scorer_name: str = "relu_sum",
    scaling: Optional[float] = None,
    causal_position: Optional[int] = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Full CSA2 attention cho 1 layer.

    Pipeline:
    1. Tách SWA window (n_win token cuối, thô)
    2. Nén phần trước window (m tokens → 1)
    3. Score compressed entries
    4. Top-K selection
    5. Concat: selected_compressed + window → attend

    Args:
        query: (B, H_q, S, d) — S là query length (thường =1 cho decode)
        key:   (B, H_kv, N, d) — toàn bộ key cache
        value: (B, H_kv, N, d) — toàn bộ value cache
        m:     compression ratio
        K:     top-K entries
        n_win: sliding window size
        scorer_name: "relu_sum" | "random" | "recency"
        scaling: 1/√d, tự tính nếu None
        causal_position: vị trí token hiện tại (đảm bảo nhân quả)

    Returns:
        attn_output: (B, H_q, S, d)
        info: dict với metrics
    """
    B, H_q, S, d = query.shape
    B, H_kv, N, d = key.shape
    n_rep = H_q // H_kv

    if scaling is None:
        scaling = d ** -0.5

    # Xác định vị trí nhân quả
    if causal_position is None:
        causal_position = N  # Mặc định: query ở cuối

    # 1. Tách window vs prefix
    win_start = max(0, N - n_win)
    prefix_end = win_start  # Phần trước window

    # Window KV (thô, không nén)
    win_K = key[:, :, win_start:N, :]    # (B, H_kv, win_len, d)
    win_V = value[:, :, win_start:N, :]

    info = {
        "N": N,
        "win_start": win_start,
        "prefix_len": prefix_end,
        "win_len": N - win_start,
    }

    if prefix_end <= 0:
        # Không có prefix → chỉ dùng window (full attention trên window)
        # Expand KV cho GQA
        win_K_exp = win_K.unsqueeze(2).expand(B, H_kv, n_rep, win_K.size(2), d)
        win_K_exp = win_K_exp.reshape(B, H_q, win_K.size(2), d)
        win_V_exp = win_V.unsqueeze(2).expand(B, H_kv, n_rep, win_V.size(2), d)
        win_V_exp = win_V_exp.reshape(B, H_q, win_V.size(2), d)

        attn_scores = torch.matmul(query, win_K_exp.transpose(-2, -1)) * scaling
        attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, win_V_exp)

        info["n_compressed"] = 0
        info["n_selected"] = 0
        info["n_attend"] = win_K.size(2)
        return attn_output, info

    # 2. Nén prefix
    prefix_K = key[:, :, :prefix_end, :]
    prefix_V = value[:, :, :prefix_end, :]
    C_K, C_V = compress_kv(prefix_K, prefix_V, m)
    n_groups = C_K.shape[2]

    info["n_compressed"] = n_groups

    # 3. Score
    # Dùng mean query nếu S > 1
    q_for_score = query.mean(dim=2, keepdim=True) if S > 1 else query  # (B, H_q, 1, d)
    scorer_fn = SCORERS[scorer_name]
    scores = scorer_fn(q_for_score, C_K, scaling)  # (B, 1, n_groups)

    # 4. Top-K
    actual_K = min(K, n_groups)
    sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, actual_K)

    info["n_selected"] = sel_K.shape[2]

    # 5. Concat selected + window
    # sel_K: (B, H_kv, actual_K, d), win_K: (B, H_kv, win_len, d)
    full_K = torch.cat([sel_K, win_K], dim=2)   # (B, H_kv, actual_K + win_len, d)
    full_V = torch.cat([sel_V, win_V], dim=2)

    info["n_attend"] = full_K.shape[2]

    # Expand cho GQA
    full_K_exp = full_K.unsqueeze(2).expand(B, H_kv, n_rep, full_K.size(2), d)
    full_K_exp = full_K_exp.reshape(B, H_q, full_K.size(2), d)
    full_V_exp = full_V.unsqueeze(2).expand(B, H_kv, n_rep, full_V.size(2), d)
    full_V_exp = full_V_exp.reshape(B, H_q, full_V.size(2), d)

    # Attend
    attn_scores = torch.matmul(query, full_K_exp.transpose(-2, -1)) * scaling
    # (B, H_q, S, actual_K + win_len)

    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, full_V_exp)
    # (B, H_q, S, d)

    return attn_output, info


# ───────────────────────────────────────────────────────────────
# 5. Full attention (custom, dùng để verify baseline match)
# ───────────────────────────────────────────────────────────────

def full_attention_custom(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: Optional[float] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Full attention custom — tương đương eager nhưng viết riêng.
    Dùng để verify: output này ≈ output của Transformers.

    Args:
        query: (B, H_q, S, d)
        key:   (B, H_kv, N, d)
        value: (B, H_kv, N, d)
        scaling: 1/√d
        attention_mask: optional (B, 1, S, N)

    Returns:
        output: (B, H_q, S, d)
    """
    B, H_q, S, d = query.shape
    B, H_kv, N, d = key.shape
    n_rep = H_q // H_kv

    if scaling is None:
        scaling = d ** -0.5

    # Expand KV cho GQA
    key_exp = key.unsqueeze(2).expand(B, H_kv, n_rep, N, d).reshape(B, H_q, N, d)
    value_exp = value.unsqueeze(2).expand(B, H_kv, n_rep, N, d).reshape(B, H_q, N, d)

    # Attention scores
    attn_scores = torch.matmul(query, key_exp.transpose(-2, -1)) * scaling

    if attention_mask is not None:
        attn_scores = attn_scores + attention_mask

    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query.dtype)
    output = torch.matmul(attn_weights, value_exp)

    return output

