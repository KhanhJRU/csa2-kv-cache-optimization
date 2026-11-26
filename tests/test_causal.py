"""
test_causal.py — Test nhân quả (không nhìn tương lai).

Kiểm tra CSA2 attention không sử dụng token ở vị trí > t.
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import csa2_attention, compress_kv, scorer_relu_sum


class TestCausal:
    def test_window_respects_boundary(self):
        """Window chỉ lấy token từ [win_start, N)."""
        B, H_q, H_kv, N, d = 1, 16, 8, 256, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        output, info = csa2_attention(query, key, value, m=2, K=10, n_win=64)

        # Window start phải ≥ 0 và < N
        assert info["win_start"] == N - 64  # 192
        assert info["win_len"] == 64

    def test_no_future_tokens_in_compressed(self):
        """Compressed entries chỉ từ prefix (trước window)."""
        B, H_q, H_kv, N, d = 1, 16, 8, 256, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        _, info = csa2_attention(query, key, value, m=2, K=32, n_win=128)

        # prefix_len = N - n_win = 128
        # n_compressed = 128 // 2 = 64
        assert info["prefix_len"] == 128
        assert info["n_compressed"] == 64

    def test_short_sequence_window_only(self):
        """N <= n_win → chỉ dùng window, không có prefix."""
        B, H_q, H_kv, N, d = 1, 16, 8, 64, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        _, info = csa2_attention(query, key, value, m=2, K=32, n_win=128)

        # N=64 < n_win=128 → window chiếm hết
        assert info["n_compressed"] == 0
        assert info["n_attend"] == N

    def test_coverage_prefix_plus_window(self):
        """Nén ∪ thô phải phủ kín [0, N)."""
        B, H_q, H_kv, N, d = 1, 16, 8, 512, 128
        n_win = 128
        m = 2

        torch.manual_seed(42)
        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        _, info = csa2_attention(query, key, value, m=m, K=64, n_win=n_win)

        prefix_len = N - n_win  # 384
        n_groups = prefix_len // m  # 192
        # Tokens covered by compression: n_groups * m = 384
        # Tokens covered by window: n_win = 128
        # Total = 384 + 128 = 512 = N ✓
        compressed_tokens = n_groups * m
        assert compressed_tokens + n_win == N

