"""
test_baseline_match.py — Verify full_attention_custom ≈ csa2 với m=1, K=inf, n_win=inf.
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import csa2_attention, full_attention_custom


class TestBaselineMatch:
    def test_full_window_matches_custom_full(self):
        """
        CSA2 với m=1, K=∞, n_win=N → tương đương full attention.
        """
        B, H_q, H_kv, N, d = 1, 16, 8, 128, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        # Full custom attention
        output_full = full_attention_custom(query, key, value)

        # CSA2 với window = toàn bộ → không nén gì
        output_csa2, info = csa2_attention(
            query, key, value,
            m=1, K=9999, n_win=N,
        )

        # Phải gần bằng (sai khác do float precision)
        assert torch.allclose(output_full, output_csa2, atol=1e-4, rtol=1e-3), \
            f"Max diff: {(output_full - output_csa2).abs().max().item()}"

    def test_output_shape_correct(self):
        """Output shape = query shape."""
        B, H_q, H_kv, N, d = 2, 16, 8, 256, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        output, _ = csa2_attention(query, key, value, m=2, K=32, n_win=64)
        assert output.shape == (B, H_q, 1, d)

    def test_deterministic_with_seed(self):
        """Cùng seed → cùng output."""
        B, H_q, H_kv, N, d = 1, 16, 8, 256, 128

        for _ in range(2):
            torch.manual_seed(42)
            query = torch.randn(B, H_q, 1, d)
            key = torch.randn(B, H_kv, N, d)
            value = torch.randn(B, H_kv, N, d)

        torch.manual_seed(42)
        q1 = torch.randn(B, H_q, 1, d)
        k1 = torch.randn(B, H_kv, N, d)
        v1 = torch.randn(B, H_kv, N, d)
        out1, _ = csa2_attention(q1, k1, v1, m=2, K=32, n_win=128, scorer_name="relu_sum")

        torch.manual_seed(42)
        q2 = torch.randn(B, H_q, 1, d)
        k2 = torch.randn(B, H_kv, N, d)
        v2 = torch.randn(B, H_kv, N, d)
        out2, _ = csa2_attention(q2, k2, v2, m=2, K=32, n_win=128, scorer_name="relu_sum")

        assert torch.allclose(out1, out2)

