"""
test_coverage.py — Test phủ kín: nén ∪ thô = [0, t].
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import csa2_attention


class TestCoverage:
    def test_attend_count(self):
        """n_attend = n_selected + n_window."""
        B, H_q, H_kv, N, d = 1, 16, 8, 512, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        _, info = csa2_attention(query, key, value, m=2, K=32, n_win=128)

        assert info["n_attend"] == info["n_selected"] + info["win_len"]

    def test_various_configs(self):
        """Test nhiều config khác nhau."""
        configs = [
            (256, 2, 16, 64),
            (512, 4, 32, 128),
            (1024, 2, 128, 256),
        ]
        for N, m, K, n_win in configs:
            B, H_q, H_kv, d = 1, 16, 8, 128
            torch.manual_seed(42)

            query = torch.randn(B, H_q, 1, d)
            key = torch.randn(B, H_kv, N, d)
            value = torch.randn(B, H_kv, N, d)

            output, info = csa2_attention(query, key, value, m=m, K=K, n_win=n_win)
            assert output.shape == (B, H_q, 1, d), f"Output shape mismatch for N={N}"
            assert info["n_attend"] > 0

    def test_full_window_equals_N(self):
        """n_win=N → window = toàn bộ → n_attend = N."""
        B, H_q, H_kv, N, d = 1, 16, 8, 128, 128
        torch.manual_seed(42)

        query = torch.randn(B, H_q, 1, d)
        key = torch.randn(B, H_kv, N, d)
        value = torch.randn(B, H_kv, N, d)

        _, info = csa2_attention(query, key, value, m=2, K=32, n_win=N)
        assert info["n_attend"] == N
        assert info["n_compressed"] == 0

