"""
test_compress.py — Test nén chuỗi (compress_kv).

Kiểm tra:
- Output shape đúng (B, H, N//m, d)
- Mean pooling đúng
- m=1 → không nén (C_K == K)
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import compress_kv


class TestCompressKV:
    def setup_method(self):
        self.B, self.H, self.d = 1, 8, 128
        torch.manual_seed(42)

    def test_shape_m2(self):
        """m=2: N=10 → 5 groups."""
        N = 10
        K = torch.randn(self.B, self.H, N, self.d)
        V = torch.randn(self.B, self.H, N, self.d)
        C_K, C_V = compress_kv(K, V, m=2)
        assert C_K.shape == (self.B, self.H, 5, self.d)
        assert C_V.shape == (self.B, self.H, 5, self.d)

    def test_shape_m4(self):
        """m=4: N=16 → 4 groups."""
        N = 16
        K = torch.randn(self.B, self.H, N, self.d)
        V = torch.randn(self.B, self.H, N, self.d)
        C_K, C_V = compress_kv(K, V, m=4)
        assert C_K.shape == (self.B, self.H, 4, self.d)

    def test_m1_identity(self):
        """m=1: C_K == K (không nén)."""
        N = 8
        K = torch.randn(self.B, self.H, N, self.d)
        V = torch.randn(self.B, self.H, N, self.d)
        C_K, C_V = compress_kv(K, V, m=1)
        assert C_K.shape == K.shape
        assert torch.allclose(C_K, K)
        assert torch.allclose(C_V, V)

    def test_mean_correct(self):
        """Mean pooling đúng: group[0] = mean(token[0], token[1])."""
        K = torch.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]])
        # Shape: (1, 1, 4, 2), m=2 → (1, 1, 2, 2)
        V = K.clone()
        C_K, C_V = compress_kv(K, V, m=2)
        expected_0 = torch.tensor([2.0, 3.0])  # mean([1,2], [3,4])
        expected_1 = torch.tensor([6.0, 7.0])  # mean([5,6], [7,8])
        assert torch.allclose(C_K[0, 0, 0], expected_0)
        assert torch.allclose(C_K[0, 0, 1], expected_1)

    def test_remainder_dropped(self):
        """N không chia hết cho m: bỏ token thừa."""
        N = 11  # m=4 → 11//4 = 2 groups (8 tokens), drop 3
        K = torch.randn(self.B, self.H, N, self.d)
        V = torch.randn(self.B, self.H, N, self.d)
        C_K, C_V = compress_kv(K, V, m=4)
        assert C_K.shape == (self.B, self.H, 2, self.d)

