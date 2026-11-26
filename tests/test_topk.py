"""
test_topk.py — Test Top-K selection.

Kiểm tra:
- K >= n_groups → chọn hết
- K < n_groups → đúng K entries
- Indices đúng
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import topk_select


class TestTopK:
    def test_k_larger_than_n(self):
        """K >= n_groups → chọn hết."""
        B, H, n_groups, d = 1, 8, 5, 128
        C_K = torch.randn(B, H, n_groups, d)
        C_V = torch.randn(B, H, n_groups, d)
        scores = torch.randn(B, 1, n_groups)

        sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, K=10)
        assert sel_K.shape == C_K.shape  # Chọn hết
        assert sel_V.shape == C_V.shape

    def test_k_smaller(self):
        """K < n_groups → đúng K entries."""
        B, H, n_groups, d = 1, 8, 10, 64
        C_K = torch.randn(B, H, n_groups, d)
        C_V = torch.randn(B, H, n_groups, d)
        scores = torch.randn(B, 1, n_groups)

        sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, K=3)
        assert sel_K.shape == (B, H, 3, d)
        assert sel_V.shape == (B, H, 3, d)
        assert sel_idx.shape == (B, 1, 3)

    def test_correct_indices(self):
        """Top-K chọn đúng mục có score cao nhất."""
        B, H, n_groups, d = 1, 2, 5, 4
        C_K = torch.randn(B, H, n_groups, d)
        C_V = C_K.clone()
        # scores: [0, 10, 5, 3, 7] → top-2 = indices [1, 4]
        scores = torch.tensor([[[0, 10, 5, 3, 7]]], dtype=torch.float)

        sel_K, sel_V, sel_idx = topk_select(C_K, C_V, scores, K=2)
        assert sel_idx.shape == (1, 1, 2)
        idx_set = set(sel_idx[0, 0].tolist())
        assert idx_set == {1, 4}

    def test_deterministic(self):
        """Cùng input → cùng output."""
        torch.manual_seed(42)
        B, H, n_groups, d = 1, 8, 20, 128
        C_K = torch.randn(B, H, n_groups, d)
        C_V = torch.randn(B, H, n_groups, d)
        scores = torch.randn(B, 1, n_groups)

        sel_K1, _, _ = topk_select(C_K, C_V, scores, K=5)
        sel_K2, _, _ = topk_select(C_K, C_V, scores, K=5)
        assert torch.allclose(sel_K1, sel_K2)
