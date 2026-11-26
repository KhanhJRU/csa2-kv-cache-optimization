"""
test_scorer.py — Test scorer functions.
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.csa2_lite import scorer_relu_sum, scorer_random, scorer_recency


class TestScorer:
    def setup_method(self):
        torch.manual_seed(42)
        self.B, self.H_q, self.H_kv = 1, 16, 8
        self.n_groups, self.d = 20, 128
        self.query = torch.randn(self.B, self.H_q, 1, self.d)
        self.C_K = torch.randn(self.B, self.H_kv, self.n_groups, self.d)
        self.scaling = self.d ** -0.5

    def test_relu_sum_shape(self):
        scores = scorer_relu_sum(self.query, self.C_K, self.scaling)
        assert scores.shape == (self.B, 1, self.n_groups)

    def test_relu_sum_non_negative(self):
        """ReLU → scores >= 0."""
        scores = scorer_relu_sum(self.query, self.C_K, self.scaling)
        assert (scores >= 0).all()

    def test_random_shape(self):
        scores = scorer_random(self.query, self.C_K, self.scaling)
        assert scores.shape == (self.B, 1, self.n_groups)

    def test_recency_monotonic(self):
        """Recency scores tăng dần."""
        scores = scorer_recency(self.query, self.C_K, self.scaling)
        assert scores.shape == (self.B, 1, self.n_groups)
        # Scores tăng dần
        for i in range(self.n_groups - 1):
            assert scores[0, 0, i] < scores[0, 0, i + 1]

    def test_relu_sum_different_from_random(self):
        """relu_sum phải khác random (thường)."""
        scores_relu = scorer_relu_sum(self.query, self.C_K, self.scaling)
        scores_rand = scorer_random(self.query, self.C_K, self.scaling)
        # Không giống nhau
        assert not torch.allclose(scores_relu, scores_rand)

