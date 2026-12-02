"""CPU regression tests for routing, cache semantics, training and checkpoint reload."""

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from csa2 import CSA2Config, CSA2Qwen
from csa2.attention import _best, _candidates
from infer import cache_bytes


def tiny_base():
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=97, hidden_size=32, intermediate_size=56, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=512, tie_word_embeddings=True, attn_implementation="sdpa",
        use_sliding_window=False, sliding_window=None,
    )).eval()


class CSA2Smoke(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.base = tiny_base()
        self.ids = torch.randint(0, self.base.config.vocab_size, (1, 29))

    @torch.no_grad()
    def test_dense_parity_with_unrestricted_selection(self):
        model = CSA2Qwen(self.base, CSA2Config(
            layer_modes=("full",) * 4, window=4, top_k=64, lora_rank=0,
        )).eval()
        expected = self.base(self.ids, use_cache=False).logits
        torch.testing.assert_close(model(self.ids).logits, expected, rtol=1e-5, atol=1e-6)

    def test_candidate_blocks_and_topk(self):
        scores = torch.tensor([[[0.9, 0.8, 0.3, 0.6, 0.2, 0.1]]])
        visible = torch.tensor([5])
        candidates = _candidates(scores, visible, 2, 2)
        ids = candidates.masked_select(candidates >= 0).tolist()
        # Highest-scoring block plus the block containing the newest visible entry.
        self.assertEqual(ids, [0, 1, 4])
        reindex_scores = torch.tensor([[[0.1, 0.2, 0.9, 0.5, 0.8, 1.0]]])
        valid = candidates >= 0
        selected = _best(reindex_scores.gather(-1, candidates.clamp_min(0)), candidates, valid, 1)
        self.assertEqual(selected.item(), 4)

    @torch.no_grad()
    def test_cache_causality_and_sharing(self):
        for m, latent, pooling in ((1, 0, "gated"), (2, 0, "gated"),
                                  (2, 8, "gated"), (3, 8, "mean")):
            with self.subTest(m=m, latent=latent, pooling=pooling):
                model = CSA2Qwen(self.base, CSA2Config(
                    m=m, latent_dim=latent, window=4, top_k=2, block_size=2, top_blocks=2,
                    chunk_size=5, index_dim=8, index_heads=2, pooling=pooling,
                )).eval()
                expected = model(self.ids).logits
                torch.testing.assert_close(model(self.ids[:, :11]).logits, expected[:, :11],
                                           rtol=1e-5, atol=1e-6)
                cache = model.new_cache()
                outputs, start = [], 0
                for size in (3, 1, 7, 1, 5, 1, 11):
                    outputs.append(model(self.ids[:, start:start + size], cache=cache).logits)
                    start += size
                torch.testing.assert_close(torch.cat(outputs, dim=1), expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(cache.length, self.ids.size(1))
                self.assertGreater(cache_bytes(cache), 0)
                self.assertEqual([i for i, state in cache.layers.items() if "index_keys" in state], [1])
                for layer in cache.layers.values():
                    self.assertEqual(layer["window_k"].shape[1], 4 + m - 1)

    @torch.no_grad()
    def test_reindex_diagnostics(self):
        for hierarchy in (False, True):
            model = CSA2Qwen(self.base, CSA2Config(
                window=4, top_k=2, block_size=2, top_blocks=2, hierarchy=hierarchy,
            ))
            stats = {}
            model(self.ids, return_logits=False, targets=model.teacher_targets(self.ids), routing=stats)
            self.assertEqual(set(stats), {1, 3})  # Full and Reindex layers report routing
            counts = stats[3]
            self.assertGreater(counts["reference_top_k"].item(), 0)
            if hierarchy:
                self.assertLess(counts["valid_scored_entries"], counts["eligible_entries"])
                self.assertLess(counts["teacher_candidate_mass"], counts["teacher_eligible_mass"])
            else:
                self.assertEqual(counts["reference_top_k"], counts["matched_top_k"])
                self.assertEqual(counts["valid_scored_entries"], counts["eligible_entries"])

    def test_joint_gradients_and_adapter_round_trip(self):
        config = CSA2Config(m=2, latent_dim=8, window=4, top_k=2, block_size=2, top_blocks=2,
                            index_dim=8, index_heads=2, chunk_size=5, lora_rank=2)
        model = CSA2Qwen(self.base, config).train()
        optimizer = torch.optim.AdamW(list(model.adapter_parameters()), lr=0.001)
        targets = model.teacher_targets(self.ids)
        model.configure_trainable("indexer", dtype=torch.float32)
        warmup = model(self.ids, targets=targets, return_logits=False).index_loss
        self.assertGreater(warmup.item(), 0)
        warmup.backward()
        self.assertGreater(model.modified[0].index_k.weight.grad.norm().item(), 0)
        self.assertIsNone(model.modified[0].latent_down.weight.grad)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        model.configure_trainable("joint", dtype=torch.float32)
        out = model(self.ids, labels=self.ids, targets=targets, return_logits=False)
        (out.loss + out.index_loss).backward()
        for parameter in (model.modified[0].pool_gate.weight, model.modified[0].latent_down.weight,
                          model.modified[2].index_q.weight, model.modified[3].base.q_proj.lora_b.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertGreater(parameter.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))
        optimizer.step()
        model.eval()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter.pt"
            model.save_adapter(path)
            restored = CSA2Qwen.load_adapter(self.base, path)
            with torch.no_grad():
                torch.testing.assert_close(restored(self.ids).logits, model(self.ids).logits)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
