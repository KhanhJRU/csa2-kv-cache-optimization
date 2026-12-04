"""CPU checks for gradient checkpointing, FP8 global KV, analytic KV accounting and prompts."""

import unittest

import torch
from transformers import AutoTokenizer

from csa2 import CSA2Config, CSA2Qwen
from csa2.attention import _fp8_pack, _fp8_unpack
from csa2.kv_budget import QwenShape, kv_breakdown
from csa2.model import LAYOUTS, parse_layer_modes
from infer import cache_bytes
from smoke_test import tiny_base


class NewFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.base = tiny_base()
        self.ids = torch.randint(0, self.base.config.vocab_size, (2, 31))

    def test_checkpointing_matches_plain_backward(self):
        for latent, fp8 in ((0, False), (8, True)):
            with self.subTest(latent=latent, fp8=fp8):
                config = CSA2Config(layer_modes=("full", "reuse", "reindex", "reuse"), m=2, latent_dim=latent,
                                    kv_fp8=fp8, window=4, top_k=2, block_size=2, top_blocks=2,
                                    index_dim=8, index_heads=2, chunk_size=5, lora_rank=2)
                model = CSA2Qwen(self.base, config).train()
                model.configure_trainable("joint", dtype=torch.float32)
                with torch.no_grad():  # make LoRA active so gradients reach every adapter
                    for p in model.adapter_parameters():
                        p.add_(0.01 * torch.randn_like(p))
                results = []
                for enabled in (False, True):
                    model.set_gradient_checkpointing(enabled)
                    model.zero_grad(set_to_none=True)
                    out = model(self.ids, labels=self.ids, teacher_supervision=True, return_logits=False)
                    (out.loss + out.index_loss).backward()
                    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
                    results.append((out.loss.detach(), out.index_loss.detach(), grads))
                (l0, k0, g0), (l1, k1, g1) = results
                torch.testing.assert_close(l1, l0)
                torch.testing.assert_close(k1, k0)
                self.assertEqual(g0.keys(), g1.keys())
                self.assertGreater(len(g0), 10)
                for name in g0:
                    torch.testing.assert_close(g1[name], g0[name], rtol=1e-4, atol=1e-6, msg=name)

    def test_fp8_roundtrip_error_is_small(self):
        x = torch.randn(3, 5, 256) * 4
        q, s = _fp8_pack(x)
        self.assertEqual(q.dtype, torch.uint8)
        self.assertEqual(s.shape, (3, 5, 2))
        y = _fp8_unpack(q, s, torch.float32)
        rel = ((y - x).norm() / x.norm()).item()
        self.assertLess(rel, 0.05)

    @torch.no_grad()
    def test_fp8_cache_matches_uncached_and_shrinks_storage(self):
        ids = self.ids[:1]
        sizes = {}
        for fp8 in (False, True):
            for latent in (0, 8):
                model = CSA2Qwen(self.base, CSA2Config(
                    m=2, latent_dim=latent, kv_fp8=fp8, window=4, top_k=2, block_size=2,
                    top_blocks=2, chunk_size=5, index_dim=8, index_heads=2)).eval()
                expected = model(ids).logits
                cache, outputs, start = model.new_cache(), [], 0
                for size in (6, 1, 9, 1, 14):
                    outputs.append(model(ids[:, start:start + size], cache=cache).logits)
                    start += size
                torch.testing.assert_close(torch.cat(outputs, 1), expected, rtol=1e-5, atol=1e-5)
                sizes[fp8, latent] = sum(t.untyped_storage().nbytes() for k, t in cache.layers[1].items()
                                         if k.startswith("global"))
                self.assertNotIn("global_rope", cache.layers[1])
        self.assertLess(sizes[True, 0], sizes[False, 0])

    @torch.no_grad()
    def test_analytic_bytes_track_measured_cache(self):
        config = CSA2Config(m=2, window=4, top_k=2, block_size=2, top_blocks=2, index_dim=8,
                            index_heads=2, layer_modes=("full", "reuse", "reindex", "reuse"))
        model = CSA2Qwen(self.base, config).eval()
        cache = model.new_cache()
        n = 256
        ids = torch.randint(0, self.base.config.vocab_size, (1, n))
        model(ids, cache=cache)
        shape = QwenShape.from_config(self.base.config)
        analytic = kv_breakdown(config, n, shape, dtype_bytes=4)["total"]
        measured = cache_bytes(cache)
        # Measured adds 64-entry capacity rounding and the partial-group tail.
        self.assertGreaterEqual(measured, analytic)
        self.assertLess(measured, analytic * 1.25)

    def test_swa_layers_cover_whole_model(self):
        """All five tiny layers adapted; the first keeps only its window, like DeepSeek's first two."""
        config = CSA2Config(layer_modes=("swa", "full", "reuse", "reindex", "reuse"), m=2, latent_dim=8,
                            kv_fp8=True, window=4, top_k=2, block_size=2, top_blocks=2, index_dim=8,
                            index_heads=2, chunk_size=5, lora_rank=2)
        model = CSA2Qwen(self.base, config).eval()
        self.assertEqual(model.first_modified, 0)
        self.assertFalse(hasattr(model.modified[0], "index_q"))
        ids = self.ids[:1]
        with torch.no_grad():
            expected = model(ids).logits
            cache, outputs, start = model.new_cache(), [], 0
            for size in (7, 1, 1, 22):
                outputs.append(model(ids[:, start:start + size], cache=cache).logits)
                start += size
            torch.testing.assert_close(torch.cat(outputs, 1), expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(set(cache.layers[0]), {"window_k", "window_v", "seen"})
        self.assertEqual(len(cache.native), 0)
        shape = QwenShape.from_config(self.base.config)
        self.assertEqual(kv_breakdown(config, 1000, shape)["native_dense"], 0)
        model.train().set_gradient_checkpointing(True)
        model.configure_trainable("joint", dtype=torch.float32)
        out = model(self.ids, labels=self.ids, teacher_supervision=True, return_logits=False)
        (out.loss + out.index_loss).backward()
        self.assertTrue(torch.isfinite(model.modified[0].base.q_proj.lora_a.weight.grad).all())
        with self.assertRaises(ValueError):
            CSA2Config(layer_modes=("swa", "reuse"))

    def test_layout_presets(self):
        self.assertEqual(len(LAYOUTS["deep"]), 26)
        self.assertEqual(len(LAYOUTS["all"]), 28)
        self.assertEqual(parse_layer_modes("deep"), LAYOUTS["deep"])
        self.assertEqual(parse_layer_modes("full,reuse"), ("full", "reuse"))
        for layout in LAYOUTS.values():
            CSA2Config(layer_modes=layout)


class NeedlePrompts(unittest.TestCase):
    def test_exact_length_and_answer_present(self):
        try:
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
        except Exception as error:  # offline machine
            self.skipTest(f"tokenizer unavailable: {error}")
        from csa2.needle import build_prompt
        filler = tokenizer("The quick brown fox jumps over the lazy dog. " * 400)["input_ids"]
        for task in ("passkey", "multikey"):
            for depth in (0, 50, 100):
                ids, answer = build_prompt(tokenizer, task, 1024, depth, seed=3, filler_tokens=filler)
                self.assertEqual(len(ids), 1024)
                self.assertIn(answer, tokenizer.decode(ids))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
