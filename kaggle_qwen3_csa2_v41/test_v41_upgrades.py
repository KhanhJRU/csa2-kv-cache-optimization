"""Comprehensive CPU regression tests for DeepSeek-V4.1-Flash CSA2 upgrades."""

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from csa2 import CSA2Config, CSA2Qwen
from csa2.attention import _E2M1_TABLE, _fake_fp4, _fp4_pack, _fp4_unpack
from csa2.kv_budget import QwenShape, asymptotic_bytes_per_token, entry_bytes, kv_breakdown
from csa2.model import LAYER_M_PRESETS, LAYOUTS, parse_layer_m, parse_layer_modes
from infer import cache_bytes
import report as report_mod


def tiny_base(layers=5, hidden=32, heads=4, kv_heads=2, head_dim=8):
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=97, hidden_size=hidden, intermediate_size=56, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        max_position_embeddings=512, tie_word_embeddings=True, attn_implementation="sdpa",
        use_sliding_window=False, sliding_window=None,
    )).eval()


class FP4QuantizationTests(unittest.TestCase):
    def test_512_channel_entry_is_exact_288_bytes(self):
        cfg = CSA2Config(layer_modes=LAYOUTS["v41_hybrid"], latent_dim=512, kv_quant="fp4")
        main_b, idx_b = entry_bytes(cfg, QwenShape(), dtype_bytes=2)
        self.assertEqual(main_b, 288)  # 256B E2M1 nibbles + 32B E4M3 scales (§2.4.4)
        self.assertEqual(idx_b, 64)

        x = torch.randn(2, 7, 512)
        packed, scale = _fp4_pack(x)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(scale.dtype, torch.uint8)
        self.assertEqual(packed.shape, (2, 7, 256))
        self.assertEqual(scale.shape, (2, 7, 32))
        per_entry = packed[0, 0].numel() * packed.element_size() + scale[0, 0].numel() * scale.element_size()
        self.assertEqual(per_entry, 288)

    def test_e2m1_exact_representable_values_and_zero_safety(self):
        # With max abs = 6.0 in a 16-channel block, raw_scale = 1.0 (exact in E4M3),
        # so all 15 distinct E2M1 values round-trip with 0 error!
        exact_vals = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                    -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]])
        p, s = _fp4_pack(exact_vals)
        deq = _fp4_unpack(p, s, torch.float32)
        torch.testing.assert_close(deq, exact_vals, atol=0.0, rtol=0.0)

        # Round-to-nearest-even at midpoints [0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4, 6.0->6]
        ties = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0,
                              -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0]])
        expected_ties = torch.tensor([[0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0,
                                       0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0, -6.0]])
        pt, st = _fp4_pack(ties)
        torch.testing.assert_close(_fp4_unpack(pt, st, torch.float32), expected_ties, atol=0.0, rtol=0.0)

        # All-zeros tensor must produce exact zeros with no NaN or Inf
        zeros = torch.zeros(2, 5, 32)
        pz, sz = _fp4_pack(zeros)
        uz = _fp4_unpack(pz, sz, torch.float32)
        self.assertTrue(torch.isfinite(uz).all().item())
        self.assertEqual(uz.abs().max().item(), 0.0)

    def test_rmsnorm_bounded_latent_fp4_error_and_ste_grad(self):
        torch.manual_seed(42)
        norm = torch.nn.RMSNorm(512)
        c = norm(torch.randn(4, 16, 512) * 5.0)
        # §2.4.4: L2 norm bounded by sqrt(512)
        l2 = c.norm(dim=-1)
        self.assertTrue((l2 <= (512 ** 0.5) + 1e-3).all().item())
        deq = _fp4_unpack(*_fp4_pack(c), torch.float32)
        rel_err = ((deq - c).norm() / c.norm()).item()
        self.assertLess(rel_err, 0.16)

        x = torch.randn(2, 4, 32, requires_grad=True)
        y = _fake_fp4(x)
        (y * 3.0).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 3.0), atol=0.0, rtol=0.0)


class V41LayoutAndBudgetTests(unittest.TestCase):
    def test_v41_hybrid_structure_and_analytic_budgets(self):
        modes = parse_layer_modes("v41_hybrid")
        ms = parse_layer_m("v41_hybrid")
        self.assertEqual(len(modes), 28)
        self.assertEqual(len(ms), 28)
        self.assertEqual(modes[:2], ("swa", "swa"))
        # Encoder layers 2..13: 2 groups x (Full + 5 Reuse), m=2, zero Reindex
        self.assertEqual(modes[2:14], ("full", "reuse", "reuse", "reuse", "reuse", "reuse") * 2)
        self.assertEqual(ms[2:14], (2,) * 12)
        self.assertNotIn("reindex", modes[:14])
        # Decoder layers 14..27: single Full(m=1) at L14 + 3 Reindex(m=1) groups
        self.assertEqual(modes[14], "full")
        self.assertEqual(modes[15:].count("full"), 0)
        self.assertEqual(modes[14:].count("reindex"), 3)
        self.assertEqual(ms[14:], (1,) * 14)

        # Check exact asymptotic bytes/token on Qwen3-0.6B-Base shape in FP16
        self.assertEqual(asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["native_lora"])), 114688.0)
        self.assertEqual(asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["all"], m=1)), 20800.0)
        self.assertEqual(asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["all"], m=2)), 10400.0)
        self.assertEqual(asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["v41_hybrid"])), 8320.0)
        self.assertEqual(
            asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["v41_hybrid"], latent_dim=512, kv_quant="fp8")),
            1184.0,
        )
        self.assertEqual(
            asymptotic_bytes_per_token(CSA2Config(layer_modes=LAYOUTS["v41_hybrid"], latent_dim=512, kv_quant="fp4")),
            704.0,
        )

    def test_candidate_pool_owner_is_only_decoder_full_layer(self):
        base = tiny_base(layers=28, hidden=16, heads=2, kv_heads=1, head_dim=8)
        cfg = CSA2Config(layer_modes=LAYOUTS["v41_hybrid"], window=4, top_k=2, block_size=2,
                         top_blocks=2, index_dim=4, index_heads=2, lora_rank=0)
        model = CSA2Qwen(base, cfg).eval()
        cand_layers = [i for i, mod in enumerate(model.modified) if mod.make_candidates]
        self.assertEqual(cand_layers, [14])


class CausalityCacheAndTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)
        self.base = tiny_base(layers=6, hidden=32, heads=4, kv_heads=2, head_dim=8)
        self.ids = torch.randint(0, self.base.config.vocab_size, (1, 33))

    @torch.no_grad()
    def test_strict_causality_and_incremental_cache_for_v41_fp4(self):
        # 6-layer miniature v41_hybrid: swa(1), full(2), reuse(2), full(1), reindex(1), reuse(1)
        modes = ("swa", "full", "reuse", "full", "reindex", "reuse")
        ms = (1, 2, 2, 1, 1, 1)
        for quant, latent, norm in (("none", 0, False), ("fp4", 16, True), ("fp8", 16, True)):
            with self.subTest(quant=quant, latent=latent, norm=norm):
                cfg = CSA2Config(
                    layer_modes=modes, layer_m=ms, latent_dim=latent, kv_quant=quant,
                    compressor_norm=norm, learnable_sink=True,
                    window=4, top_k=2, block_size=2, top_blocks=2,
                    chunk_size=5, index_dim=8, index_heads=2, lora_rank=2,
                )
                model = CSA2Qwen(self.base, cfg).eval()
                full_logits = model(self.ids).logits

                # Strict causality: mutating future tokens (> 14) must NOT change logits[:15]
                mutated = self.ids.clone()
                mutated[:, 15:] = (mutated[:, 15:] + 17) % self.base.config.vocab_size
                mut_logits = model(mutated).logits
                torch.testing.assert_close(mut_logits[:, :15], full_logits[:, :15], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(model(self.ids[:, :15]).logits, full_logits[:, :15], rtol=1e-5, atol=1e-6)

                # Incremental prefill + odd-chunk + 1-token decode parity
                cache = model.new_cache()
                parts, start = [], 0
                for step_len in (3, 1, 6, 1, 1, 9, 1, 11):
                    parts.append(model(self.ids[:, start:start + step_len], cache=cache).logits)
                    start += step_len
                torch.testing.assert_close(torch.cat(parts, dim=1), full_logits, rtol=1e-5, atol=1e-5)

                # Measured cache storage tracks analytic formula on longer sequence
                long_ids = torch.randint(0, self.base.config.vocab_size, (1, 256))
                long_cache = model.new_cache()
                model(long_ids, cache=long_cache)
                shape = QwenShape.from_config(self.base.config)
                analytic = kv_breakdown(cfg, 256, shape, dtype_bytes=4)["total"]
                measured = cache_bytes(long_cache)
                self.assertGreaterEqual(measured, analytic)
                self.assertLess(measured, analytic * 1.35)

    @torch.no_grad()
    def test_native_lora_dense_parity_causality_and_exact_cache_bytes(self):
        cfg = CSA2Config(layer_modes=("native",) * 6, lora_rank=4)
        model = CSA2Qwen(self.base, cfg).eval()
        self.assertFalse(model.has_indexer_parameters())

        # At step 0 (lora_b == 0), native_lora must match base Qwen3 logits to numerical precision
        ref_logits = self.base(self.ids, use_cache=False).logits
        got_logits = model(self.ids).logits
        torch.testing.assert_close(got_logits, ref_logits, rtol=1e-5, atol=1e-6)

        # Incremental cache parity and exact byte match with native_reference
        cache = model.new_cache()
        parts, start = [], 0
        for step_len in (1, 5, 1, 12, 1, 13):
            parts.append(model(self.ids[:, start:start + step_len], cache=cache).logits)
            start += step_len
        torch.testing.assert_close(torch.cat(parts, dim=1), got_logits, rtol=1e-5, atol=1e-6)

        shape = QwenShape.from_config(self.base.config)
        breakdown = kv_breakdown(cfg, self.ids.size(1), shape, dtype_bytes=4)
        self.assertEqual(cache_bytes(cache), breakdown["native_reference"])
        self.assertEqual(breakdown["compression_ratio"], 1.0)

    def test_checkpointing_gradients_no_lora_and_hierarchy_override(self):
        batch_ids = torch.randint(0, self.base.config.vocab_size, (2, 27))
        modes = ("swa", "full", "reuse", "full", "reindex", "reuse")
        ms = (1, 2, 2, 1, 1, 1)
        cfg = CSA2Config(
            layer_modes=modes, layer_m=ms, latent_dim=16, kv_quant="fp4",
            compressor_norm=True, learnable_sink=True,
            window=4, top_k=2, block_size=2, top_blocks=2,
            chunk_size=5, index_dim=8, index_heads=2, lora_rank=0,
        )
        model = CSA2Qwen(self.base, cfg).train()
        # lora_rank=0: zero LoRA parameters, 100% frozen Qwen3 weights
        self.assertFalse(any("lora_" in n for n in model._adapter_names))
        model.configure_trainable("joint", dtype=torch.float32)

        runs = []
        for ckpt in (False, True):
            model.set_gradient_checkpointing(ckpt)
            model.zero_grad(set_to_none=True)
            out = model(batch_ids, labels=batch_ids, teacher_supervision=True, return_logits=False)
            (out.loss + 0.1 * out.index_loss).backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            runs.append((out.loss.detach(), out.index_loss.detach(), grads))
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))
        (l0, k0, g0), (l1, k1, g1) = runs
        torch.testing.assert_close(l1, l0)
        torch.testing.assert_close(k1, k0)
        self.assertEqual(g0.keys(), g1.keys())
        # Verify sink, comp_norm, pool_gate, latent_down, index_q all received finite gradients
        expected_substrings = ("attn_sink", "comp_norm", "pool_gate", "latent_down", "index_q")
        for sub in expected_substrings:
            matched = [n for n in g0 if sub in n]
            self.assertTrue(matched, f"Missing gradient for {sub}")
            for n in matched:
                self.assertTrue(torch.isfinite(g0[n]).all().item())
                torch.testing.assert_close(g1[n], g0[n], rtol=1e-4, atol=1e-6)

        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v41_adapter.pt"
            model.save_adapter(p)
            restored = CSA2Qwen.load_adapter(self.base, p)
            no_hier = CSA2Qwen.load_adapter(self.base, p, config_overrides={"hierarchy": False})
            self.assertTrue(restored.config.hierarchy)
            self.assertFalse(no_hier.config.hierarchy)
            with torch.no_grad():
                torch.testing.assert_close(restored(self.ids).logits, model(self.ids).logits)


class BackwardCompatibilityTests(unittest.TestCase):
    def test_load_v1_c_all_m2_checkpoint_schema_and_signature(self):
        import json
        v1_report_path = (
            Path(__file__).resolve().parent.parent
            / "colab_qwen3_csa2" / "runs" / "C_all_m2" / "eval_best.json"
        )
        if not v1_report_path.is_file():
            self.skipTest(f"Sibling v1 report not found: {v1_report_path}")
        v1_data = json.loads(v1_report_path.read_text(encoding="utf-8"))
        v1_cfg_dict = dict(v1_data["adapter_config"])
        # Ensure strict v1 schema (no V4.1 keys present in serialized v1 config)
        for new_key in ("layer_m", "kv_quant", "compressor_norm", "learnable_sink"):
            self.assertNotIn(new_key, v1_cfg_dict)

        base28 = tiny_base(layers=28, hidden=32, heads=4, kv_heads=2, head_dim=8)
        # Adapt index_dim/window/top_k only if needed? No: v1_cfg_dict has index_dim=32, window=128, top_k=64,
        # which are 100% valid on hidden=32, layers=28!
        v1_model = CSA2Qwen(base28, CSA2Config(**v1_cfg_dict)).eval()
        with torch.no_grad():
            for p in v1_model.adapter_parameters():
                p.add_(0.02 * torch.randn_like(p))
        ids = torch.randint(0, base28.config.vocab_size, (1, 160))
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "c_all_m2_v1.pt"
            v1_model.save_adapter(ckpt)
            raw_payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            for new_key in ("layer_m", "kv_quant", "compressor_norm", "learnable_sink"):
                self.assertNotIn(new_key, raw_payload["config"])
            reloaded = CSA2Qwen.load_adapter(base28, ckpt)
            with torch.no_grad():
                max_diff = (reloaded(ids).logits - v1_model(ids).logits).abs().max().item()
            self.assertEqual(max_diff, 0.0)

    def test_report_parses_v1_c_all_m2_alongside_v41_reports(self):
        v1_report = (
            Path(__file__).resolve().parent.parent
            / "colab_qwen3_csa2" / "runs" / "C_all_m2" / "eval_best.json"
        )
        if not v1_report.is_file():
            self.skipTest(f"Sibling v1 report not found: {v1_report}")
        reports = report_mod.load_reports([v1_report])
        synthetic_v41 = dict(reports[0])
        synthetic_v41["label"] = "F_v41_3dim_fp4"
        synthetic_v41["adapter_config"] = {
            **reports[0]["adapter_config"],
            "layer_modes": list(LAYOUTS["v41_hybrid"]),
            "layer_m": list(LAYER_M_PRESETS["v41_hybrid"]),
            "latent_dim": 512,
            "kv_quant": "fp4",
            "compressor_norm": True,
            "learnable_sink": True,
        }
        synthetic_v41["kv_summary"] = {
            **reports[0]["kv_summary"],
            "csa2_bytes_per_token": 704.0,
            "asymptotic_compression": 114688.0 / 704.0,
        }
        df = report_mod.summary_table([reports[0], synthetic_v41])
        self.assertEqual(list(df["config"]), ["Qwen3 gốc", "C_all_m2", "F_v41_3dim_fp4"])
        v41_row = df[df["config"] == "F_v41_3dim_fp4"].iloc[0]
        self.assertEqual(v41_row["m"], "2→1")
        self.assertEqual(v41_row["quant"], "fp4")
        self.assertEqual(v41_row["KV bytes/token"], 704.0)

    def test_train_resume_flag_normalization(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_dir = tmp_path / "tiny_qwen"
            tiny = tiny_base(layers=4, hidden=32, heads=4, kv_heads=2, head_dim=8)
            tiny.save_pretrained(base_dir)
            shared_data = tmp_path / "shared_data.pt"
            torch.save({
                "train": torch.randint(0, tiny.config.vocab_size, (4, 32), dtype=torch.int32),
                "validation": torch.randint(0, tiny.config.vocab_size, (2, 32), dtype=torch.int32),
            }, shared_data)
            out_dir = tmp_path / "run_resume"
            common = [
                sys.executable, str(Path(__file__).resolve().parent / "train.py"),
                "--model", str(base_dir), "--out", str(out_dir), "--device", "cpu", "--dtype", "fp32",
                "--shared-data", str(shared_data),
                "--dataset", "wikitext", "--seq-len", "32", "--train-blocks", "4", "--val-blocks", "2",
                "--micro-batch", "1", "--grad-accum", "1", "--warmup-steps", "0", "--lr-warmup", "1",
                "--window", "8", "--top-k", "2", "--block-size", "2", "--top-blocks", "2",
                "--index-dim", "8", "--index-heads", "2", "--chunk-size", "8",
                "--layer-modes", "swa,full,reindex,reuse", "--kv-quant", "none",
            ]
            r1 = subprocess.run([*common, "--steps", "1", "--save-every", "1"], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            # Resuming with --kv-quant none must succeed (Regression test for Gate 1 Bug B1)
            r2 = subprocess.run([*common, "--steps", "2", "--save-every", "1", "--resume"], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            # Resuming with conflicting --kv-quant fp4 must fail cleanly with Conflicting flags
            bad = [x if x != "none" else "fp4" for x in common]
            r3 = subprocess.run([*bad, "--steps", "3", "--resume"], capture_output=True, text=True)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("Conflicting flags", r3.stderr + r3.stdout)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
