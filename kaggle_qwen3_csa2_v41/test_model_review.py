"""Small CPU checks for shared teacher computation and exact adapter resume."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from csa2.model import CSA2Config, CSA2Qwen
from smoke_test import tiny_base


class SharedTeacherAndRestore(unittest.TestCase):
    def test_shared_prefix_preserves_outputs_routing_and_gradients(self):
        torch.manual_seed(12)
        base = tiny_base()
        model = CSA2Qwen(base, CSA2Config(
            layer_modes=("full", "reindex", "reuse"), window=4, top_k=2,
            index_dim=8, block_size=2, top_blocks=2, chunk_size=4, lora_rank=2,
        )).train()
        ids = torch.randint(0, base.config.vocab_size, (2, 19))
        calls = Counter()
        handles = [
            base.model.layers[i].register_forward_hook(
                lambda module, args, output, i=i: calls.update([i])
            )
            for i in range(model.first_modified)
        ]
        try:
            reference_stats = {}
            reference = model(ids, targets=model.teacher_targets(ids), labels=ids, routing=reference_stats)
            (reference.loss + reference.index_loss).backward()
            reference_grads = {name: parameter.grad.clone()
                               for name, parameter in model.named_parameters() if parameter.grad is not None}
            self.assertEqual(set(calls.values()), {2})
            self.assertEqual(len(calls), model.first_modified)
            calls.clear()
            model.zero_grad(set_to_none=True)
            shared_stats = {}
            shared = model(ids, teacher_supervision=True, labels=ids, routing=shared_stats)
            (shared.loss + shared.index_loss).backward()
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(calls), model.first_modified)
        self.assertEqual(set(calls.values()), {1})
        for attr in ("logits", "loss", "index_loss"):
            torch.testing.assert_close(getattr(shared, attr), getattr(reference, attr))
        self.assertEqual(reference_stats.keys(), shared_stats.keys())
        for layer, counters in reference_stats.items():
            for key, value in counters.items():
                torch.testing.assert_close(shared_stats[layer][key], value)
        active = {name for name, parameter in model.named_parameters() if parameter.grad is not None}
        self.assertEqual(active, set(reference_grads))
        for name, grad in reference_grads.items():
            torch.testing.assert_close(model.get_parameter(name).grad, grad)
        self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_resume_restores_fp32_master_parameters_without_svd(self):
        torch.manual_seed(13)
        base = tiny_base().half()
        model = CSA2Qwen(base, CSA2Config(latent_dim=4, layer_modes=("full", "reuse")))
        model.configure_trainable("joint", dtype=torch.float32)
        with torch.no_grad():
            next(model.adapter_parameters()).fill_(1.000123)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.pt"
            model.save_adapter(path)
            with patch("torch.linalg.svd", side_effect=AssertionError("SVD reran during restore")):
                restored = CSA2Qwen.load_adapter(base, path, trainable_dtype=torch.float32)
        for saved, loaded in zip(model.adapter_parameters(), restored.adapter_parameters(), strict=True):
            self.assertEqual(loaded.dtype, torch.float32)
            torch.testing.assert_close(loaded, saved, atol=0, rtol=0)
        self.assertEqual(restored.base.model.embed_tokens.weight.dtype, torch.float16)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
