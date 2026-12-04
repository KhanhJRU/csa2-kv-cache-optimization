"""Measure peak training memory for (micro_batch, seq_len) pairs and pick the largest fit.

Runs one joint-phase forward/backward with teacher supervision on random tokens,
which is the most memory-hungry training step. Prints JSON lines and a final
recommendation that stays below --target of the GPU's total memory.
"""

import argparse
import json

import torch

from csa2.model import CSA2Config, build_model, parse_layer_m, parse_layer_modes
from infer import runtime
from train import precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer-modes", type=parse_layer_modes, default=parse_layer_modes("all"))
    parser.add_argument("--layer-m", type=parse_layer_m, default=None)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--latent-dim", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=CSA2Config.lora_rank)
    parser.add_argument("--top-k", type=int, default=CSA2Config.top_k)
    parser.add_argument("--top-blocks", type=int, default=CSA2Config.top_blocks)
    parser.add_argument("--kv-fp8", action="store_true")
    parser.add_argument("--kv-quant", choices=["none", "fp8", "fp4"], default=None)
    parser.add_argument("--compressor-norm", action="store_true")
    parser.add_argument("--learnable-sink", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=CSA2Config.chunk_size,
                        help="Use the same value as train.py: it changes peak memory")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--target", type=float, default=0.85, help="Fraction of total GPU memory to use")
    parser.add_argument("--no-checkpointing", action="store_true")
    args = parser.parse_args()
    device, dtype = runtime("cuda", "auto")
    config = CSA2Config(
        layer_modes=args.layer_modes, layer_m=args.layer_m, m=args.m,
        latent_dim=args.latent_dim, lora_rank=args.lora_rank,
        top_k=args.top_k, top_blocks=args.top_blocks,
        kv_fp8=args.kv_fp8, kv_quant=args.kv_quant,
        compressor_norm=args.compressor_norm, learnable_sink=args.learnable_sink,
        chunk_size=args.chunk_size,
    )
    model = build_model(config, device=device, dtype=dtype)
    model.set_gradient_checkpointing(not args.no_checkpointing)
    model.configure_trainable("joint", dtype=torch.float32)
    has_indexer = model.has_indexer_parameters()
    params = list(model.adapter_parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    total = torch.cuda.get_device_properties(device).total_memory
    best = None
    for seq_len in args.seq_lens:
        for batch in args.micro_batches:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ids = torch.randint(0, model.base.config.vocab_size, (batch, seq_len), device=device)
            model.train()
            try:
                with precision(device, dtype):
                    out = model(ids, teacher_supervision=has_indexer, labels=ids, return_logits=False)
                    loss = out.loss + 0.1 * out.index_loss if has_indexer else out.loss
                loss.backward()
                optimizer.step()  # allocates Adam moments, as in real training
                optimizer.zero_grad(set_to_none=True)
                peak = torch.cuda.max_memory_reserved(device)
                ok = True
            except torch.cuda.OutOfMemoryError:
                peak, ok = None, False
            optimizer.zero_grad(set_to_none=True)
            row = {"seq_len": seq_len, "micro_batch": batch, "ok": ok,
                   "peak_reserved_gib": None if peak is None else round(peak / 2**30, 2),
                   "fraction_of_gpu": None if peak is None else round(peak / total, 3)}
            print(json.dumps(row), flush=True)
            if ok and peak <= args.target * total:
                tokens = batch * seq_len
                if best is None or tokens > best[0] or (tokens == best[0] and seq_len > best[1]["seq_len"]):
                    best = (tokens, row)
            if not ok:
                break  # larger batches at this length will not fit either
    print("RECOMMENDED", json.dumps(best[1] if best else None), flush=True)


if __name__ == "__main__":
    main()
