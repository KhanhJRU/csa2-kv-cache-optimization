"""
run_experiments.py — Sprint 3: Chạy toàn bộ thí nghiệm CSA2.

Chạy ~10 cấu hình × 3 N values, đo PPL, BPB, latency, fidelity.

QUAN TRỌNG: CSA2 chỉ áp dụng khi decode (S=1).
- PPL: prefill 75% context → decode 25% token-by-token với CSA2
- Fidelity: prefill context → decode n_eval tokens, so sánh logits
- Latency: model.generate() → prefill + decode tự nhiên
"""

import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_wikitext103, tokenize_and_chunk, generate_passkey_data
from src.eval_ppl import evaluate_ppl_over_segments, evaluate_ppl_csa2
from src.bench_speed import bench_prefill, bench_decode
from src.eval_fidelity import compute_fidelity_decode
from src.kv_memory import qwen3_baseline_memory, qwen3_csa2_memory
from src.attention_hook import (
    CSA2Config, hook_csa2, unhook_csa2,
    reset_cross_layer_states, get_layer_infos,
)
from src.cross_layer_reuse import LayerMode, load_layer_modes


def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# ───────────────────────────────────────────────────────────────
# Experiment configurations
# ───────────────────────────────────────────────────────────────

def get_experiment_configs():
    """Trả về list các cấu hình thí nghiệm."""
    # Cross-layer: 4 Full + 24 Reuse
    xlayer_4full = {}
    for i in range(28):
        if i < 2:
            xlayer_4full[i] = LayerMode("swa", None)
        elif i in [2, 7, 12, 17]:
            xlayer_4full[i] = LayerMode("full", 2)
        else:
            xlayer_4full[i] = LayerMode("reuse", 2)

    # 7 Full + 21 Reuse
    xlayer_7full = {}
    for i in range(28):
        if i < 2:
            xlayer_7full[i] = LayerMode("swa", None)
        elif i in [2, 5, 8, 11, 14, 17, 20]:
            xlayer_7full[i] = LayerMode("full", 2)
        else:
            xlayer_7full[i] = LayerMode("reuse", 2)

    # 4 Full + 4 Reindex + 20 Reuse (paper-like)
    xlayer_reindex = load_layer_modes("configs/layer_modes.yaml")

    configs = [
        # SWA only
        {
            "id": "window_only",
            "m": 1, "K": 0, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "Window only (n_win=128, no compression)",
        },
        # No compression, just Top-K selection (m=1 → no mean pooling)
        {
            "id": "topk_m1_K128",
            "m": 1, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "Top-K selection only (m=1, K=128, no compression)",
        },
        # CSA2 with varying K
        {
            "id": "csa2_m2_K64",
            "m": 2, "K": 64, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "CSA2 m=2, K=64",
        },
        {
            "id": "csa2_m2_K128",
            "m": 2, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "CSA2 m=2, K=128",
        },
        {
            "id": "csa2_m2_K256",
            "m": 2, "K": 256, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "CSA2 m=2, K=256",
        },
        # Scorer comparison
        {
            "id": "csa2_m2_K128_rand",
            "m": 2, "K": 128, "n_win": 128, "scorer": "random",
            "layer_modes": None,
            "desc": "CSA2 m=2, K=128, random scorer",
        },
        {
            "id": "csa2_m2_K128_recency",
            "m": 2, "K": 128, "n_win": 128, "scorer": "recency",
            "layer_modes": None,
            "desc": "CSA2 m=2, K=128, recency scorer",
        },
        # Higher compression
        {
            "id": "csa2_m4_K128",
            "m": 4, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": None,
            "desc": "CSA2 m=4, K=128 (aggressive compression)",
        },
        # Cross-layer configs
        {
            "id": "xlayer_4full",
            "m": 2, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": xlayer_4full,
            "desc": "Cross-layer: 2SWA + 4Full + 22Reuse",
        },
        {
            "id": "xlayer_7full",
            "m": 2, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": xlayer_7full,
            "desc": "Cross-layer: 2SWA + 7Full + 19Reuse",
        },
        {
            "id": "xlayer_reindex",
            "m": 2, "K": 128, "n_win": 128, "scorer": "relu_sum",
            "layer_modes": xlayer_reindex,
            "desc": "Cross-layer: 2SWA + 4Full + 2Reindex + 20Reuse (paper-like)",
        },
    ]

    return configs


def build_csa2_config(cfg):
    """Tạo CSA2Config từ experiment config dict."""
    if cfg["layer_modes"]:
        layer_modes = cfg["layer_modes"]
    else:
        layer_modes = {}
        for i in range(28):
            if cfg["K"] == 0:
                layer_modes[i] = LayerMode("swa", None)
            else:
                layer_modes[i] = LayerMode("full", cfg["m"])

    return CSA2Config(
        m=cfg["m"],
        K=cfg["K"],
        n_win=cfg["n_win"],
        scorer=cfg["scorer"],
        layer_modes=layer_modes,
        enabled=True,
    )


def main():
    seed = 42
    torch.manual_seed(seed)
    context_lengths = [1024, 2048, 4096]
    num_ppl_segments = 4  # Giảm vì token-by-token decode chậm
    decode_tokens = 32  # Giảm cho an toàn VRAM
    fidelity_tokens = 32  # Tokens để evaluate fidelity

    print("=" * 70)
    print("SPRINT 3: CSA2 EXPERIMENTS (Fixed — decode-mode CSA2)")
    print("=" * 70)
    sys.stdout.flush()

    # Load model
    print("\n[1/4] Loading model...")
    sys.stdout.flush()
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained(
        "models/Qwen3-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    # Load data
    print("[2/4] Loading data...")
    sys.stdout.flush()
    text = load_wikitext103()

    configs = get_experiment_configs()
    print(f"[3/4] Running {len(configs)} configs × {len(context_lengths)} N values...")
    sys.stdout.flush()

    all_rows = []
    passkey_rows = []

    for ci, cfg in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"Config {ci+1}/{len(configs)}: {cfg['id']} — {cfg['desc']}")
        print(f"{'='*60}")
        sys.stdout.flush()

        csa2_config = build_csa2_config(cfg)

        for N in context_lengths:
            clear_gpu()
            t0 = time.time()

            # --- PPL + BPB ---
            segments = tokenize_and_chunk(text, tokenizer, N, num_segments=num_ppl_segments, seed=seed)

            ppl_result = evaluate_ppl_csa2(
                model, tokenizer, segments,
                hook_fn=hook_csa2,
                unhook_fn=unhook_csa2,
                csa2_config=csa2_config,
                reset_fn=reset_cross_layer_states,
                device="cuda",
                max_segments=num_ppl_segments,
            )
            # Ensure unhooked after PPL
            unhook_csa2(model)

            print(f"  N={N}: PPL={ppl_result['avg_ppl']:.2f}, BPB={ppl_result['avg_bpb']:.4f}")
            sys.stdout.flush()

            # --- Fidelity ---
            clear_gpu()
            fidelity_N = min(N, 1024)
            segs_fidelity = tokenize_and_chunk(text, tokenizer, fidelity_N, num_segments=1, seed=seed)
            seg_for_fidelity = segs_fidelity[0]

            try:
                fidelity = compute_fidelity_decode(
                    model, seg_for_fidelity,
                    hook_fn=hook_csa2,
                    unhook_fn=unhook_csa2,
                    csa2_config=csa2_config,
                    reset_fn=reset_cross_layer_states,
                    n_eval_tokens=fidelity_tokens,
                )
            except Exception as e:
                print(f"  [WARN] Fidelity failed: {e}")
                fidelity = {"top1_agreement": -1.0, "kl_divergence": -1.0}
            # Ensure unhooked
            unhook_csa2(model)

            print(f"  Fidelity: Top1={fidelity['top1_agreement']:.4f}, KL={fidelity['kl_divergence']:.4f}")
            sys.stdout.flush()

            # --- Latency ---
            clear_gpu()
            hook_csa2(model, csa2_config)
            reset_cross_layer_states()

            input_for_bench = segments[0].to("cuda")
            try:
                pf = bench_prefill(model, input_for_bench, warmup=2, repeats=3)
            except Exception as e:
                print(f"  [WARN] Prefill bench failed: {e}")
                pf = {"prefill_mean_ms": -1, "prefill_std_ms": -1, "peak_vram_mib": -1}

            clear_gpu()
            try:
                dc = bench_decode(model, input_for_bench, decode_tokens=decode_tokens, warmup=1, repeats=2)
            except Exception as e:
                print(f"  [WARN] Decode bench failed: {e}")
                dc = {"decode_mean_ms_per_token": -1, "decode_std_ms_per_token": -1}
            unhook_csa2(model)

            print(f"  Latency: prefill={pf['prefill_mean_ms']:.1f}ms, decode={dc['decode_mean_ms_per_token']:.2f}ms/tok")
            sys.stdout.flush()

            # --- KV Memory (theoretical) ---
            if cfg.get("layer_modes"):
                layer_modes = cfg["layer_modes"]
                swa_count = sum(1 for lm in layer_modes.values() if lm.mode == "swa")
                full_count = sum(1 for lm in layer_modes.values() if lm.mode == "full")
                reindex_count = sum(1 for lm in layer_modes.values() if lm.mode == "reindex")
                reuse_count = sum(1 for lm in layer_modes.values() if lm.mode == "reuse")
                mem = qwen3_csa2_memory(
                    N, m=cfg["m"], K=cfg["K"], n_win=cfg["n_win"],
                    n_swa_layers=swa_count, n_full_layers=full_count,
                    n_reindex_layers=reindex_count, n_reuse_layers=reuse_count,
                )
            elif cfg["K"] == 0:
                mem = qwen3_csa2_memory(
                    N, m=1, K=0, n_win=cfg["n_win"],
                    n_swa_layers=28, n_full_layers=0,
                    n_reindex_layers=0, n_reuse_layers=0,
                )
            else:
                mem = qwen3_csa2_memory(
                    N, m=cfg["m"], K=cfg["K"], n_win=cfg["n_win"],
                    n_swa_layers=0, n_full_layers=28,
                    n_reindex_layers=0, n_reuse_layers=0,
                )

            elapsed = time.time() - t0
            row = {
                "config": cfg["id"],
                "N": N,
                "m": cfg["m"],
                "K": cfg["K"],
                "n_win": cfg["n_win"],
                "scorer": cfg["scorer"],
                "ppl": round(ppl_result["avg_ppl"], 4),
                "bpb": round(ppl_result["avg_bpb"], 6),
                "top1_agreement": fidelity["top1_agreement"],
                "kl_divergence": fidelity["kl_divergence"],
                "prefill_mean_ms": pf["prefill_mean_ms"],
                "prefill_std_ms": pf["prefill_std_ms"],
                "decode_mean_ms_per_token": dc["decode_mean_ms_per_token"],
                "decode_std_ms_per_token": dc["decode_std_ms_per_token"],
                "peak_vram_mib": pf.get("peak_vram_mib", -1),
                "kv_memory_mib": round(mem["mib"], 2),
                "kv_bytes_per_token": round(mem["bytes_per_token"], 0),
                "compression_ratio": round(mem["compression_ratio"], 2),
                "savings_percent": round(mem["savings_percent"], 1),
                "elapsed_sec": round(elapsed, 1),
            }
            all_rows.append(row)

            print(f"  Memory: {mem['mib']:.1f} MiB, ratio={mem['compression_ratio']:.2f}x, "
                  f"savings={mem['savings_percent']:.0f}% | took {elapsed:.0f}s")
            sys.stdout.flush()

            # --- Passkey (only for key configs) ---
            key_configs = ["topk_m1_K128", "csa2_m2_K128", "csa2_m2_K128_rand", 
                          "csa2_m4_K128", "xlayer_reindex", "window_only"]
            if cfg["id"] in key_configs:
                clear_gpu()
                hook_csa2(model, csa2_config)
                passkey_depths = [10, 30, 50, 70, 90]
                passkey_trials = 3
                for depth in passkey_depths:
                    num_correct = 0
                    for trial in range(passkey_trials):
                        reset_cross_layer_states()
                        trial_seed = seed + trial * 1000 + int(depth * 10)
                        try:
                            ids, expected = generate_passkey_data(tokenizer, N, depth, seed=trial_seed)
                            ids = ids.to("cuda")
                            outputs = model.generate(ids, max_new_tokens=10, do_sample=False, temperature=1.0)
                            predicted = tokenizer.decode(outputs[0, ids.shape[1]:], skip_special_tokens=True).strip()
                            if expected in predicted:
                                num_correct += 1
                        except Exception as e:
                            print(f"    [WARN] Passkey {cfg['id']} N={N} d={depth}%: {e}")

                    accuracy = num_correct / passkey_trials
                    passkey_rows.append({
                        "config": cfg["id"],
                        "N": N,
                        "depth_percent": depth,
                        "passkey_accuracy": accuracy,
                        "num_correct": num_correct,
                        "num_trials": passkey_trials,
                    })
                unhook_csa2(model)
                print(f"  Passkey: done")
                sys.stdout.flush()

    # Save results
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    df = pd.DataFrame(all_rows)
    df.to_csv("results/experiments.csv", index=False)
    print(f"\nSaved results/experiments.csv ({len(df)} rows)")
    print(df[["config", "N", "ppl", "bpb", "top1_agreement", "kl_divergence",
              "kv_memory_mib", "compression_ratio"]].to_string(index=False))

    if passkey_rows:
        df_pk = pd.DataFrame(passkey_rows)
        df_pk.to_csv("results/passkey_experiments.csv", index=False)
        print(f"\nSaved results/passkey_experiments.csv ({len(df_pk)} rows)")

    print("\n" + "=" * 60)
    print("SPRINT 3 EXPERIMENTS COMPLETE")
    print("=" * 60)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
