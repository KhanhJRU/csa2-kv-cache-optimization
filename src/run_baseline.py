"""
run_baseline.py — Sprint 1: Chạy toàn bộ baseline measurements.
Lưu kết quả vào results/baseline.csv
"""

import gc
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_wikitext103, tokenize_and_chunk, generate_passkey_data
from src.eval_ppl import evaluate_ppl_over_segments
from src.bench_speed import bench_prefill, bench_decode


def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main():
    seed = 42
    torch.manual_seed(seed)
    context_lengths = [1024, 2048, 4096]
    num_ppl_segments = 16
    passkey_depths = [10, 30, 50, 70, 90]
    passkey_trials = 5
    decode_tokens = 64

    print("=" * 60)
    print("SPRINT 1: BASELINE MEASUREMENTS")
    print("=" * 60)

    # Load model
    print("\n[1/5] Loading model...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained(
        "models/Qwen3-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.1f}s")
    print(f"  GPU mem: {torch.cuda.memory_allocated()/2**20:.0f} MiB")

    # Load data
    print("\n[2/5] Loading WikiText-103...")
    text = load_wikitext103()
    print(f"  Text: {len(text):,} chars")

    rows = []

    # PPL + BPB
    print("\n[3/5] Computing PPL + BPB...")
    for N in context_lengths:
        clear_gpu()
        segments = tokenize_and_chunk(text, tokenizer, N, num_segments=num_ppl_segments, seed=seed)
        result = evaluate_ppl_over_segments(model, tokenizer, segments, device="cuda")
        print(f"  N={N}: PPL={result['avg_ppl']:.2f}, BPB={result['avg_bpb']:.4f}, "
              f"segments={result['num_segments']}, tokens={result['total_tokens']}")

        row = {
            "config": "baseline",
            "N": N,
            "ppl": round(result["avg_ppl"], 4),
            "bpb": round(result["avg_bpb"], 6),
            "num_segments": result["num_segments"],
            "total_tokens": result["total_tokens"],
        }
        rows.append(row)

    # Latency
    print("\n[4/5] Benchmarking latency...")
    for N in context_lengths:
        clear_gpu()
        segments = tokenize_and_chunk(text, tokenizer, N, num_segments=1, seed=seed)
        input_ids = segments[0].to("cuda")

        # Prefill
        pf = bench_prefill(model, input_ids, warmup=3, repeats=10)
        print(f"  N={N} prefill: {pf['prefill_mean_ms']:.1f} ± {pf['prefill_std_ms']:.1f} ms, "
              f"peak VRAM={pf['peak_vram_mib']:.0f} MiB")

        clear_gpu()

        # Decode
        dc = bench_decode(model, input_ids, decode_tokens=decode_tokens, warmup=2, repeats=5)
        print(f"  N={N} decode:  {dc['decode_mean_ms_per_token']:.2f} ± "
              f"{dc['decode_std_ms_per_token']:.2f} ms/token")

        # Update row
        for row in rows:
            if row["N"] == N and row["config"] == "baseline":
                row["prefill_mean_ms"] = pf["prefill_mean_ms"]
                row["prefill_std_ms"] = pf["prefill_std_ms"]
                row["decode_mean_ms_per_token"] = dc["decode_mean_ms_per_token"]
                row["decode_std_ms_per_token"] = dc["decode_std_ms_per_token"]
                row["peak_vram_mib"] = pf["peak_vram_mib"]
                break

    # Passkey
    print("\n[5/5] Passkey retrieval...")
    passkey_rows = []
    for N in context_lengths:
        for depth in passkey_depths:
            num_correct = 0
            for trial in range(passkey_trials):
                clear_gpu()
                trial_seed = seed + trial * 1000 + int(depth * 10)
                try:
                    input_ids, expected = generate_passkey_data(
                        tokenizer, N, depth, seed=trial_seed
                    )
                    input_ids = input_ids.to("cuda")

                    outputs = model.generate(
                        input_ids=input_ids,
                        max_new_tokens=10,
                        do_sample=False,
                        temperature=1.0,
                    )
                    new_tokens = outputs[0, input_ids.shape[1]:]
                    predicted = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                    if expected in predicted:
                        num_correct += 1
                except Exception as e:
                    print(f"    [WARN] N={N} d={depth}% trial={trial}: {e}")

            accuracy = num_correct / passkey_trials
            print(f"  N={N} depth={depth}%: {num_correct}/{passkey_trials} = {accuracy:.0%}")
            passkey_rows.append({
                "config": "baseline",
                "N": N,
                "depth_percent": depth,
                "passkey_accuracy": accuracy,
                "num_correct": num_correct,
                "num_trials": passkey_trials,
            })

    # Merge passkey into main rows (average over depths)
    for row in rows:
        N = row["N"]
        pk_this_N = [p for p in passkey_rows if p["N"] == N]
        if pk_this_N:
            row["passkey_avg_accuracy"] = round(
                sum(p["passkey_accuracy"] for p in pk_this_N) / len(pk_this_N), 4
            )

    # KV memory (theoretical)
    kv_bytes_per_token = 114688  # 112 KiB from model_info.py
    for row in rows:
        N = row["N"]
        row["kv_memory_mib"] = round(kv_bytes_per_token * N / (1024**2), 2)
        row["kv_bytes_per_token"] = kv_bytes_per_token

    # Save
    df = pd.DataFrame(rows)
    df.to_csv("results/baseline.csv", index=False)
    print(f"\n--- Saved results/baseline.csv ---")
    print(df.to_string(index=False))

    # Save passkey detail
    df_pk = pd.DataFrame(passkey_rows)
    df_pk.to_csv("results/passkey_baseline.csv", index=False)
    print(f"\n--- Saved results/passkey_baseline.csv ---")
    print(df_pk.to_string(index=False))

    print("\n" + "=" * 60)
    print("SPRINT 1 BASELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

