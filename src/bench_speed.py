"""
bench_speed.py — Đo Prefill Latency và Decode Latency.

Tham chiếu:
- DeepSeek-V4.1-Flash §3.2 — Serving throughput
- Dùng CUDA events cho timing chính xác (không bị CPU overhead)
"""

import gc
from typing import Dict, List

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer


def _clear_cache():
    """Giải phóng GPU cache."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def bench_prefill(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    device: str = "cuda",
    warmup: int = 3,
    repeats: int = 10,
) -> Dict[str, float]:
    """
    Đo prefill latency (ms).

    Prefill = thời gian forward pass cho toàn bộ context.

    Returns:
        Dict: mean_ms, std_ms, peak_vram_mib
    """
    input_ids = input_ids.to(device)

    # Warmup
    for _ in range(warmup):
        _ = model(input_ids=input_ids, use_cache=False)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        _ = model(input_ids=input_ids, use_cache=False)
        end.record()

        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    mean_ms = sum(times_ms) / len(times_ms)
    if len(times_ms) > 1:
        variance = sum((t - mean_ms) ** 2 for t in times_ms) / (len(times_ms) - 1)
        std_ms = variance ** 0.5
    else:
        std_ms = 0.0

    return {
        "prefill_mean_ms": round(mean_ms, 2),
        "prefill_std_ms": round(std_ms, 2),
        "peak_vram_mib": round(peak_vram, 1),
        "context_length": input_ids.shape[1],
    }


@torch.no_grad()
def bench_decode(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    decode_tokens: int = 64,
    device: str = "cuda",
    warmup: int = 2,
    repeats: int = 5,
) -> Dict[str, float]:
    """
    Đo decode latency (ms/token).

    Decode = sinh token mới (auto-regressive), 1 token tại 1 thời điểm.

    Returns:
        Dict: decode_mean_ms_per_token, decode_std_ms_per_token
    """
    input_ids = input_ids.to(device)

    # Warmup
    for _ in range(warmup):
        _ = model.generate(
            input_ids=input_ids,
            max_new_tokens=decode_tokens,
            do_sample=False,
        )

    _clear_cache()
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        _ = model.generate(
            input_ids=input_ids,
            max_new_tokens=decode_tokens,
            do_sample=False,
        )
        end.record()

        torch.cuda.synchronize()
        total_ms = start.elapsed_time(end)
        times_ms.append(total_ms / decode_tokens)

    mean_ms = sum(times_ms) / len(times_ms)
    if len(times_ms) > 1:
        variance = sum((t - mean_ms) ** 2 for t in times_ms) / (len(times_ms) - 1)
        std_ms = variance ** 0.5
    else:
        std_ms = 0.0

    return {
        "decode_mean_ms_per_token": round(mean_ms, 3),
        "decode_std_ms_per_token": round(std_ms, 3),
        "decode_tokens": decode_tokens,
        "context_length": input_ids.shape[1],
    }


def bench_full(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    decode_tokens: int = 64,
    device: str = "cuda",
    warmup: int = 3,
    repeats: int = 10,
) -> Dict[str, float]:
    """
    Đo cả prefill và decode.

    Returns:
        Dict kết hợp prefill + decode metrics.
    """
    prefill = bench_prefill(model, input_ids, device, warmup, repeats)
    _clear_cache()
    decode = bench_decode(model, input_ids, decode_tokens, device,
                          warmup=min(warmup, 2), repeats=min(repeats, 5))

    return {**prefill, **decode}


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained(
        "models/Qwen3-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    # Quick test with N=512
    prompt = "Hello world " * 64
    ids = tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True)

    result = bench_full(model, ids, decode_tokens=16, warmup=2, repeats=3)
    for k, v in result.items():
        print(f"  {k}: {v}")
    print("BENCH OK")

