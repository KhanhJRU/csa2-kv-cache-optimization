"""
eval_ppl.py — Đo Perplexity (PPL) và Bits-per-Byte (BPB).

Có 2 cách đo PPL:
1. compute_ppl_segment(): Full forward (không có CSA2 hook). Dùng cho baseline.
2. compute_ppl_with_kv_cache(): Prefill bình thường → rồi decode token-by-token
   với CSA2 hook. Đúng cách đo cho KV cache compression.

Tham chiếu:
- PPL: H2O (Zhang et al. 2023), SnapKV (Li et al. 2024)
- BPB: DeepSeek-V4.1-Flash (arXiv:2609.19969) §4.3.2
- BPB = NLL_total / num_bytes_UTF8 / ln(2)
"""

import math
from typing import Dict, List, Optional, Callable

import torch
from torch.nn import CrossEntropyLoss
from transformers import PreTrainedModel, PreTrainedTokenizer


@torch.no_grad()
def compute_ppl_segment(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Tính PPL và NLL cho 1 segment (full forward, không CSA2).
    Dùng cho BASELINE measurement.

    Args:
        model: Mô hình CausalLM.
        input_ids: Tensor (1, N).
        device: Device.

    Returns:
        Dict với keys: ppl, nll, n_tokens
    """
    input_ids = input_ids.to(device)
    seq_len = input_ids.shape[1]

    outputs = model(input_ids=input_ids, use_cache=False)
    logits = outputs.logits  # (1, N, V)

    # Shift: predict token t+1 from position t
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss_fn = CrossEntropyLoss(reduction="none")
    losses = loss_fn(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )  # (N-1,)

    nll = losses.sum().item()
    n_tokens = seq_len - 1
    avg_nll = nll / n_tokens
    ppl = math.exp(min(avg_nll, 100))  # cap to avoid overflow

    return {"ppl": ppl, "nll": nll, "n_tokens": n_tokens, "avg_nll": avg_nll}


@torch.no_grad()
def compute_ppl_with_kv_cache(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    hook_fn: Optional[Callable] = None,
    unhook_fn: Optional[Callable] = None,
    csa2_config=None,
    reset_fn: Optional[Callable] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Tính PPL bằng cách dùng KV cache: 
    1. Prefill KHÔNG có CSA2 (full causal attention)
    2. Áp dụng CSA2 hook  
    3. Decode token-by-token, tính loss mỗi step

    Cách này đúng cho KV cache compression vì:
    - Prefill tạo KV cache đầy đủ (giống thực tế)
    - CSA2 nén/chọn KV cache khi decode
    - Mỗi token decode chỉ có 1 query (S=1) → CSA2 hoạt động đúng

    Args:
        model: Mô hình CausalLM.
        input_ids: Tensor (1, N) — context tokens.
        hook_fn: Hàm hook CSA2 (hook_csa2).
        unhook_fn: Hàm unhook (unhook_csa2).
        csa2_config: CSA2Config.
        reset_fn: Hàm reset cross-layer states.
        device: Device.

    Returns:
        Dict: ppl, nll, n_tokens
    """
    input_ids = input_ids.to(device)
    N = input_ids.shape[1]

    # Phương pháp: dùng full sequence, so sánh next-token prediction
    # Với CSA2 hooked: prefill sẽ dùng full attention (S > 1 branch)
    # → KV cache sẽ được xây dựng đầy đủ
    # → Các bước decode sau sẽ dùng CSA2 compression
    
    # Nhưng vì chúng ta không thực sự decode từng token,
    # ta dùng cách: forward toàn bộ sequence MỘT LẦN
    # Với CSA2 hook, prefill path vẫn dùng full causal attention
    # → Kết quả giống baseline!
    
    # Vậy cách đúng: forward từng token một (token-by-token)
    # Nhưng quá chậm cho N=4096.
    
    # Cách tối ưu: Prefill N-P tokens (context) → decode P tokens cuối
    # Đo PPL trên P tokens cuối
    
    # Prefill 90% tokens → decode 10% cuối (cân bằng tốc độ vs coverage)
    prefill_ratio = 0.90
    n_prefill = max(1, int(N * prefill_ratio))
    n_decode = N - n_prefill
    
    if n_decode < 2:
        # Too short, fallback to full forward
        return compute_ppl_segment(model, input_ids, device)
    
    # Step 1: Prefill with CSA2 hooked (uses full attention for S > 1)
    if hook_fn is not None and csa2_config is not None:
        hook_fn(model, csa2_config)
    if reset_fn is not None:
        reset_fn()
    
    prefill_ids = input_ids[:, :n_prefill]
    outputs = model(input_ids=prefill_ids, use_cache=True)
    past_kv = outputs.past_key_values
    
    # Step 2: Decode token-by-token with CSA2
    # Feed token at position t → logits predict token at position t+1
    # So loss = CE(logits, input_ids[:, t+1])
    total_nll = 0.0
    n_tokens = 0
    
    for t in range(n_prefill, N - 1):  # -1 vì cần token t+1 làm target
        if reset_fn is not None:
            reset_fn()
        
        # Feed token tại vị trí t
        cur_ids = input_ids[:, t:t+1]  # (1, 1)
        
        # Forward with KV cache (S=1 → CSA2 applies!)
        outputs = model(input_ids=cur_ids, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        
        # Loss: logits predict token at position t+1
        logits = outputs.logits[:, -1, :]  # (1, V)
        target = input_ids[:, t + 1]  # (1,) — NEXT token
        
        loss = CrossEntropyLoss(reduction="sum")(logits, target)
        total_nll += loss.item()
        n_tokens += 1
    
    if unhook_fn is not None:
        unhook_fn(model)
    
    avg_nll = total_nll / n_tokens if n_tokens > 0 else 0
    ppl = math.exp(min(avg_nll, 100))
    
    return {
        "ppl": ppl, 
        "nll": total_nll, 
        "n_tokens": n_tokens, 
        "avg_nll": avg_nll,
        "n_prefill": n_prefill,
        "n_decode": n_tokens,  # actual decode tokens evaluated
    }


@torch.no_grad()
def compute_bpb(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    input_ids: torch.Tensor,
    device: str = "cuda",
) -> float:
    """
    Tính Bits-per-Byte (BPB).

    BPB = NLL_total / num_bytes_UTF8 / ln(2)
    """
    result = compute_ppl_segment(model, input_ids, device)
    nll_total = result["nll"]

    text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    num_bytes = len(text.encode("utf-8"))

    if num_bytes == 0:
        return float("inf")

    bpb = nll_total / num_bytes / math.log(2)
    return bpb


def evaluate_ppl_over_segments(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    segments: List[torch.Tensor],
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Tính PPL, BPB trung bình qua nhiều segments.
    Dùng cho BASELINE (không CSA2).

    Returns:
        Dict: avg_ppl, avg_bpb, total_tokens, num_segments
    """
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    for seg in segments:
        seg = seg.to(device)
        result = compute_ppl_segment(model, seg, device)
        total_nll += result["nll"]
        total_tokens += result["n_tokens"]

        text = tokenizer.decode(seg[0], skip_special_tokens=True)
        total_bytes += len(text.encode("utf-8"))

    avg_nll = total_nll / total_tokens if total_tokens > 0 else 0
    avg_ppl = math.exp(min(avg_nll, 100))
    avg_bpb = total_nll / total_bytes / math.log(2) if total_bytes > 0 else float("inf")

    return {
        "avg_ppl": avg_ppl,
        "avg_bpb": avg_bpb,
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "num_segments": len(segments),
    }


def evaluate_ppl_csa2(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    segments: List[torch.Tensor],
    hook_fn: callable,
    unhook_fn: callable,
    csa2_config,
    reset_fn: callable,
    device: str = "cuda",
    max_segments: int = 8,
) -> Dict[str, float]:
    """
    Tính PPL, BPB trung bình với CSA2 hook.
    Dùng compute_ppl_with_kv_cache cho mỗi segment.

    Returns:
        Dict: avg_ppl, avg_bpb, total_tokens
    """
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    
    n_segs = min(len(segments), max_segments)

    for seg in segments[:n_segs]:
        seg = seg.to(device)
        result = compute_ppl_with_kv_cache(
            model, seg,
            hook_fn=hook_fn,
            unhook_fn=unhook_fn,
            csa2_config=csa2_config,
            reset_fn=reset_fn,
            device=device,
        )
        total_nll += result["nll"]
        total_tokens += result["n_tokens"]

        # BPB: count bytes for decoded tokens (only the decode portion)
        n_prefill = result.get("n_prefill", 0)
        decode_ids = seg[:, n_prefill:]
        text = tokenizer.decode(decode_ids[0], skip_special_tokens=True)
        total_bytes += len(text.encode("utf-8"))

    avg_nll = total_nll / total_tokens if total_tokens > 0 else 0
    avg_ppl = math.exp(min(avg_nll, 100))
    avg_bpb = total_nll / total_bytes / math.log(2) if total_bytes > 0 else float("inf")

    return {
        "avg_ppl": avg_ppl,
        "avg_bpb": avg_bpb,
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "num_segments": n_segs,
    }


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from data import load_wikitext103, tokenize_and_chunk

    print("Loading model and data...")
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained(
        "models/Qwen3-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    text = load_wikitext103()
    segments = tokenize_and_chunk(text, tokenizer, 1024, num_segments=4)

    result = evaluate_ppl_over_segments(model, tokenizer, segments)
    print(f"PPL: {result['avg_ppl']:.2f}")
    print(f"BPB: {result['avg_bpb']:.4f}")
    print(f"Segments: {result['num_segments']}, Tokens: {result['total_tokens']}")
