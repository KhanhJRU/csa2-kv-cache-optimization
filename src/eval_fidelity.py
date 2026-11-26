"""
eval_fidelity.py — Đo Top-1 Agreement và KL Divergence.

Phương pháp: So sánh logits của baseline vs CSA2 ở chế độ DECODE.
1. Prefill N-1 tokens (cả 2 đều dùng full attention)
2. Forward token cuối cùng (S=1) → CSA2 được áp dụng
3. So sánh logits tại token cuối

Lý do: CSA2 chỉ hoạt động khi S=1 (decode). Khi prefill (S>1),
cả baseline và CSA2 đều dùng full causal attention → giống nhau.

Tham chiếu:
- Top-1 Agreement: PyramidKV, H2O — % positions mà predicted token trùng baseline
- KL Divergence: H2O, PyramidKV — KL(P_baseline || P_method)
"""

import gc
import torch
import torch.nn.functional as F
from typing import Dict
from transformers import PreTrainedModel


@torch.no_grad()
def compute_fidelity_decode(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    hook_fn,
    unhook_fn,
    csa2_config,
    reset_fn,
    device: str = "cuda",
    n_eval_tokens: int = 64,
) -> Dict[str, float]:
    """
    So sánh logits baseline vs CSA2 ở chế độ decode.
    
    Pipeline:
    1. Lấy n_eval_tokens cuối cùng để evaluate
    2. Prefill context (N - n_eval_tokens tokens) → xây dựng KV cache
    3. Decode từng token, thu thập logits baseline và CSA2
    4. So sánh Top-1 Agreement và KL Divergence
    
    Args:
        model: Qwen3ForCausalLM
        input_ids: (1, N) — full sequence
        hook_fn: hook_csa2
        unhook_fn: unhook_csa2
        csa2_config: CSA2Config
        reset_fn: reset_cross_layer_states
        device: Device
        n_eval_tokens: Số token decode để evaluate (mặc định 64)
    
    Returns:
        Dict: top1_agreement, kl_divergence
    """
    input_ids = input_ids.to(device)
    N = input_ids.shape[1]
    
    n_eval = min(n_eval_tokens, N // 4)  # Tối đa 25% sequence
    n_context = N - n_eval
    
    if n_eval < 2:
        return {"top1_agreement": 1.0, "kl_divergence": 0.0}
    
    context_ids = input_ids[:, :n_context]
    eval_ids = input_ids[:, n_context:]  # (1, n_eval)
    
    # =============================================
    # Phase 1: Baseline decode (unhook)
    # =============================================
    unhook_fn(model)
    
    # Prefill context
    out = model(input_ids=context_ids, use_cache=True)
    past_kv_base = out.past_key_values
    
    baseline_logits = []
    for t in range(n_eval):
        cur_id = eval_ids[:, t:t+1]
        out = model(input_ids=cur_id, past_key_values=past_kv_base, use_cache=True)
        past_kv_base = out.past_key_values
        baseline_logits.append(out.logits[:, -1, :].cpu().float())  # (1, V) → CPU
    
    del past_kv_base, out
    gc.collect()
    torch.cuda.empty_cache()
    
    # =============================================
    # Phase 2: CSA2 decode (hook)
    # =============================================
    hook_fn(model, csa2_config)
    reset_fn()
    
    # Prefill context (CSA2 hook present but S > 1 → uses full attention)
    out = model(input_ids=context_ids, use_cache=True)
    past_kv_csa2 = out.past_key_values
    
    csa2_logits = []
    for t in range(n_eval):
        reset_fn()  # Reset cross-layer states each step
        cur_id = eval_ids[:, t:t+1]
        out = model(input_ids=cur_id, past_key_values=past_kv_csa2, use_cache=True)
        past_kv_csa2 = out.past_key_values
        csa2_logits.append(out.logits[:, -1, :].cpu().float())
    
    unhook_fn(model)
    del past_kv_csa2, out
    gc.collect()
    torch.cuda.empty_cache()
    
    # =============================================
    # Phase 3: Compare
    # =============================================
    # Stack: (n_eval, V)
    base_stack = torch.cat(baseline_logits, dim=0)  # (n_eval, V)
    csa2_stack = torch.cat(csa2_logits, dim=0)
    
    # Top-1 Agreement
    pred_base = base_stack.argmax(dim=-1)  # (n_eval,)
    pred_csa2 = csa2_stack.argmax(dim=-1)
    agreement = (pred_base == pred_csa2).float().mean().item()
    
    # KL Divergence (per token, trên CPU)
    total_kl = 0.0
    chunk_size = 16
    for start in range(0, n_eval, chunk_size):
        end = min(start + chunk_size, n_eval)
        p_base = F.softmax(base_stack[start:end], dim=-1)
        log_p_csa2 = F.log_softmax(csa2_stack[start:end], dim=-1)
        kl_chunk = F.kl_div(log_p_csa2, p_base, reduction="sum", log_target=False).item()
        total_kl += kl_chunk
    
    kl_per_token = total_kl / n_eval
    
    del base_stack, csa2_stack, baseline_logits, csa2_logits
    gc.collect()
    
    return {
        "top1_agreement": round(agreement, 6),
        "kl_divergence": round(kl_per_token, 6),
        "n_eval_tokens": n_eval,
    }
