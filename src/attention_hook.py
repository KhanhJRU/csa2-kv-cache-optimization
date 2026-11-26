"""
attention_hook.py — Monkeypatch Qwen3Attention để áp dụng CSA2.

Thay thế forward() của Qwen3Attention → CSA2 attention:
1. Prefill (S > 1): Giữ nguyên full causal attention (cần mask!)
2. Decode (S = 1): Áp dụng CSA2 sparse attention
3. Hỗ trợ cross-layer reuse

Tham chiếu:
- Qwen3Attention.forward signature (transformers/models/qwen3/modeling_qwen3.py)
- CSA2 pipeline (csa2_lite.py)
- DeepSeek-V4.1-Flash §2.3: CSA2 chỉ áp dụng cho DECODE, prefill giữ nguyên
"""

import functools
from typing import Dict, Optional, Tuple

import torch
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    apply_rotary_pos_emb,
    repeat_kv,
)

from .csa2_lite import compress_kv, topk_select, SCORERS
from .cross_layer_reuse import CrossLayerState, LayerMode, process_layer


class CSA2Config:
    """Cấu hình CSA2 cho hooking."""

    def __init__(
        self,
        m: int = 2,
        K: int = 128,
        n_win: int = 128,
        scorer: str = "relu_sum",
        layer_modes: Optional[Dict[int, LayerMode]] = None,
        enabled: bool = True,
    ):
        self.m = m
        self.K = K
        self.n_win = n_win
        self.scorer = scorer
        self.layer_modes = layer_modes or {}
        self.enabled = enabled

    def get_layer_mode(self, layer_idx: int) -> Optional[LayerMode]:
        return self.layer_modes.get(layer_idx)


# Global state
_csa2_config: Optional[CSA2Config] = None
_cross_layer_states: Dict[int, CrossLayerState] = {}
_layer_infos: Dict[int, dict] = {}
_original_forwards: Dict[int, callable] = {}


def get_layer_infos() -> Dict[int, dict]:
    """Trả về thông tin CSA2 từ lần forward gần nhất."""
    return _layer_infos.copy()


def reset_cross_layer_states():
    """Reset state giữa các forward pass."""
    global _cross_layer_states, _layer_infos
    _cross_layer_states = {}
    _layer_infos = {}


def _csa2_forward(
    self: Qwen3Attention,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values=None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    CSA2-enhanced forward cho Qwen3Attention.

    Flow:
    1. Project Q, K, V (giữ nguyên Qwen3)
    2. Apply RoPE (giữ nguyên Qwen3)
    3. Update KV cache nếu có
    4. Nếu PREFILL (S > 1): full causal attention (giữ mask!)
    5. Nếu DECODE (S = 1): CSA2 sparse attention
    
    QUAN TRỌNG: CSA2 chỉ áp dụng cho decode (S=1).
    Khi prefill, cần full causal mask để đảm bảo tính autoregressive.
    """
    global _cross_layer_states, _layer_infos

    config = _csa2_config
    layer_idx = self.layer_idx

    if config is None or not config.enabled:
        return _original_forwards[layer_idx](
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, **kwargs
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # 1. Project Q, K, V
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    # 2. Apply RoPE
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # 3. Update KV cache
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, layer_idx)

    B, H_q, S, d = query_states.shape
    B, H_kv, N, d = key_states.shape

    # ================================================================
    # PREFILL (S > 1): Full causal attention — KHÔNG áp dụng CSA2
    # Lý do: CSA2 compression chỉ có ý nghĩa khi decode token-by-token.
    # Trong prefill, cần full causal attention để đảm bảo:
    #   - Token t chỉ attend tokens 0..t-1 (autoregressive)
    #   - Attention mask được áp dụng đúng
    # ================================================================
    if S > 1:
        # Expand KV for GQA
        key_exp = repeat_kv(key_states, self.num_key_value_groups)
        val_exp = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_exp.transpose(2, 3)) * self.scaling

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :N]
            attn_weights = attn_weights + causal_mask

        attn_weights = torch.nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, val_exp)

        _layer_infos[layer_idx] = {"mode": "prefill_full", "S": S, "N": N}

        # Output projection
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    # ================================================================
    # DECODE (S = 1): CSA2 sparse attention
    # Pipeline: window + compress prefix + score + top-K + attend
    # ================================================================

    layer_mode = config.get_layer_mode(layer_idx)

    if layer_mode is None or layer_mode.mode == "swa":
        # SWA-only: sliding window
        n_win = config.n_win if layer_mode and layer_mode.mode == "swa" else N
        win_start = max(0, N - n_win)
        win_K = key_states[:, :, win_start:, :]
        win_V = value_states[:, :, win_start:, :]

        win_K_exp = repeat_kv(win_K, self.num_key_value_groups)
        win_V_exp = repeat_kv(win_V, self.num_key_value_groups)

        # S=1: query attends to window, no causal masking needed
        # (single query token can see everything before it)
        attn_weights = torch.matmul(query_states, win_K_exp.transpose(2, 3)) * self.scaling
        attn_weights = torch.nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, win_V_exp)

        _layer_infos[layer_idx] = {"mode": "swa", "n_attend": win_K.shape[2]}

    else:
        # CSA2 mode: full / reindex / reuse
        m = layer_mode.m if layer_mode.m is not None else config.m
        win_start = max(0, N - config.n_win)

        # Prefix (phần trước window)
        prefix_K = key_states[:, :, :win_start, :]
        prefix_V = value_states[:, :, :win_start, :]

        # Window KV (thô, không nén)
        win_K = key_states[:, :, win_start:, :]
        win_V = value_states[:, :, win_start:, :]

        if prefix_K.shape[2] > 0:
            # Get or init cross-layer state
            prev_state = _cross_layer_states.get(layer_idx - 1, CrossLayerState())

            # Process layer (compress + score + select)
            sel_K, sel_V, sel_idx, new_state = process_layer(
                layer_idx=layer_idx,
                mode=layer_mode,
                query=query_states,  # (B, H_q, 1, d)
                key=prefix_K,
                value=prefix_V,
                state=prev_state,
                K=config.K,
                scorer_name=config.scorer,
                scaling=self.scaling,
            )
            _cross_layer_states[layer_idx] = new_state

            # Concat selected + window
            if sel_K.shape[2] > 0:
                full_K = torch.cat([sel_K, win_K], dim=2)
                full_V = torch.cat([sel_V, win_V], dim=2)
            else:
                full_K = win_K
                full_V = win_V

            _layer_infos[layer_idx] = {
                "mode": layer_mode.mode,
                "m": m,
                "n_selected": sel_K.shape[2],
                "n_window": win_K.shape[2],
                "n_attend": full_K.shape[2],
                "prefix_len": prefix_K.shape[2],
            }
        else:
            # No prefix → just window
            full_K = win_K
            full_V = win_V
            _cross_layer_states[layer_idx] = _cross_layer_states.get(
                layer_idx - 1, CrossLayerState()
            )

            _layer_infos[layer_idx] = {
                "mode": layer_mode.mode,
                "n_attend": win_K.shape[2],
                "prefix_len": 0,
            }

        # Expand KV cho GQA
        full_K_exp = repeat_kv(full_K, self.num_key_value_groups)
        full_V_exp = repeat_kv(full_V, self.num_key_value_groups)

        # Attend — S=1, no causal mask needed
        attn_weights = torch.matmul(query_states, full_K_exp.transpose(2, 3)) * self.scaling
        attn_weights = torch.nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, full_V_exp)

    # Output projection
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)

    return attn_output, None


def hook_csa2(model, csa2_config: CSA2Config):
    """
    Apply CSA2 hook to all attention layers.

    Args:
        model: Qwen3ForCausalLM
        csa2_config: CSA2Config
    """
    global _csa2_config, _original_forwards

    _csa2_config = csa2_config
    _original_forwards = {}
    reset_cross_layer_states()

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        _original_forwards[i] = attn.forward.__func__ if hasattr(attn.forward, '__func__') else attn.forward
        attn.forward = functools.partial(_csa2_forward, attn)

    print(f"[CSA2] Hooked {len(model.model.layers)} layers | "
          f"m={csa2_config.m} K={csa2_config.K} n_win={csa2_config.n_win} "
          f"scorer={csa2_config.scorer}")


def unhook_csa2(model):
    """Remove CSA2 hooks, restore original attention."""
    global _csa2_config, _original_forwards

    # Restore original forward from class
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.forward = Qwen3Attention.forward.__get__(attn, Qwen3Attention)

    _csa2_config = None
    _original_forwards = {}
    reset_cross_layer_states()
    print("[CSA2] Unhooked — restored original attention")
