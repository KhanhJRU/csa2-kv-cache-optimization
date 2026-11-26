"""
model_info.py — Đọc config Qwen3, assert thông số, tính bytes/token.

Tham chiếu:
- Bài báo DeepSeek-V4.1-Flash (arXiv:2609.19969), Phụ lục A
- Qwen3-0.6B config.json
"""

import json
import sys
from pathlib import Path


def load_model_config(model_dir: str = "models/Qwen3-0.6B") -> dict:
    """Đọc config.json từ thư mục model."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_model_params(config: dict) -> dict:
    """Trích xuất thông số attention từ config (KHÔNG hardcode)."""
    num_hidden_layers = config["num_hidden_layers"]
    num_attention_heads = config["num_attention_heads"]
    num_key_value_heads = config["num_key_value_heads"]
    max_position_embeddings = config.get("max_position_embeddings", 32768)

    # head_dim: đọc trực tiếp hoặc tính từ hidden_size
    if "head_dim" in config:
        head_dim = config["head_dim"]
    else:
        head_dim = config["hidden_size"] // num_attention_heads

    return {
        "num_hidden_layers": num_hidden_layers,         # L
        "num_attention_heads": num_attention_heads,       # H_q
        "num_key_value_heads": num_key_value_heads,       # H_kv
        "head_dim": head_dim,                             # d
        "hidden_size": config["hidden_size"],
        "max_position_embeddings": max_position_embeddings,
    }


def compute_kv_bytes_per_token(params: dict, dtype_bytes: int = 2) -> int:
    """
    Tính số bytes KV cache cần lưu cho MỖI token (full attention, bf16).

    Công thức (Phụ lục A, bài báo):
        bytes_per_token = 2 × L × H_kv × d × b

    Trong đó:
        2 = K + V
        L = num_hidden_layers
        H_kv = num_key_value_heads
        d = head_dim
        b = bytes per element (bf16 = 2)
    """
    L = params["num_hidden_layers"]
    H_kv = params["num_key_value_heads"]
    d = params["head_dim"]
    b = dtype_bytes

    return 2 * L * H_kv * d * b


def assert_qwen3_config(params: dict):
    """Assert thông số Qwen3-0.6B đúng như mong đợi."""
    assert params["num_hidden_layers"] == 28, \
        f"Expected 28 layers, got {params['num_hidden_layers']}"
    assert params["num_attention_heads"] == 16, \
        f"Expected 16 Q heads, got {params['num_attention_heads']}"
    assert params["num_key_value_heads"] == 8, \
        f"Expected 8 KV heads, got {params['num_key_value_heads']}"

    # Bytes per token check
    bpt = compute_kv_bytes_per_token(params)
    expected_bpt = 2 * 28 * 8 * params["head_dim"] * 2
    assert bpt == expected_bpt, f"Bytes/token mismatch: {bpt} != {expected_bpt}"

    # Nếu head_dim = 128 → 114688 bytes = 112 KiB
    if params["head_dim"] == 128:
        assert bpt == 114688, f"Expected 114688 bytes/token, got {bpt}"

    print(f"[OK] All assertions passed for Qwen3-0.6B")


def print_model_info(model_dir: str = "models/Qwen3-0.6B"):
    """In thông tin model và KV cache."""
    config = load_model_config(model_dir)
    params = get_model_params(config)
    bpt = compute_kv_bytes_per_token(params)

    print("=" * 60)
    print("MODEL INFO")
    print("=" * 60)
    print(f"  Model:              {config.get('model_type', 'unknown')}")
    print(f"  Hidden size:        {params['hidden_size']}")
    print(f"  Num layers (L):     {params['num_hidden_layers']}")
    print(f"  Num Q heads (H_q):  {params['num_attention_heads']}")
    print(f"  Num KV heads (H_kv):{params['num_key_value_heads']}")
    print(f"  Head dim (d):       {params['head_dim']}")
    print(f"  GQA ratio:          {params['num_attention_heads'] // params['num_key_value_heads']}x")
    print(f"  Max position:       {params['max_position_embeddings']}")
    print()
    print("KV CACHE (BF16)")
    print(f"  Bytes/token:        {bpt:,} bytes = {bpt / 1024:.1f} KiB")
    print(f"  KV @ N=1024:        {bpt * 1024 / 1024**2:.1f} MiB")
    print(f"  KV @ N=2048:        {bpt * 2048 / 1024**2:.1f} MiB")
    print(f"  KV @ N=4096:        {bpt * 4096 / 1024**2:.1f} MiB")
    print(f"  KV @ N=8192:        {bpt * 8192 / 1024**2:.1f} MiB")
    print("=" * 60)

    return params, bpt


if __name__ == "__main__":
    import os
    # Support running from Project root or src/
    model_dir = "models/Qwen3-0.6B"
    if not Path(model_dir).exists():
        model_dir = "../models/Qwen3-0.6B"

    params, bpt = print_model_info(model_dir)
    assert_qwen3_config(params)

