"""
data.py — Tải WikiText-103 và sinh passkey test data.

Tham chiếu:
- WikiText-103: Merity et al. (2016), dùng bởi H2O, SnapKV, StreamingLLM
- Passkey: StreamingLLM, SnapKV — test khả năng truy xuất long-context
"""

import random
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizer


# ───────────────────────────────────────────────────────────────
# WikiText-103
# ───────────────────────────────────────────────────────────────

def load_wikitext103(split: str = "test") -> str:
    """
    Tải WikiText-103 và ghép thành 1 chuỗi dài.

    Returns:
        Chuỗi text đã ghép, bỏ dòng trống và header.
    """
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    # Lọc bỏ dòng trống và header (bắt đầu bằng " = ")
    lines = [
        line.strip()
        for line in ds["text"]
        if line.strip() and not line.strip().startswith("= ")
    ]
    return " ".join(lines)


def tokenize_and_chunk(
    text: str,
    tokenizer: PreTrainedTokenizer,
    context_length: int,
    num_segments: int = 16,
    seed: int = 42,
) -> List[torch.Tensor]:
    """
    Tokenize text rồi cắt thành các đoạn liên tiếp dài context_length.

    Args:
        text: Chuỗi văn bản.
        tokenizer: Tokenizer.
        context_length: Số token mỗi đoạn.
        num_segments: Số đoạn cần lấy.
        seed: Random seed để chọn vị trí bắt đầu (nếu có thừa).

    Returns:
        List[Tensor], mỗi tensor shape (1, context_length).
    """
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(input_ids)

    # Số đoạn tối đa
    max_segments = total_tokens // context_length
    if max_segments < num_segments:
        num_segments = max_segments
        print(f"[WARN] Only {max_segments} segments available for N={context_length}")

    # Lấy num_segments đoạn liên tiếp từ đầu (deterministic)
    segments = []
    for i in range(num_segments):
        start = i * context_length
        end = start + context_length
        ids = torch.tensor(input_ids[start:end], dtype=torch.long).unsqueeze(0)
        segments.append(ids)

    return segments


# ───────────────────────────────────────────────────────────────
# Passkey Retrieval
# ───────────────────────────────────────────────────────────────

PASSKEY_TEMPLATE_PREFIX = (
    "There is an important info hidden inside a lot of irrelevant text. "
    "Find it and memorize them. I will quiz you about the important information there.\n\n"
)
PASSKEY_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
PASSKEY_NEEDLE = "The pass key is {key}. Remember it. {key} is the pass key.\n"
PASSKEY_QUERY = "\n\nWhat is the pass key? The pass key is"


def generate_passkey_data(
    tokenizer: PreTrainedTokenizer,
    context_length: int,
    depth_percent: float,
    seed: int = 42,
) -> Tuple[torch.Tensor, str]:
    """
    Sinh 1 passkey test sample.

    Args:
        tokenizer: Tokenizer.
        context_length: Tổng số token.
        depth_percent: Vị trí đặt passkey (0-100, % of context).
        seed: Random seed.

    Returns:
        (input_ids: Tensor (1, N), passkey: str)
    """
    rng = random.Random(seed)
    passkey = str(rng.randint(10000, 99999))

    needle = PASSKEY_NEEDLE.format(key=passkey)

    # Tokenize prefix, needle, query
    prefix_ids = tokenizer.encode(PASSKEY_TEMPLATE_PREFIX, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    query_ids = tokenizer.encode(PASSKEY_QUERY, add_special_tokens=False)

    # Tính số token filler cần
    filler_budget = context_length - len(prefix_ids) - len(needle_ids) - len(query_ids)
    if filler_budget < 0:
        raise ValueError(
            f"Context {context_length} too short for passkey "
            f"(need {len(prefix_ids) + len(needle_ids) + len(query_ids)} min)"
        )

    # Tokenize filler
    filler_unit_ids = tokenizer.encode(PASSKEY_FILLER, add_special_tokens=False)
    # Lặp filler cho đủ
    filler_ids = (filler_unit_ids * ((filler_budget // len(filler_unit_ids)) + 2))[:filler_budget]

    # Vị trí đặt needle (theo depth %)
    insert_pos = int(len(filler_ids) * depth_percent / 100.0)
    insert_pos = max(0, min(insert_pos, len(filler_ids)))

    # Ghép: prefix + filler_before + needle + filler_after + query
    filler_before = filler_ids[:insert_pos]
    filler_after = filler_ids[insert_pos:]

    all_ids = prefix_ids + filler_before + needle_ids + filler_after + query_ids

    # Cắt cho đúng context_length
    all_ids = all_ids[:context_length]

    input_ids = torch.tensor(all_ids, dtype=torch.long).unsqueeze(0)
    return input_ids, passkey


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")

    # Test WikiText
    print("Loading WikiText-103...")
    text = load_wikitext103()
    print(f"Text length: {len(text):,} chars")

    segments = tokenize_and_chunk(text, tokenizer, context_length=1024, num_segments=4)
    print(f"Got {len(segments)} segments, each shape {segments[0].shape}")

    # Test Passkey
    print("\nGenerating passkey data...")
    ids, key = generate_passkey_data(tokenizer, context_length=1024, depth_percent=50)
    print(f"Passkey: {key}, shape: {ids.shape}")
    decoded = tokenizer.decode(ids[0][-20:])
    print(f"Last 20 tokens: ...{decoded}")
    print("DATA OK")
