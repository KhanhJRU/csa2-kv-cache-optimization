"""
eval_passkey.py — Đo Passkey Retrieval Accuracy.

Tham chiếu:
- StreamingLLM (Xiao et al. 2024) — Passkey retrieval test
- SnapKV (Li et al. 2024) — Needle-in-a-haystack
- H2O (Zhang et al. 2023) — Long-context evaluation
"""

from typing import Dict, List

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .data import generate_passkey_data


@torch.no_grad()
def evaluate_passkey_single(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    context_length: int,
    depth_percent: float,
    seed: int = 42,
    device: str = "cuda",
    max_new_tokens: int = 10,
) -> Dict:
    """
    Chạy 1 passkey test.

    Returns:
        Dict: correct (bool), predicted (str), expected (str),
              context_length, depth_percent
    """
    input_ids, expected_key = generate_passkey_data(
        tokenizer, context_length, depth_percent, seed=seed
    )
    input_ids = input_ids.to(device)

    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
    )

    # Chỉ lấy phần sinh mới
    new_tokens = outputs[0, input_ids.shape[1]:]
    predicted = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Kiểm tra có chứa passkey không
    correct = expected_key in predicted

    return {
        "correct": correct,
        "predicted": predicted,
        "expected": expected_key,
        "context_length": context_length,
        "depth_percent": depth_percent,
    }


def evaluate_passkey_grid(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    context_lengths: List[int],
    depths: List[float],
    num_trials: int = 5,
    base_seed: int = 42,
    device: str = "cuda",
) -> List[Dict]:
    """
    Chạy grid passkey test: N × depth × trials.

    Returns:
        List[Dict] — mỗi entry có: context_length, depth_percent,
                     accuracy, num_correct, num_trials
    """
    results = []

    for N in context_lengths:
        for depth in depths:
            num_correct = 0
            for trial in range(num_trials):
                seed = base_seed + trial * 1000 + int(depth * 10)
                try:
                    r = evaluate_passkey_single(
                        model, tokenizer, N, depth, seed=seed, device=device
                    )
                    if r["correct"]:
                        num_correct += 1
                except Exception as e:
                    print(f"[WARN] Passkey N={N} depth={depth}% trial={trial}: {e}")

            accuracy = num_correct / num_trials if num_trials > 0 else 0.0
            results.append({
                "context_length": N,
                "depth_percent": depth,
                "accuracy": accuracy,
                "num_correct": num_correct,
                "num_trials": num_trials,
            })
            print(f"  Passkey N={N} depth={depth}%: {num_correct}/{num_trials} = {accuracy:.0%}")

    return results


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

    results = evaluate_passkey_grid(
        model, tokenizer,
        context_lengths=[1024],
        depths=[50],
        num_trials=2,
    )
    for r in results:
        print(r)

