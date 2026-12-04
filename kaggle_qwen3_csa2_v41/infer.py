"""Greedy generation using native Qwen3 or the trained CSA2 decoder."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

from csa2.model import DEFAULT_MODEL, load_base, load_model


DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
          "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def add_load_args(parser):
    parser.add_argument("--model", help=f"Native model ID or directory (default {DEFAULT_MODEL})")
    parser.add_argument("--checkpoint", type=Path, help="Adapter file or training directory containing latest.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or e.g. cuda:1")
    parser.add_argument("--dtype", default="auto", choices=["auto", *DTYPES])


def runtime(device_name, dtype_name):
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if dtype_name != "auto":
        dtype = DTYPES[dtype_name]
    elif device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    return device, dtype


def adapter_file(path):
    if path is None:
        raise ValueError("CSA2 requires --checkpoint pointing to a trained adapter or run directory.")
    path = path / "latest.pt" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint not found: {path}")
    return path


def load_decoder(method, model_name, checkpoint, device, dtype, revision=None):
    if method == "native":
        model_name = model_name or DEFAULT_MODEL
        model = load_base(model_name, device=device, dtype=dtype, revision=revision)
    else:
        model = load_model(adapter_file(checkpoint), device=device, dtype=dtype)
        base_id = model.base.config.name_or_path
        if model_name is not None and model_name != base_id:
            raise ValueError(f"Checkpoint uses {base_id!r}, but --model is {model_name!r}.")
        model_name = base_id
    return model.eval(), model_name


def new_cache(model, method):
    return model.new_cache() if method == "csa2" else DynamicCache()


def cached_sequence_logits(model, method, ids, cache, keep):
    """Return logits at the last keep positions. Both caches update in place."""
    if method == "native":
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=keep)
    else:
        out = model(ids, cache=cache, logits_to_keep=keep)
    return out.logits


def cached_logits(model, method, ids, cache):
    """Return one next-token score vector per batch item."""
    return cached_sequence_logits(model, method, ids, cache, keep=1)[:, -1]


def cache_bytes(cache):
    """Allocated tensor storage retained by the cache, counting aliased views once."""
    seen = {}

    def add(value):
        if torch.is_tensor(value):
            storage = value.untyped_storage()
            if storage.nbytes():
                seen[(value.device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, dict):
            for item in value.values():
                add(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                add(item)

    native = getattr(cache, "native", cache)
    if hasattr(native, "key_cache"):
        add(native.key_cache)
        add(native.value_cache)
    else:
        for layer in native.layers:
            add(getattr(layer, "keys", None))
            add(getattr(layer, "values", None))
    if native is not cache:
        add(cache.layers)
    return sum(seen.values())


@torch.inference_mode()
def generate(model, method, tokenizer, prompt, device, max_new_tokens):
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if ids.size(1) == 0:
        raise ValueError("The prompt must contain at least one token.")
    cache = new_cache(model, method)
    scores = cached_logits(model, method, ids, cache)
    prompt_bytes = cache_bytes(cache)
    generation_config = (model.base if method == "csa2" else model).generation_config
    eos = generation_config.eos_token_id
    end_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
    if tokenizer.eos_token_id is not None:
        end_ids.add(tokenizer.eos_token_id)
    generated = []
    for i in range(max_new_tokens):
        token = scores.argmax(dim=-1, keepdim=True)
        del scores
        token_id = token.item()
        generated.append(token_id)
        if token_id in end_ids or i + 1 == max_new_tokens:
            break
        scores = cached_logits(model, method, token, cache)
    # The final sampled token has not been fed back through the decoder.
    return {
        "method": method, "prompt_tokens": ids.size(1), "generated_tokens": len(generated),
        "cached_tokens": ids.size(1) + max(len(generated) - 1, 0),
        "prefill_cache_bytes": prompt_bytes, "final_cache_bytes": cache_bytes(cache),
        "completion": tokenizer.decode(generated, skip_special_tokens=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_load_args(parser)
    parser.add_argument("--native", action="store_true", help="Generate with the original Qwen checkpoint")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.native and args.checkpoint is not None:
        parser.error("Use --native --model MODEL or --checkpoint ADAPTER.")
    method = "native" if args.native or args.checkpoint is None else "csa2"
    device, dtype = runtime(args.device, args.dtype)
    model, model_name = load_decoder(method, args.model, args.checkpoint, device, dtype)
    base = model.base if method == "csa2" else model
    revision = getattr(base.config, "_commit_hash", None)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    result = generate(model, method, tokenizer, args.prompt, device, args.max_new_tokens)
    print(json.dumps({"model": model_name, "dtype": str(dtype), **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
