"""Evaluate native Qwen3 and Qwen3-CSA2 with the metric families of DeepSeek-V4.1.

Suites (all run on ONE loaded model: the CSA2 adapter wraps the native weights,
so the native rows use exactly the same checkpoint, dtype and tokens):

kv       KV-cache bytes vs context: analytic formula and measured tensor storage,
         bytes/token, compression ratio, peak memory of the prefill.
quality  Language modelling on held-out WikiText-103 test and PG-19 books:
         PPL, bits-per-byte (the BPB used in V4.1 Fig. 6), next-token accuracy,
         fidelity to the native model (KL, top-1 agreement), loss by position.
needle   Long-context retrieval: passkey and RULER-style multi-key NIAH over
         context length x needle depth.
speed    Prefill latency and decode ms/token on the incremental cache.
routing  Indexer quality: recall@K of the hierarchical candidate pool against a
         full scan, and the share of teacher attention mass captured by Top-K.
"""

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer

from csa2.data import fingerprint, stream_blocks
from csa2.kv_budget import QwenShape, asymptotic_bytes_per_token, kv_breakdown, max_tokens_in_budget
from csa2.model import DEFAULT_MODEL, load_base, load_model
from csa2.needle import build_prompt
from infer import adapter_file, cache_bytes, cached_logits, new_cache, runtime

SUITES = ("kv", "quality", "needle", "speed", "routing")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def free_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def byte_counts(tokenizer, token_ids):
    """UTF-8 bytes of each target token (Qwen byte-level BPE: one symbol = one byte)."""
    special = set(tokenizer.all_special_ids)
    added = tokenizer.added_tokens_decoder
    counts = []
    for idx, piece in zip(token_ids, tokenizer.convert_ids_to_tokens(token_ids)):
        if idx in special:
            counts.append(0)
        elif idx in added:
            counts.append(len(added[idx].content.encode("utf-8")))
        else:
            counts.append(len(piece))
    return counts


# ---------------------------------------------------------------- KV memory
@torch.inference_mode()
def kv_suite(decoders, tokens, contexts, device, config, shape, dtype_bytes):
    rows = []
    for context in contexts:
        ids = tokens[:context][None].to(device)
        for method, model in decoders.items():
            free_memory(device)
            cache = new_cache(model, method)
            try:
                cached_logits(model, method, ids, cache)
            except torch.cuda.OutOfMemoryError:
                rows.append({"method": method, "context": context, "oom": True})
                del cache
                continue
            measured = cache_bytes(cache)
            row = {"method": method, "context": context, "measured_cache_bytes": measured,
                   "measured_bytes_per_token": measured / context,
                   "prefill_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                   if device.type == "cuda" else None}
            if method == "csa2":
                row["analytic"] = kv_breakdown(config, context, shape, dtype_bytes)
            else:
                row["analytic_native_bytes"] = 2 * shape.layers * shape.kv_heads * shape.head_dim * dtype_bytes * context
            rows.append(row)
            del cache
    return rows


# ---------------------------------------------------------------- quality
@torch.inference_mode()
def segment_scores(model, ids, device, logit_chunk=256):
    """Teacher-forced scores of every next token for native and CSA2 on one segment."""
    ids = ids[None].to(device)
    hidden = {"csa2": model(ids, return_logits=False, return_hidden=True).hidden,
              "native": model.base.model(input_ids=ids, use_cache=False).last_hidden_state}
    out = {name: [] for name in ("nll_csa2", "nll_native", "kl", "agree", "hit_csa2", "hit_native")}
    for start in range(0, ids.size(1) - 1, logit_chunk):
        end = min(start + logit_chunk, ids.size(1) - 1)
        gold = ids[0, start + 1:end + 1]
        lc = model.base.lm_head(hidden["csa2"][0, start:end]).float().log_softmax(-1)
        ln = model.base.lm_head(hidden["native"][0, start:end]).float().log_softmax(-1)
        out["nll_csa2"].append(-lc.gather(-1, gold[:, None]).squeeze(-1))
        out["nll_native"].append(-ln.gather(-1, gold[:, None]).squeeze(-1))
        out["kl"].append((ln.exp() * (ln - lc)).sum(-1))
        pc, pn = lc.argmax(-1), ln.argmax(-1)
        out["agree"].append((pc == pn).float())
        out["hit_csa2"].append((pc == gold).float())
        out["hit_native"].append((pn == gold).float())
        del lc, ln
    return {name: torch.cat(values).double().cpu() for name, values in out.items()}


def summarize_quality(parts, sizes, window, buckets):
    """Aggregate token-level scores. Positions are target indices (1..T-1)."""
    cat = {name: torch.cat([p[name] for p in parts]) for name in parts[0]}
    size = torch.cat(sizes).double()
    length = len(parts[0]["nll_csa2"])
    pos = torch.arange(1, length + 1).repeat(len(parts))
    summary = {}
    for region, mask in (("all", torch.ones_like(pos, dtype=torch.bool)), ("beyond_window", pos >= window)):
        n = int(mask.sum())
        if not n:
            continue
        nbytes = float(size[mask].sum())
        row = {"scored_tokens": n, "utf8_bytes": nbytes}
        for method in ("native", "csa2"):
            nll = cat[f"nll_{method}"][mask]
            row[f"{method}_nll"] = float(nll.mean())
            row[f"{method}_ppl"] = math.exp(float(nll.mean()))
            row[f"{method}_bpb"] = float(nll[size[mask] > 0].sum()) / (math.log(2) * nbytes) if nbytes else None
            row[f"{method}_accuracy"] = float(cat[f"hit_{method}"][mask].mean())
        row["kl_native_to_csa2"] = float(cat["kl"][mask].mean())
        row["top1_agreement"] = float(cat["agree"][mask].mean())
        row["delta_bpb"] = row["csa2_bpb"] - row["native_bpb"] if row["native_bpb"] is not None else None
        summary[region] = row
    curve = []
    for lo in range(0, length + 1, buckets):
        mask = (pos > lo) & (pos <= lo + buckets)
        if mask.any():
            curve.append({"position_end": lo + buckets,
                          "native_nll": float(cat["nll_native"][mask].mean()),
                          "csa2_nll": float(cat["nll_csa2"][mask].mean()),
                          "kl": float(cat["kl"][mask].mean())})
    summary["by_position"] = curve
    return summary


def quality_suite(model, tokenizer, args, device, window, report, save):
    rows = []
    for dataset in args.quality_datasets:
        for length in args.quality_lengths:
            print(f"quality: {dataset} length={length}, {args.quality_segments} segments", flush=True)
            if dataset == "pg19":
                blocks = stream_blocks(tokenizer, "pg19", "test", length, args.quality_segments,
                                       per_document=True, skip_tokens=512)
            else:
                blocks = stream_blocks(tokenizer, "wikitext", "test", length, args.quality_segments)
            parts, sizes = [], []
            for block in blocks:
                parts.append(segment_scores(model, block, device))
                sizes.append(torch.tensor(byte_counts(tokenizer, block[1:].tolist())))
            rows.append({"dataset": dataset, "length": length, "segments": len(blocks),
                         "tokens_sha256": fingerprint(blocks),
                         **summarize_quality(parts, sizes, window, args.position_bucket)})
            report["quality"] = rows
            save()
            free_memory(device)
    return rows


# ---------------------------------------------------------------- needle
@torch.inference_mode()
def greedy(model, method, ids, device, max_new_tokens, end_ids):
    cache = new_cache(model, method)
    scores = cached_logits(model, method, torch.tensor([ids], device=device), cache)
    generated = []
    for _ in range(max_new_tokens):
        token = scores.argmax(-1, keepdim=True)
        generated.append(token.item())
        if generated[-1] in end_ids:
            break
        scores = cached_logits(model, method, token, cache)
    del cache
    return generated


def needle_suite(decoders, tokenizer, filler, args, device, report, save):
    rows = []
    end_ids = {tokenizer.eos_token_id}
    for task in args.needle_tasks:
        for context in args.needle_contexts:
            for depth in args.needle_depths:
                hits = {method: 0 for method in decoders}
                samples = []
                for trial in range(args.needle_trials):
                    seed = 1000 * trial + 7 * int(depth) + context
                    ids, answer = build_prompt(tokenizer, task, context, depth, seed, filler)
                    for method, model in decoders.items():
                        try:
                            out = tokenizer.decode(greedy(model, method, ids, device, 12, end_ids),
                                                   skip_special_tokens=True)
                        except torch.cuda.OutOfMemoryError:
                            free_memory(device)
                            out = "<OOM>"
                        hit = answer in out
                        hits[method] += hit
                        if trial == 0:
                            samples.append({"method": method, "answer": answer, "output": out.strip()})
                for method in decoders:
                    rows.append({"task": task, "method": method, "context": context, "depth": depth,
                                 "trials": args.needle_trials, "correct": hits[method],
                                 "accuracy": hits[method] / args.needle_trials})
                print(f"needle {task} ctx={context} depth={depth}: "
                      + ", ".join(f"{m}={hits[m]}/{args.needle_trials}" for m in decoders), flush=True)
                rows[-1]["examples"] = samples
                report["needle"] = rows
                save()
    return rows


# ---------------------------------------------------------------- speed
@torch.inference_mode()
def benchmark(model, method, ids, context, device, warmup, repeats):
    """Teacher-forced decode fixes token identities and cache positions across methods."""
    prefix, suffix = ids[None, :context].to(device), ids[None, context:].to(device)
    samples = []
    for trial in range(warmup + repeats):
        cache = new_cache(model, method)
        synchronize(device)
        start = time.perf_counter()
        cached_logits(model, method, prefix, cache)
        synchronize(device)
        prefill_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        for pos in range(suffix.size(1)):
            cached_logits(model, method, suffix[:, pos:pos + 1], cache)
        synchronize(device)
        decode_ms = (time.perf_counter() - start) * 1000 / suffix.size(1)
        if trial >= warmup:
            samples.append((prefill_ms, decode_ms))
        del cache
    prefill = [s[0] for s in samples]
    decode = [s[1] for s in samples]
    return {
        "method": method, "context": context, "decode_tokens": suffix.size(1),
        "prefill_ms_median": statistics.median(prefill),
        "prefill_tokens_per_s": context / statistics.median(prefill) * 1000,
        "decode_ms_per_token_median": statistics.median(decode),
        "decode_ms_per_token_std": statistics.stdev(decode) if len(decode) > 1 else None,
        "decode_tokens_per_s": 1000 / statistics.median(decode),
    }


def speed_suite(decoders, tokens, args, device, report, save):
    rows = []
    for context in args.speed_contexts:
        ids = tokens[:context + args.decode_tokens]
        for method, model in decoders.items():
            free_memory(device)
            try:
                rows.append(benchmark(model, method, ids, context, device, args.warmup, args.repeats))
            except torch.cuda.OutOfMemoryError:
                rows.append({"method": method, "context": context, "oom": True})
            print(f"speed {method} ctx={context}: {rows[-1]}", flush=True)
        report["speed"] = rows
        save()
    return rows


# ---------------------------------------------------------------- routing
@torch.inference_mode()
def routing_suite(model, tokenizer, args, device):
    blocks = stream_blocks(tokenizer, "wikitext", "test", args.routing_context, args.routing_segments)
    totals = {}
    for block in blocks:
        stats = {}
        model(block[None].to(device), teacher_supervision=True, return_logits=False, routing=stats)
        for layer, counts in stats.items():
            acc = totals.setdefault(layer, {})
            for name, value in counts.items():
                acc[name] = acc.get(name, 0) + value.item()
        free_memory(device)
    modes = dict(zip(range(model.first_modified, model.first_modified + len(model.config.layer_modes)),
                     model.config.layer_modes))
    rows = []
    for layer, v in sorted(totals.items()):
        eligible_mass = v.get("teacher_eligible_mass", 0)
        rows.append({
            "layer": layer, "mode": modes[layer], **v,
            "recall_at_k_vs_full_scan": v["matched_top_k"] / v["reference_top_k"] if v["reference_top_k"] else None,
            "scored_fraction_of_entries": v["valid_scored_entries"] / v["eligible_entries"] if v["eligible_entries"] else None,
            "read_fraction_of_entries": v["selected_entries"] / v["eligible_entries"] if v["eligible_entries"] else None,
            "teacher_candidate_mass_fraction": v["teacher_candidate_mass"] / eligible_mass if eligible_mass else None,
            "teacher_selected_mass_fraction": v["teacher_selected_mass"] / eligible_mass if eligible_mass else None,
        })
    return rows


# ---------------------------------------------------------------- driver
def write_report(path, report):
    """Persist completed sections when a long-running Colab evaluation is interrupted."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        temp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def evaluate(args):
    device, dtype = runtime(args.device, args.dtype)
    overrides = {"hierarchy": args.hierarchy} if args.hierarchy is not None else None
    if args.checkpoint is not None:
        model = load_model(adapter_file(args.checkpoint), device=device, dtype=dtype,
                           config_overrides=overrides).eval()
        base, config = model.base, model.config
        decoders = {"native": base, "csa2": model}
    else:
        base = load_base(args.model or DEFAULT_MODEL, device=device, dtype=dtype)
        model, config = None, None
        decoders = {"native": base}
    name = base.config.name_or_path
    revision = getattr(base.config, "_commit_hash", None)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    shape = QwenShape.from_config(base.config)
    dtype_bytes = torch.finfo(dtype).bits // 8
    native_per_token = 2 * shape.layers * shape.kv_heads * shape.head_dim * dtype_bytes
    report = {
        "label": args.label, "model": name, "base_revision": revision,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(dtype), "pytorch": str(torch.__version__), "transformers": transformers.__version__,
        "adapter_config": asdict(config) if config else None, "complete": False,
    }
    if config is not None:
        report["kv_summary"] = {
            "dtype_bytes": dtype_bytes,
            "native_bytes_per_token": native_per_token,
            "csa2_bytes_per_token": asymptotic_bytes_per_token(config, shape, dtype_bytes),
            "max_tokens_native_in_4GiB": int(4 * 2**30 / native_per_token),
            "max_tokens_csa2_in_4GiB": max_tokens_in_budget(config, 4 * 2**30, shape, dtype_bytes),
        }
        report["kv_summary"]["asymptotic_compression"] = (report["kv_summary"]["native_bytes_per_token"]
                                                          / report["kv_summary"]["csa2_bytes_per_token"])
    save = lambda: write_report(args.output, report)
    suites = set(args.suites)
    needs_tokens = suites & {"kv", "speed"}
    longest = max([*args.kv_contexts, *(c + args.decode_tokens for c in args.speed_contexts)]) if needs_tokens else 0
    tokens = None
    if needs_tokens:
        # One long PG-19 book gives realistic tokens for memory and timing runs.
        tokens = stream_blocks(tokenizer, "pg19", "test", longest, 1, per_document=True, skip_tokens=512)[0]
    if "kv" in suites:
        print("== kv", flush=True)
        report["kv"] = kv_suite(decoders, tokens, args.kv_contexts, device, config, shape, dtype_bytes)
        save()
    if "quality" in suites and model is not None:
        print("== quality", flush=True)
        quality_suite(model, tokenizer, args, device, config.window, report, save)
    if "needle" in suites:
        print("== needle", flush=True)
        filler = None
        if "multikey" in args.needle_tasks:
            filler = torch.cat(stream_blocks(tokenizer, "wikitext", "test",
                                             max(args.needle_contexts), 2)).tolist()
        needle_suite(decoders, tokenizer, filler, args, device, report, save)
    if "speed" in suites:
        print("== speed", flush=True)
        speed_suite(decoders, tokens, args, device, report, save)
    if "routing" in suites and model is not None:
        print("== routing", flush=True)
        report["routing"] = routing_suite(model, tokenizer, args, device)
        save()
    report["complete"] = True
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help=f"Native model when no checkpoint is given (default {DEFAULT_MODEL})")
    parser.add_argument("--checkpoint", type=Path, help="Adapter file or run directory (latest.pt)")
    parser.add_argument("--label", default=None, help="Name of this configuration in reports")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32", "float16",
                                                            "bfloat16", "float32"])
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--output", type=Path, help="Write the JSON report to this file")
    parser.add_argument("--kv-contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--quality-datasets", nargs="+", choices=["wikitext", "pg19"], default=["wikitext", "pg19"])
    parser.add_argument("--quality-lengths", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--quality-segments", type=int, default=16)
    parser.add_argument("--hierarchy", action=argparse.BooleanOptionalAction, default=None,
                        help="Override config.hierarchy at evaluation time (e.g. --no-hierarchy ablation)")
    parser.add_argument("--position-bucket", type=int, default=256)
    parser.add_argument("--needle-tasks", nargs="+", choices=["passkey", "multikey"], default=["passkey", "multikey"])
    parser.add_argument("--needle-contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--needle-depths", type=float, nargs="+", default=[0, 25, 50, 75, 100])
    parser.add_argument("--needle-trials", type=int, default=4)
    parser.add_argument("--speed-contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--routing-context", type=int, default=2048)
    parser.add_argument("--routing-segments", type=int, default=4)
    args = parser.parse_args()
    if args.label is None:
        args.label = args.checkpoint.parent.name if args.checkpoint else "native"
    if min(args.quality_segments, args.needle_trials, args.repeats, args.decode_tokens,
           args.routing_segments, args.position_bucket) < 1 or args.warmup < 0:
        parser.error("Counts must be positive and warmup nonnegative.")
    evaluate(args)


if __name__ == "__main__":
    main()
