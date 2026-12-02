"""Fit CSA2 modules on top of a frozen Qwen3 checkpoint.

One optimizer update = micro_batch x grad_accum sequences of seq_len tokens.
Phase 1 (warmup_steps updates) trains only the indexers with KL(teacher || indexer),
phase 2 trains every adapter parameter with next-token CE + index_weight x KL.
"""

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from csa2.data import SOURCES, training_blocks
from csa2.model import DEFAULT_MODEL, CSA2Config, build_model, model_from_checkpoint, parse_layer_modes
from infer import runtime


@dataclass(frozen=True)
class TrainingConfig:
    seq_len: int = 2048
    train_blocks: int = 4096
    val_blocks: int = 16
    micro_batch: int = 2
    grad_accum: int = 4
    warmup_steps: int = 30
    lr: float = 3e-4
    lr_warmup: int = 20
    min_lr_ratio: float = 0.1
    schedule_steps: int = 600
    index_weight: float = 0.1
    seed: int = 42
    dataset: str = "fineweb-edu"


def save(model, path, state=None):
    """Replace a checkpoint only after all of its contents have been written."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        model.save_adapter(temp_path, training_state=state)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def precision(device, dtype):
    return torch.autocast(device.type, dtype=dtype,
                          enabled=device.type == "cuda" and dtype != torch.float32)


def learning_rate(settings, step):
    """Linear warm-up, then cosine decay to min_lr_ratio over schedule_steps updates."""
    if step < settings.lr_warmup:
        return settings.lr * (step + 1) / settings.lr_warmup
    span = max(1, settings.schedule_steps - settings.lr_warmup)
    progress = min(1.0, (step - settings.lr_warmup) / span)
    ratio = settings.min_lr_ratio + (1 - settings.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return settings.lr * ratio


@torch.no_grad()
def validate(model, blocks, device, dtype, batch_size):
    """Token-weighted validation CE (blocks have equal length)."""
    model.eval()
    losses = []
    with precision(device, dtype):
        for start in range(0, len(blocks), batch_size):
            ids = torch.stack(blocks[start:start + batch_size]).to(device)
            losses.append(model(ids, labels=ids, return_logits=False).loss.float())
    return torch.stack(losses).mean().item()


def fields_from_args(args, defaults):
    return {key: getattr(args, key) for key in asdict(defaults)
            if getattr(args, key, None) is not None}


def log_line(path, record):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def fit(args):
    started = time.perf_counter()
    device, dtype = runtime(args.device, args.dtype)
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    log_path = args.out / "train_log.jsonl"
    train_fields = fields_from_args(args, TrainingConfig())
    model_fields = fields_from_args(args, CSA2Config())
    state = None
    if args.resume:
        if not latest.is_file():
            raise FileNotFoundError(f"No checkpoint to resume at {latest}")
        payload = torch.load(latest, map_location="cpu", weights_only=True)
        state = payload["training_state"]
        saved = {**asdict(TrainingConfig()), **state["settings"]}
        conflicts = [key for key, value in train_fields.items() if saved[key] != value]
        same = lambda a, b: (tuple(a) if isinstance(a, (list, tuple)) else a) == (
            tuple(b) if isinstance(b, (list, tuple)) else b)
        conflicts.extend(key for key, value in model_fields.items()
                         if not same(payload["config"].get(key), value))
        if args.model is not None and args.model != payload["base_model"]:
            conflicts.append("model")
        if args.revision is not None and args.revision != payload["base_revision"]:
            conflicts.append("revision")
        if conflicts:
            raise ValueError(f"Resume uses the saved settings. Conflicting flags: {', '.join(conflicts)}")
        settings = TrainingConfig(**saved)
        model_name, revision = payload["base_model"], payload["base_revision"]
        config = CSA2Config(**payload["config"])
    else:
        if any((args.out / name).exists() for name in ("latest.pt", "best.pt", "initial.pt")):
            raise FileExistsError(f"Use --resume or a separate output directory: {args.out}")
        settings = TrainingConfig(**train_fields)
        model_name, revision = args.model or DEFAULT_MODEL, args.revision
        config = CSA2Config(**model_fields)

    if settings.dataset not in SOURCES or settings.dataset == "pg19":
        raise ValueError("Train on fineweb-edu or wikitext; pg19 is reserved for evaluation.")
    train_index = settings.warmup_steps > 0 or settings.index_weight > 0
    if not config.layer_modes or settings.seq_len < 2 or settings.lr <= 0:
        raise ValueError("Set modified layers, seq_len >= 2, and a positive learning rate.")
    if min(settings.micro_batch, settings.grad_accum, settings.lr_warmup) < 1:
        raise ValueError("micro_batch, grad_accum and lr_warmup must be positive.")
    if settings.warmup_steps < 0 or settings.index_weight < 0:
        raise ValueError("Warm-up steps and the index loss weight must be nonnegative.")
    if train_index and settings.seq_len < config.window + 2 * config.m:
        raise ValueError("Indexer learning needs at least two eligible global entries. "
                         "Raise --seq-len or lower --window/--m.")

    step = state["step"] if state else 0
    if state and step >= args.steps:
        print(f"Checkpoint already reached step {step}.", flush=True)
        return
    torch.manual_seed(settings.seed)
    if state:
        model = model_from_checkpoint(payload, device=device, dtype=dtype, trainable_dtype=torch.float32)
        del payload
    else:
        model = build_model(config, model_name, device=device, dtype=dtype, revision=revision)
    model.set_gradient_checkpointing(not args.no_checkpointing)
    model.configure_trainable("joint", dtype=torch.float32)
    parameters = list(model.adapter_parameters())
    optimizer = torch.optim.AdamW(parameters, lr=settings.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024,
                                  enabled=device.type == "cuda" and dtype == torch.float16)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
    revision = getattr(model.base.config, "_commit_hash", None) or revision
    print(f"Loading {settings.dataset}: {settings.train_blocks} x {settings.seq_len} train tokens, "
          f"{settings.val_blocks} validation blocks...", flush=True)
    train, valid, data_id = training_blocks(
        args.out, lambda: AutoTokenizer.from_pretrained(model_name, revision=revision), settings,
        expected_hash=state["data_id"] if state else None,
    )
    if state:
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        best = state["best_val"]
    else:
        best = None

    def persist():
        save(model, latest, {
            "settings": asdict(settings), "step": step, "data_id": data_id, "best_val": best,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })

    if state is None:
        persist()
        log_path.unlink(missing_ok=True)
    if step == 0:
        save(model, args.out / "initial.pt")
        val = validate(model, valid, device, dtype, settings.micro_batch)
        print(f"step=0 validation_ce={val:.4f}", flush=True)
        log_line(log_path, {"step": 0, "validation_ce": val})
    del state
    tokens_per_update = settings.micro_batch * settings.grad_accum * settings.seq_len
    print(f"{device} {dtype}, {sum(p.numel() for p in parameters):,} adapter parameters, "
          f"{len(config.layer_modes)} adapted layers, {tokens_per_update:,} tokens/update, "
          f"step {step} -> {args.steps}", flush=True)

    orders = {}

    def sample(index):
        """index-th training sequence in a seeded per-epoch permutation."""
        epoch, offset = divmod(index, len(train))
        if epoch not in orders:
            orders.clear()
            generator = torch.Generator().manual_seed(settings.seed + epoch)
            orders[epoch] = torch.randperm(len(train), generator=generator).tolist()
        return train[orders[epoch][offset]]

    phase = None
    while step < args.steps:
        step_started = time.perf_counter()
        next_phase = "indexer" if step < settings.warmup_steps else "joint"
        if next_phase != phase:
            phase = next_phase
            model.configure_trainable(phase, dtype=torch.float32)
        lr = learning_rate(settings, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        ce_sum, kl_sum = 0.0, 0.0
        for micro in range(settings.grad_accum):
            first = (step * settings.grad_accum + micro) * settings.micro_batch
            ids = torch.stack([sample(first + j) for j in range(settings.micro_batch)]).to(device)
            with precision(device, dtype):
                result = model(ids, teacher_supervision=phase == "indexer" or settings.index_weight > 0,
                               labels=ids if phase == "joint" else None, return_logits=False)
                loss = (result.index_loss if phase == "indexer"
                        else result.loss + settings.index_weight * result.index_loss)
            if not loss.requires_grad or not torch.isfinite(loss).item():
                raise FloatingPointError(f"Invalid loss at update {step + 1}: {loss.item()}")
            scaler.scale(loss / settings.grad_accum).backward()
            ce_sum += 0.0 if result.loss is None else result.loss.item()
            kl_sum += result.index_loss.item()
            del result, loss
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        before = scaler.get_scale()
        if not scaler.is_enabled() and not torch.isfinite(norm).item():
            raise FloatingPointError(f"Nonfinite gradients at update {step + 1}.")
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.is_enabled() and scaler.get_scale() < before
        step += 1
        seconds = time.perf_counter() - step_started
        record = {
            "step": step, "phase": phase, "lr": lr, "grad_norm": float(norm),
            "ce": ce_sum / settings.grad_accum if phase == "joint" else None,
            "index_kl": kl_sum / settings.grad_accum, "tokens_per_s": tokens_per_update / seconds,
            "seconds": seconds, "amp_skipped": bool(skipped),
            "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
            "reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
        }
        ce = "" if record["ce"] is None else f" ce={record['ce']:.4f}"
        peak = "" if record["peak_mib"] is None else f" peak_mib={record['peak_mib']:.0f}"
        print(f"step={step} {phase}{ce} index_kl={record['index_kl']:.4f} lr={lr:.2e} "
              f"tok/s={record['tokens_per_s']:.0f}{peak}{' AMP-skip' if skipped else ''}", flush=True)

        time_limit = args.max_minutes and time.perf_counter() - started >= args.max_minutes * 60
        if step % args.save_every == 0 or step == args.steps or time_limit:
            val = validate(model, valid, device, dtype, settings.micro_batch)
            record["validation_ce"] = val
            print(f"step={step} validation_ce={val:.4f}", flush=True)
            if not math.isfinite(val):
                raise FloatingPointError("Nonfinite validation loss.")
            if best is None or val < best or not (args.out / "best.pt").exists():
                best = val
                save(model, args.out / "best.pt")
            persist()
        log_line(log_path, record)
        if time_limit:
            print(f"Time limit reached. Saved step {step} at {latest}", flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", help=f"Default: {DEFAULT_MODEL}")
    parser.add_argument("--revision", help="Optional immutable revision of the base checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--steps", type=int, default=300, help="Total optimizer updates, including resumed steps")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-minutes", type=float, default=0, help="Save and stop at a step boundary")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-checkpointing", action="store_true",
                        help="Disable gradient checkpointing (faster, much more memory)")
    for key, value in asdict(TrainingConfig()).items():
        if key == "dataset":
            parser.add_argument("--dataset", choices=["fineweb-edu", "wikitext"], help=f"Default: {value}")
        else:
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), help=f"Default: {value}")
    for key, value in asdict(CSA2Config()).items():
        if type(value) is int:
            parser.add_argument("--" + key.replace("_", "-"), type=int, help=f"Default: {value}")
    parser.add_argument("--layer-modes", type=parse_layer_modes,
                        help="Preset last4 | half | deep | all, or comma-separated swa/full/reindex/reuse. Default: last4")
    parser.add_argument("--hierarchy", action=argparse.BooleanOptionalAction, default=None,
                        help="Use Full's block candidates for Reindex (default: enabled)")
    parser.add_argument("--kv-fp8", action=argparse.BooleanOptionalAction, default=None,
                        help="Store global KV entries in FP8 with per-128-channel scales")
    parser.add_argument("--pooling", choices=["gated", "mean"],
                        help="Pooling across m tokens (default: gated)")
    args = parser.parse_args()
    if min(args.steps, args.save_every) < 1 or args.max_minutes < 0:
        parser.error("steps and save-every must be positive, max-minutes nonnegative.")
    fit(args)


if __name__ == "__main__":
    main()
