"""Qwen3 backbone, per-request CSA2 caches, and portable adapter checkpoints."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .attention import CSA2Attention


DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"

# Named suffix layouts for 28-layer Qwen3. "deep" mirrors DeepSeek-V4.1-Flash:
# the first two layers keep their own (here: native dense) attention, every other
# layer joins a CSA2 group of one Full owner followed by Reuse/Reindex consumers.
LAYOUTS = {
    "last4": ("full", "reuse", "reindex", "reuse"),
    "half": ("full", "reuse", "reindex", "reuse") * 3 + ("full", "reuse"),
    "deep": ("full", "reuse", "reindex", "reuse", "reindex", "reuse") * 4 + ("full", "reuse"),
}
# All 28 layers: layers 0-1 keep only a local window, exactly as DeepSeek-V4.1-Flash.
LAYOUTS["all"] = ("swa", "swa") + LAYOUTS["deep"]


def parse_layer_modes(value):
    """Accept a preset name (last4, half, deep) or comma-separated modes."""
    value = value.strip().lower()
    return LAYOUTS[value] if value in LAYOUTS else tuple(value.split(","))


@dataclass(frozen=True)
class CSA2Config:
    """Modes cover a contiguous suffix. Each Full starts a fresh group."""

    m: int = 1
    top_k: int = 64
    window: int = 128
    index_heads: int = 4
    index_dim: int = 32
    block_size: int = 8
    top_blocks: int = 16
    latent_dim: int = 0
    hierarchy: bool = True
    chunk_size: int = 64
    layer_modes: tuple[str, ...] = ("full", "reuse", "reindex", "reuse")
    lora_rank: int = 8
    pooling: str = "gated"
    kv_fp8: bool = False

    def __post_init__(self):
        modes = tuple(self.layer_modes)
        object.__setattr__(self, "layer_modes", modes)
        consumers = [m for m in modes if m != "swa"]
        if set(modes) - {"swa", "full", "reindex", "reuse"} or (consumers and consumers[0] != "full"):
            raise ValueError("Modes are swa/full/reindex/reuse, and a full layer must precede reindex/reuse.")
        for name in ("m", "top_k", "window", "index_heads", "index_dim",
                     "block_size", "top_blocks", "chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.latent_dim < 0 or self.lora_rank < 0:
            raise ValueError("latent_dim and lora_rank must be nonnegative.")
        if self.pooling not in {"gated", "mean"}:
            raise ValueError("pooling must be gated or mean.")
        if self.hierarchy and self.block_size * self.top_blocks < self.top_k:
            raise ValueError("The candidate pool must accommodate top_k.")


@dataclass
class CSA2Cache:
    """One session, with a dense cache only for the unmodified prefix layers."""

    native: DynamicCache = field(default_factory=DynamicCache)
    layers: dict = field(default_factory=dict)
    length: int = 0
    batch_size: int | None = None
    valid: bool = True


@dataclass
class CSA2Output:
    logits: torch.Tensor | None
    loss: torch.Tensor | None
    index_loss: torch.Tensor
    cache: CSA2Cache | None
    hidden: torch.Tensor | None = None


class _LoRALinear(nn.Module):
    """Q/O update for the student. The teacher keeps its original projection."""

    def __init__(self, original: nn.Linear, rank: int):
        super().__init__()
        self.original = original
        self.in_features = original.in_features
        self.out_features = original.out_features
        device = original.weight.device
        dtype = original.weight.dtype
        self.lora_a = nn.Linear(self.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_b = nn.Linear(rank, self.out_features, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.lora_b.weight)

    @property
    def weight(self):
        return self.original.weight

    def forward(self, x):
        original = self.original(x)
        update = self.lora_b(self.lora_a(x.to(self.lora_a.weight.dtype)))
        return original + update.to(original.dtype)


class CSA2Qwen(nn.Module):
    """Accept unpadded [batch, time] token IDs. Rows share the same positions."""

    def __init__(self, base: Qwen3ForCausalLM, config: CSA2Config, *, initialize_latent=True):
        super().__init__()
        if base.config.model_type != "qwen3":
            raise ValueError("Expected a dense Qwen3ForCausalLM.")
        if len(config.layer_modes) > len(base.model.layers):
            raise ValueError("More modified layers than Qwen decoder layers.")
        self.base = base
        self.base.requires_grad_(False)
        self.config = config
        self.first_modified = len(base.model.layers) - len(config.layer_modes)
        self.modified = nn.ModuleList()
        candidate_sources = set()
        source = None
        for i, mode in enumerate(config.layer_modes, self.first_modified):
            if mode == "full":
                source = i
            elif mode == "reindex" and config.hierarchy:
                candidate_sources.add(source)
        for i, mode in enumerate(config.layer_modes, self.first_modified):
            original = base.model.layers[i].self_attn
            # Share frozen projections, while giving the student its own module registry.
            attention = copy.copy(original)
            attention._modules = original._modules.copy()
            if config.lora_rank:
                attention.q_proj = _LoRALinear(original.q_proj, config.lora_rank)
                attention.o_proj = _LoRALinear(original.o_proj, config.lora_rank)
            modified = CSA2Attention(attention, mode, config, make_candidates=i in candidate_sources,
                                     initialize_latent=initialize_latent,
                                     rotary=base.model.rotary_emb)
            self.modified.append(modified.to(device=original.k_proj.weight.device,
                                             dtype=original.k_proj.weight.dtype))
        original_ids = {id(p) for p in self.base.parameters()}
        self._adapter_names = tuple(n for n, p in self.named_parameters() if id(p) not in original_ids)
        self.gradient_checkpointing = False
        self.eval()

    def set_gradient_checkpointing(self, enabled=True):
        """Recompute each adapted layer, and each attention chunk, during backward.

        Training memory then scales with one layer's activations instead of all
        26 adapted layers, which is what lets 2K-4K token batches fit on a T4.
        """
        self.gradient_checkpointing = enabled
        for module in self.modified:
            module.checkpoint_chunks = enabled
        return self

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def adapter_parameters(self):
        """All non-backbone parameters, including ones frozen in the indexer phase."""
        return (self.get_parameter(name) for name in self._adapter_names)

    def configure_trainable(self, phase="joint", dtype=None):
        """Set trainable parameter groups before constructing the optimizer."""
        if phase not in {"indexer", "joint"}:
            raise ValueError("phase must be indexer or joint.")
        for name in self._adapter_names:
            param = self.get_parameter(name)
            if dtype is not None and param.dtype != dtype:
                with torch.no_grad():
                    param.data = param.data.to(dtype=dtype)
            is_indexer = any(part.startswith("index_") for part in name.split("."))
            param.requires_grad_(phase == "joint" or is_indexer)
            if not param.requires_grad:
                param.grad = None

    def new_cache(self):
        return CSA2Cache()

    def _input_state(self, input_ids, start, native_cache):
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("Expected nonempty, unpadded token IDs with shape [batch, time].")
        core = self.base.model
        hidden = core.embed_tokens(input_ids)
        positions = torch.arange(start, start + input_ids.size(1), device=input_ids.device)
        position_ids = positions.unsqueeze(0)
        cos, sin = core.rotary_emb(hidden, position_ids)
        mask = None
        if self.first_modified or native_cache is None:
            mask = core._update_causal_mask(None, hidden, positions, native_cache, False)
        return hidden, positions, cos, sin, mask

    @staticmethod
    def _native_layer(layer, x, positions, cos, sin, mask, cache=None):
        return layer(x, attention_mask=mask, position_ids=positions.unsqueeze(0),
                     past_key_value=cache, use_cache=cache is not None,
                     cache_position=positions, position_embeddings=(cos, sin))[0]

    def _native_prefix(self, x, positions, cos, sin, mask, cache=None):
        for i in range(self.first_modified):
            x = self._native_layer(self.base.model.layers[i], x, positions, cos, sin, mask, cache)
        return x

    @torch.no_grad()
    def teacher_targets(self, input_ids):
        """Mean dense teacher attention for each modified Full/Reindex layer.

        Chunk queries before forming head-wise attention matrices. Retained
        targets have shape [B,T,T], use absolute token indices, and sum to
        one over past/current positions. The student groups these targets.
        """
        x, positions, cos, sin, mask = self._input_state(input_ids, 0, None)
        x = self._native_prefix(x, positions, cos, sin, mask)
        return self._suffix_targets(x, positions, cos, sin, mask)

    @torch.no_grad()
    def _suffix_targets(self, x, positions, cos, sin, mask):
        required = {i for i, mode in enumerate(self.config.layer_modes, self.first_modified)
                    if mode in {"full", "reindex"}}
        targets = {}
        last = max(required, default=-1)
        for i in range(self.first_modified, last + 1):
            layer = self.base.model.layers[i]
            if i in required:
                a = layer.self_attn
                normalized = layer.input_layernorm(x)
                shape = (*x.shape[:2], -1, a.head_dim)
                q = a.q_norm(a.q_proj(normalized).view(shape)).transpose(1, 2)
                k = a.k_norm(a.k_proj(normalized).view(shape)).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                batch, heads, length, width = q.shape
                grouped = q.reshape(batch, k.size(1), heads // k.size(1), length, width)
                kt = k.transpose(-1, -2).unsqueeze(2)
                target = x.new_empty(batch, length, length, dtype=torch.float32)
                for start in range(0, length, self.config.chunk_size):
                    end = min(start + self.config.chunk_size, length)
                    scores = (grouped[..., start:end, :] @ kt).float() * a.scaling
                    future = positions.unsqueeze(0) > positions[start:end].unsqueeze(1)
                    scores.masked_fill_(future, -torch.inf)
                    target[:, start:end] = scores.softmax(dim=-1).mean(dim=(1, 2))
                targets[i] = target
            if i == last:
                break
            x = self._native_layer(layer, x, positions, cos, sin, mask)
        return targets

    @torch.no_grad()
    def teacher_logits(self, input_ids, logits_to_keep=0):
        return self.base(input_ids=input_ids, use_cache=False,
                         logits_to_keep=logits_to_keep).logits

    def _cross_entropy(self, hidden, labels):
        if labels.shape != hidden.shape[:2] or labels.size(1) < 2:
            raise ValueError("labels must match input_ids with at least two time steps.")
        gold = labels[:, 1:]

        def chunk_loss(features, targets):
            logits = self.base.lm_head(features).float()
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-100, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, gold.size(1), self.config.chunk_size):
            end = min(start + self.config.chunk_size, gold.size(1))
            features, targets = hidden[:, start:end], gold[:, start:end]
            if torch.is_grad_enabled() and features.requires_grad:
                loss = checkpoint(chunk_loss, features, targets, use_reentrant=False)
            else:
                loss = chunk_loss(features, targets)
            total = total + loss
        return total / gold.ne(-100).sum().clamp_min(1)

    def forward(self, input_ids, *, cache=None, targets=None, logits_to_keep=0,
                labels=None, return_logits=True, routing=None, teacher_supervision=False,
                return_hidden=False):
        """With labels, loss is shifted next-token CE. index_loss is separate.

        Use return_logits=False during training to keep vocabulary allocations
        bounded by chunk_size. teacher_supervision shares one frozen prefix
        between native teacher and adapted suffix, including routing diagnostics.
        A supplied cache is updated only in eval mode.
        """
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be nonnegative.")
        if teacher_supervision and targets is not None:
            raise ValueError("Supply teacher_supervision or precomputed targets, not both.")
        if cache is not None:
            if self.training or labels is not None or targets is not None or teacher_supervision:
                raise ValueError("A persistent cache is for inference. Call eval() first.")
            if not cache.valid or cache.batch_size not in (None, input_ids.shape[0]):
                raise ValueError("Start a fresh cache after a failed forward or batch size change.")
        start = 0 if cache is None else cache.length
        native = None if cache is None else cache.native
        with torch.set_grad_enabled(torch.is_grad_enabled() and cache is None):
            x, positions, cos, sin, mask = self._input_state(input_ids, start, native)
            if cache is not None:
                cache.valid = False  # A partially updated cache must never be reused.
            x = self._native_prefix(x, positions, cos, sin, mask, native)
            if teacher_supervision:
                targets = self._suffix_targets(x, positions, cos, sin, mask)
            shared = {}
            index_losses = []
            for suffix_i, modified in enumerate(self.modified):
                i = self.first_modified + suffix_i
                layer = self.base.model.layers[i]
                if self.config.layer_modes[suffix_i] == "full":
                    shared = {}
                state = None if cache is None else cache.layers.setdefault(i, {})
                teacher = None if targets is None else targets.get(i)
                stats = (routing.setdefault(i, {}) if routing is not None
                         and self.config.layer_modes[suffix_i] in {"full", "reindex"} else None)

                # The snapshot keeps a recomputed Reuse layer reading the selection it
                # saw in the forward pass, not one a later Reindex wrote into `shared`.
                def block(x, modified=modified, layer=layer, state=state, snapshot=dict(shared),
                          teacher=teacher, stats=stats):
                    output, new_shared, index_loss = modified.forward_group(
                        layer.input_layernorm(x), cos, sin, positions, state, dict(snapshot),
                        teacher, stats)
                    x = x + output
                    x = x + layer.mlp(layer.post_attention_layernorm(x))
                    return x, index_loss, new_shared

                if self.gradient_checkpointing and cache is None and torch.is_grad_enabled():
                    x, index_loss, shared = checkpoint(block, x, use_reentrant=False)
                else:
                    x, index_loss, shared = block(x)
                if index_loss is not None and teacher is not None:
                    index_losses.append(index_loss)
            hidden = self.base.model.norm(x)
            logits = self.base.lm_head(hidden[:, -logits_to_keep:]) if return_logits else None
            loss = self._cross_entropy(hidden, labels) if labels is not None else None
            index_loss = (torch.stack(index_losses).mean() if index_losses
                          else hidden.new_zeros((), dtype=torch.float32))
            if cache is not None:
                cache.length += input_ids.size(1)
                cache.batch_size = input_ids.size(0)
                cache.valid = True
        return CSA2Output(logits, loss, index_loss, cache, hidden if return_hidden else None)

    def _base_signature(self):
        fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                  "head_dim", "intermediate_size", "vocab_size", "rope_theta", "rms_norm_eps")
        return {name: getattr(self.base.config, name) for name in fields}

    def save_adapter(self, path, *, training_state=None):
        """Save every new parameter, even when some were frozen for this phase."""
        payload = {
            "format_version": 1, "config": asdict(self.config),
            "base_model": self.base.config._name_or_path,
            "base_revision": getattr(self.base.config, "_commit_hash", None),
            "base_signature": self._base_signature(),
            "adapter": {name: self.get_parameter(name).detach().cpu() for name in self._adapter_names},
        }
        if training_state is not None:
            payload["training_state"] = training_state
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def _restore(cls, base, payload, trainable_dtype):
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported CSA2 adapter checkpoint format.")
        model = cls(base, CSA2Config(**payload["config"]), initialize_latent=False)
        if model._base_signature() != payload["base_signature"]:
            raise ValueError("The checkpoint's base architecture does not match the supplied model.")
        saved_revision = payload.get("base_revision")
        actual_revision = getattr(base.config, "_commit_hash", None)
        if saved_revision and actual_revision and saved_revision != actual_revision:
            raise ValueError("The supplied base revision differs from the adapter's base revision.")
        state = payload["adapter"]
        if set(state) != set(model._adapter_names):
            raise ValueError("Adapter parameter names differ from the checkpoint schema.")
        model.configure_trainable("joint", dtype=trainable_dtype)
        with torch.no_grad():
            for name, value in state.items():
                param = model.get_parameter(name)
                if param.shape != value.shape:
                    raise ValueError(f"Shape mismatch for {name}.")
                param.copy_(value)
        return model.eval()

    @classmethod
    def load_adapter(cls, base, path, *, trainable_dtype=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls._restore(base, payload, trainable_dtype)


def load_base(model_name=DEFAULT_MODEL, *, device="cuda", dtype=torch.float16, revision=None):
    model = Qwen3ForCausalLM.from_pretrained(model_name, revision=revision,
                                             torch_dtype=dtype, attn_implementation="sdpa")
    return model.to(device).eval()


def build_model(config, model_name=DEFAULT_MODEL, *, device="cuda", dtype=torch.float16,
                revision=None):
    base = load_base(model_name, device=device, dtype=dtype, revision=revision)
    return CSA2Qwen(base, config)


def load_model(path, *, device="cuda", dtype=torch.float16, trainable_dtype=None):
    """Load the original base revision and the separate learned adapter."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_checkpoint(payload, device=device, dtype=dtype, trainable_dtype=trainable_dtype)


def model_from_checkpoint(payload, *, device="cuda", dtype=torch.float16, trainable_dtype=None):
    """Restore an already-read checkpoint without rereading optimizer or adapter tensors."""
    if not payload.get("base_model"):
        raise ValueError("No pretrained base identifier. Use CSA2Qwen.load_adapter(base, path).")
    base = load_base(payload["base_model"], device=device, dtype=dtype,
                     revision=payload.get("base_revision"))
    return CSA2Qwen._restore(base, payload, trainable_dtype)
