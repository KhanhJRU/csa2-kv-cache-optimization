"""Trainable CSA2 adaptation for Qwen3 GQA. Positions are contiguous and zero-based.

Full owns global entries, Reindex owns a scorer, and Reuse consumes the latest
selection for the same queries. Qwen's per-layer local keys and values stay native.
See https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/model.py
for DeepSeek's Compressor, Indexer, select_candidate_blocks and Attention.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


FP8_MAX = 448.0  # Largest finite float8_e4m3fn value.


def _fp8_block(width):
    return 128 if width % 128 == 0 else width


def _fp8_pack(x):
    """Per-128-channel absmax scaling, stored as raw uint8 bytes plus FP32 scales.

    This mirrors DeepSeek's block-scaled low-precision KV storage (FP4 + 1-byte
    scale per 16 channels there) with the narrowest format PyTorch can cast on T4.
    """
    block = _fp8_block(x.shape[-1])
    xb = x.float().unflatten(-1, (-1, block))
    scale = xb.abs().amax(-1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    q = (xb / scale).to(torch.float8_e4m3fn).flatten(-2)
    return q.view(torch.uint8), scale.squeeze(-1)


def _fp8_unpack(q, scale, dtype):
    block = _fp8_block(q.shape[-1])
    xb = q.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, block))
    return (xb * scale.unsqueeze(-1)).flatten(-2).to(dtype)


def _fake_fp8(x):
    """Quantize-dequantize with a straight-through gradient (quantization-aware training)."""
    deq = _fp8_unpack(*_fp8_pack(x.detach()), x.dtype)
    return x + (deq - x).detach()


def _rotate(x, cos, sin):
    """Qwen's split-half RoPE. Coefficients broadcast across heads."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def _index_rope(x, cos, sin, width):
    # Use Qwen's first width/2 frequency pairs on the tail of index queries/keys.
    c = cos[..., :width // 2]
    s = sin[..., :width // 2]
    c, s = torch.cat((c, c), -1), torch.cat((s, s), -1)
    if x.ndim == cos.ndim + 1:
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    return torch.cat((x[..., :-width], _rotate(x[..., -width:], c, s)), dim=-1)


def _project(module, x):
    # Training may keep new parameters FP32 alongside a frozen FP16 backbone.
    return module(x.to(module.weight.dtype)).to(x.dtype)


def _gather(table, ids):
    """Gather rows independently per batch. -1 is padding and masked downstream."""
    batch = torch.arange(table.shape[0], device=table.device)
    batch = batch.view(-1, *([1] * (ids.ndim - 1)))
    return table[batch, ids.clamp_min(0)]


def _best(scores, domain, valid, count):
    """Top-k ranked with ties resolved by earlier position, returned in time order."""
    count = min(count, scores.shape[-1])
    if count == scores.shape[-1]:
        return domain.masked_fill(~valid, -1)
    ids = scores.masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)[..., :count]
    selected = domain.gather(-1, ids).masked_fill(~valid.gather(-1, ids), -1)
    return selected.sort(dim=-1).values


def _candidates(scores, visible, block_size, top_blocks):
    """Blockwise maximum, including the most recent visible block among the winners."""
    B, Q, G = scores.shape
    groups = torch.arange(G, device=scores.device)
    valid = groups < visible[:, None]
    masked = scores.masked_fill(~valid, -torch.inf)
    padded = F.pad(masked, (0, (-G) % block_size), value=-torch.inf)
    block_scores = padded.reshape(B, Q, -1, block_size).amax(dim=-1)
    blocks = torch.arange(block_scores.shape[-1], device=scores.device)
    latest = (visible - 1) // block_size
    block_scores = block_scores.masked_fill(blocks == latest[:, None], torch.inf)
    block_ids = blocks.expand_as(block_scores)
    selected = _best(block_scores, block_ids, block_scores > -torch.inf, top_blocks)
    ids = selected[..., None] * block_size + torch.arange(block_size, device=scores.device)
    ids = ids.flatten(-2)
    return ids.masked_fill((ids < 0) | (ids >= visible[None, :, None]), -1)


def _append_table(state, name, rows, old_length):
    """Contiguous global table with bounded spare capacity. State holds physical tensors."""
    end = old_length + rows.shape[1]
    if state is None or end == 0:
        return rows
    table = state.get(name)
    if table is None or table.shape[1] < end:
        capacity = ((end + 63) // 64) * 64
        new = rows.new_empty(rows.shape[0], capacity, *rows.shape[2:])
        if old_length:
            new[:, :old_length].copy_(table[:, :old_length])
        table = state[name] = new
    if rows.shape[1]:
        table[:, old_length:end].copy_(rows.detach())
    return table[:, :end]


def _index_kl(scores, domain, valid, teacher):
    """Sum of KL(target || indexer) and valid query count; normalize on this domain."""
    mass = teacher.gather(-1, domain.clamp_min(0)).float().masked_fill(~valid, 0)
    total = mass.sum(dim=-1, keepdim=True)
    prob = mass / total.clamp_min(1e-30)
    log_pred = scores.float().masked_fill(~valid, -1e30).log_softmax(dim=-1)
    kl = (torch.xlogy(prob, prob) - prob * log_pred).sum()
    return kl, (total > 0).sum()


def _routing_counts(selected, oracle, visible, domain, valid, teacher):
    matched = (oracle[..., None, :] == selected[..., :, None]).any(-1) & (selected >= 0)
    counts = {
        "reference_top_k": (oracle >= 0).sum(),
        "matched_top_k": matched.sum(),
        "selected_entries": (selected >= 0).sum(),
        "eligible_entries": visible.sum() * selected.size(0),
        "valid_scored_entries": valid.sum(),
        # The dot product includes padding in this PyTorch implementation.
        "dot_products_per_head": selected.new_tensor(domain.numel()),
    }
    if teacher is not None:
        available = torch.arange(teacher.size(-1), device=teacher.device) < visible[:, None]
        counts["teacher_eligible_mass"] = teacher.masked_fill(~available, 0).sum()
        counts["teacher_candidate_mass"] = (
            teacher.gather(-1, domain.clamp_min(0)).masked_fill(~valid, 0).sum()
        )
        counts["teacher_selected_mass"] = (
            teacher.gather(-1, selected.clamp_min(0)).masked_fill(selected < 0, 0).sum()
        )
    return counts


class CSA2Attention(nn.Module):
    """One adapted Qwen attention layer, with per-request inference state supplied externally."""

    def __init__(self, base_attn, mode, cfg, make_candidates=False, initialize_latent=True, rotary=None):
        super().__init__()
        # swa = local window only (DeepSeek-V4.1's first two layers); it owns no global KV.
        if mode not in {"swa", "full", "reindex", "reuse"}:
            raise ValueError(f"Unknown CSA2 mode {mode}")
        self.base, self.cfg, self.mode = base_attn, cfg, mode
        self.make_candidates = make_candidates
        self.checkpoint_chunks = False  # Enabled by CSA2Qwen for memory-bounded training.
        # Plain attribute: registering Qwen's rotary module would cast inv_freq to FP16.
        self.__dict__["_rotary"] = rotary
        self.d = base_attn.head_dim
        hidden = base_attn.q_proj.in_features
        self.hk = base_attn.k_proj.out_features // self.d
        self.hq = base_attn.q_proj.out_features // self.d
        self.kv_width = self.hk * self.d
        self.raw_width = 2 * self.kv_width
        self.width = cfg.latent_dim or self.raw_width
        if min(cfg.m, cfg.window, cfg.chunk_size, cfg.index_heads, cfg.block_size, cfg.top_blocks) < 1 or cfg.top_k < 0:
            raise ValueError("Invalid CSA2 compression, selection or chunk size")
        if cfg.index_dim < 2 or cfg.latent_dim < 0:
            raise ValueError("index_dim must be at least 2 and latent_dim nonnegative")
        self.index_rope_dim = min(self.d, max(2, (cfg.index_dim // 4) * 2))
        # This adapter uses a low-rank index query specific to each indexing layer.
        # A tensor with shape [H_I, d_I] per query attends against one key per group.
        weight = base_attn.k_proj.weight
        factory = {"device": weight.device, "dtype": weight.dtype}
        eps = getattr(base_attn.k_norm, "variance_epsilon", 1e-6)
        if mode in {"full", "reindex"}:
            qr = min(hidden, cfg.index_heads * cfg.index_dim)
            self.index_q_down = nn.Linear(hidden, qr, bias=False, **factory)
            self.index_q_norm = nn.RMSNorm(qr, eps=eps, **factory)
            self.index_q = nn.Linear(qr, cfg.index_heads * cfg.index_dim, bias=False, **factory)
            self.index_weight = nn.Linear(hidden, cfg.index_heads, bias=False, **factory)
        if mode == "full":
            self.index_k = nn.Linear(self.width, cfg.index_dim, bias=False, **factory)
            self.index_k_norm = nn.RMSNorm(cfg.index_dim, eps=eps, **factory)
            if cfg.m > 1 and cfg.pooling == "gated":
                self.pool_gate = nn.Linear(hidden, self.width, bias=False, **factory)
                nn.init.zeros_(self.pool_gate.weight)
            if cfg.latent_dim:
                if cfg.latent_dim > min(hidden, self.raw_width):
                    raise ValueError("latent_dim exceeds the maximum joint K/V rank")
                if rotary is None:
                    raise ValueError("A latent Full layer needs Qwen's rotary embedding module.")
                self.latent_down = nn.Linear(hidden, self.width, bias=False, **factory)
                self.latent_up = nn.Linear(self.width, self.raw_width, bias=False, **factory)
                # Factorize the native, pre-KNorm, concatenated K/V weight once on CPU.
                # A restored checkpoint overwrites these weights, so it skips the SVD.
                if initialize_latent:
                    with torch.no_grad():
                        joint = torch.cat([weight.detach().float().cpu(),
                                           base_attn.v_proj.weight.detach().float().cpu()])
                        u, sigma, vt = torch.linalg.svd(joint, full_matrices=False)
                        self.latent_down.weight.copy_(vt[:self.width])
                        self.latent_up.weight.copy_(u[:, :self.width] * sigma[:self.width])

    def _split_kv(self, vector, cos, sin):
        """Native Qwen KNorm then RoPE, independently per KV head. V stays unrotated."""
        k, v = vector.split(self.kv_width, dim=-1)
        k = self.base.k_norm(k.unflatten(-1, (self.hk, self.d)))
        return _rotate(k, cos.unsqueeze(-2), sin.unsqueeze(-2)), v.unflatten(-1, (self.hk, self.d))

    def _local_table(self, state, name, current, start):
        """Fixed-size ring per layer. A chunk may transiently need the old tail and new rows."""
        if state is None:
            return current
        cap, n = self.cfg.window + self.cfg.m - 1, current.shape[1]
        if name not in state:
            state[name] = current.new_empty(current.shape[0], cap, *current.shape[2:])
        ring = state[name]
        old_indices = torch.arange(max(0, start-cap), start, device=current.device) % cap
        if n > 1 and start:
            source = torch.cat((ring.index_select(1, old_indices), current), dim=1)
        else:
            source = current
        new_indices = torch.arange(start+max(0, n-cap), start+n, device=current.device) % cap
        ring.index_copy_(1, new_indices, current[:, -cap:].detach())
        return ring if n == 1 else source

    def _build_global(self, x, raw, cos, sin, state, start):
        cfg = self.cfg
        m = cfg.m
        value = _project(self.latent_down, x) if cfg.latent_dim else raw
        # Qwen split-half RoPE duplicates its coefficients in the second half.
        twiddle = torch.cat((cos[..., :self.d//2], sin[..., :self.d//2]), -1)
        if m > 1:
            gate = _project(self.pool_gate, x) if cfg.pooling == "gated" else None
            if state is not None and start % m:
                value = torch.cat((state["tail_value"], value), dim=1)
                if gate is not None:
                    gate = torch.cat((state["tail_gate"], gate), dim=1)
                twiddle = torch.cat((state["tail_rope"], twiddle), dim=1)
            complete = value.shape[1] // m * m
            if state is not None:
                # clone even tiny tails so a view cannot retain the full prefill storage.
                for key, tensor in (("tail_value", value), ("tail_gate", gate), ("tail_rope", twiddle)):
                    if tensor is not None:
                        state[key] = tensor[:, complete:].detach().clone()
            values = value[:, :complete].unflatten(1, (complete // m, m)).float()
            if gate is None:
                value = values.mean(dim=2).to(x.dtype)
            else:
                gates = gate[:, :complete].unflatten(1, (complete // m, m)).float()
                value = (values * gates.softmax(dim=2)).sum(dim=2).to(x.dtype)
            twiddle = twiddle[:, :complete:m]
        group_cos, group_sin = twiddle.chunk(2, dim=-1)
        group_cos = torch.cat((group_cos, group_cos), -1)
        group_sin = torch.cat((group_sin, group_sin), -1)
        index = _project(self.index_k_norm, _project(self.index_k, value))
        index = _index_rope(index, group_cos, group_sin, self.index_rope_dim)
        old = start // m
        if cfg.latent_dim:
            # RoPE of entry j is recomputed from its position j*m when read, so the
            # cache stores only the latent (no per-entry cos/sin table).
            entries = value
        else:
            k, v = self._split_kv(value, group_cos, group_sin)
            entries = torch.cat((k.flatten(-2), v.flatten(-2)), -1)
        scales = None
        if cfg.kv_fp8:
            if state is None:
                entries = _fake_fp8(entries)
            else:
                packed, scale = _fp8_pack(entries)
                entries = _append_table(state, "global_fp8", packed, old)
                scales = _append_table(state, "global_scale", scale, old)
        if scales is None:
            entries = _append_table(state, "global_latent" if cfg.latent_dim else "global_kv", entries, old)
        return {"owner": self, "entries": entries, "scales": scales,
                "index_keys": _append_table(state, "index_keys", index, old)}

    def _read_selected(self, shared, selected, dtype):
        vec = _gather(shared["entries"], selected)
        if shared.get("scales") is not None:
            vec = _fp8_unpack(vec, _gather(shared["scales"], selected), dtype)
        if self.cfg.latent_dim:
            owner = shared["owner"]
            b, q, k = selected.shape
            positions = (selected.clamp_min(0) * self.cfg.m).reshape(b, q * k)
            cos, sin = owner._rotary(vec, positions)
            cos, sin = cos.reshape(b, q, k, -1), sin.reshape(b, q, k, -1)
            return owner._split_kv(_project(owner.latent_up, vec), cos, sin)
        k, v = vec.split(self.kv_width, dim=-1)
        return k.unflatten(-1, (self.hk, self.d)), v.unflatten(-1, (self.hk, self.d))

    def _score(self, x, cos, sin, visible, keys, candidates):
        cfg = self.cfg
        q = _project(self.index_q, _project(self.index_q_norm, _project(self.index_q_down, x)))
        q = _index_rope(q.unflatten(-1, (cfg.index_heads, cfg.index_dim)), cos, sin, self.index_rope_dim)
        weights = _project(self.index_weight, x).float() / math.sqrt(cfg.index_heads * cfg.index_dim)
        if candidates is None:
            domain = torch.arange(keys.shape[1], device=x.device).expand(*x.shape[:2], -1)
            dot = torch.einsum("bqhd,bgd->bqhg", q, keys)
        else:
            domain = candidates
            # Gather first so deeper Reindex actually evaluates fewer dot products.
            dot = torch.einsum("bqhd,bqgd->bqhg", q, _gather(keys, domain))
        scores = (dot.float().relu() * weights.unsqueeze(-1)).sum(dim=2)
        valid = (domain >= 0) & (domain < visible[None, :, None])
        return scores, domain, valid

    def forward_group(self, x, cos, sin, positions, state, shared, targets=None, routing=None):
        """Return output, transient group state, and teacher-to-indexer KL.

        x is already input-normalized; positions is [S], and cos/sin are [1 or B,S,d].
        state=None enables differentiable full-sequence training. An empty per-layer
        dict starts a cached request at zero; calls then append contiguous tokens.
        targets contains detached, head-aggregated teacher attention [B,S,N_raw].
        """
        cfg = self.cfg
        b, n, _ = x.shape
        if positions.shape != (n,) or not n:
            raise ValueError("positions must contain one absolute index per token")
        start = 0 if state is None else state.get("seen", 0)
        cos, sin = cos.expand(b, -1, -1), sin.expand(b, -1, -1)
        raw = torch.cat((self.base.k_proj(x), self.base.v_proj(x)), -1)
        k, v = self._split_kv(raw, cos, sin)
        k = self._local_table(state, "window_k", k, start)
        v = self._local_table(state, "window_v", v, start)
        q = self.base.q_norm(self.base.q_proj(x).unflatten(-1, (self.hq, self.d)))
        q = _rotate(q, cos.unsqueeze(-2), sin.unsqueeze(-2))
        if self.mode == "full":
            shared = self._build_global(x, raw, cos, sin, state, start)
        elif self.mode != "swa" and (not shared or "owner" not in shared):
            raise ValueError("A Full source must precede each Reindex/Reuse group")
        if state is not None:
            state["seen"] = start + n
        # Groups become eligible when all their tokens have left the native window.
        group_count = 0 if self.mode == "swa" else max(0, start + n - cfg.window) // cfg.m
        keys = shared["index_keys"][:, :group_count] if group_count else None
        teacher = None
        if targets is not None and self.mode in {"full", "reindex"} and group_count:
            with torch.no_grad():
                teacher = targets[..., :group_count*cfg.m].float().reshape(b, n, group_count, cfg.m).sum(-1)
        outputs, all_ids, all_candidates = [], [], []
        loss_sum = x.new_zeros((), dtype=torch.float32)
        count_sum = x.new_zeros((), dtype=torch.float32)
        cap = cfg.window + cfg.m - 1
        offsets = torch.arange(cap-1, -1, -1, device=x.device)
        for lo in range(0, n, cfg.chunk_size):
            hi = min(n, lo+cfg.chunk_size)
            sl = slice(lo, hi)
            pos = positions[sl]
            visible = (pos + 1 - cfg.window).clamp_min(0) // cfg.m
            if self.mode == "reuse":
                selected = shared["selected"][:, sl]
            elif group_count:
                candidates = shared.get("candidates") if self.mode == "reindex" and cfg.hierarchy else None
                candidates = candidates[:, sl] if candidates is not None else None
                scores, domain, valid = self._score(x[:, sl], cos[:, sl], sin[:, sl], visible, keys, candidates)
                selected = _best(scores.detach(), domain, valid, cfg.top_k)
                if self.make_candidates:
                    all_candidates.append(_candidates(scores.detach(), visible, cfg.block_size, cfg.top_blocks))
                if teacher is not None:
                    loss, count = _index_kl(scores, domain, valid, teacher[:, sl])
                    loss_sum, count_sum = loss_sum + loss, count_sum + count
                if routing is not None:
                    with torch.no_grad():
                        oracle = selected
                        if candidates is not None:
                            ref = self._score(x[:, sl], cos[:, sl], sin[:, sl], visible, keys, None)
                            oracle = _best(*ref, cfg.top_k)
                        measures = _routing_counts(
                            selected, oracle, visible, domain, valid, None if teacher is None else teacher[:, sl]
                        )
                        for name, value in measures.items():
                            routing[name] = routing.get(name, 0) + value
            else:
                selected = positions.new_empty((b, hi-lo, 0))
            if self.mode in {"full", "reindex"}:
                all_ids.append(selected)
            abs_local = pos[:, None] - offsets
            local_valid = abs_local >= (visible * cfg.m)[:, None]
            if state is not None and n == 1:
                local_ids = abs_local % cap
            else:
                source_start = max(0, start-cap)
                local_ids = (abs_local - source_start).clamp_min(0)
            local_ids = local_ids.masked_fill(~local_valid, 0)

            # Default arguments bind this chunk's indices: checkpoint recomputes later.
            def attend(qc, k_all, v_all, local_ids=local_ids, local_valid=local_valid, selected=selected):
                local_k, local_v = k_all[:, local_ids], v_all[:, local_ids]
                allowed = local_valid.expand(b, -1, -1)
                if selected.shape[-1]:
                    global_k, global_v = self._read_selected(shared, selected, qc.dtype)
                    local_k = torch.cat((global_k, local_k), dim=2)
                    local_v = torch.cat((global_v, local_v), dim=2)
                    allowed = torch.cat((selected >= 0, allowed), dim=2)
                queries = qc.unflatten(-2, (self.hk, self.hq // self.hk))
                logits = torch.einsum("bqhnd,bqkhd->bqhnk", queries, local_k) * self.base.scaling
                prob = logits.float().masked_fill(~allowed[:, :, None, None, :], -torch.inf)
                prob = prob.softmax(dim=-1).to(qc.dtype)
                return torch.einsum("bqhnk,bqkhd->bqhnd", prob, local_v).flatten(2)

            if state is None and torch.is_grad_enabled() and self.checkpoint_chunks:
                # Gathered per-query K/V dominate training memory; keep one chunk at a time.
                outputs.append(checkpoint(attend, q[:, sl], k, v, use_reentrant=False))
            else:
                outputs.append(attend(q[:, sl], k, v))
        if self.mode in {"full", "reindex"}:
            shared["selected"] = torch.cat(all_ids, dim=1)
        if self.mode == "full":
            shared["candidates"] = torch.cat(all_candidates, dim=1) if all_candidates else None
        return self.base.o_proj(torch.cat(outputs, dim=1)), shared, loss_sum / count_sum.clamp_min(1)
