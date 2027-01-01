"""
model.py - DyadicConceptLM: Dyadic Shelf Attention + Coherence Write-Gating + Hierarchical Concept Memory.

Combines:
  1. DyadicShelfAttention: Multi-scale causal dyadic octaves + causal depthwise conv
     + RoPE sliding-window attention + two-stage salience-pooled shelf retrieval.
  2. CoherenceWriteGate: State-conditioned low-rank write gating on residual updates
     and concept readouts with L1 write-laziness regularization.
  3. Hierarchical Concept Memory (ConceptBranchL1 + ConceptLevel2): Two-level causal
     concept routing with recency-decayed + global cumulative chunk carry, cross-window
     L2 state carry, slot dropout, refractory slot-depletion, and deep concept readout.
"""
from dataclasses import dataclass, fields
from typing import Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt


@dataclass
class DyadicConceptConfig:
    vocab_size: int = 4096
    block_size: int = 1024
    d_model: int = 512
    n_head: int = 8
    hidden_dim: int = 1408
    n_passes: int = 6
    dropout: float = 0.05
    rank: int = 16
    bias: bool = False
    share_backbone: bool = False
    # Hierarchical Concept Memory (L1 + L2)
    use_concept_memory: bool = True
    n_concepts: int = 128
    n_concepts_l2: int = 64
    n_chunks: int = 16
    l1_layer: int = 1
    l2_layer: int = 3
    deep_concept_readout: bool = True
    pre_final_concept: bool = False
    fixed_concept_chunk_len: int = 0
    slot_drop: float = 0.125
    chunk_decay: float = 0.80
    l2_tau: float = 0.5
    use_slot_fatigue: bool = False
    # DyadicShelfAttention
    use_dyadic_shelf: bool = True
    chunk_size: int = 64
    top_k: int = 4
    map_dim: int = 32
    conv_kernel_size: int = 4
    max_local_stride: int = 128
    local_window: int = 256
    use_rope: bool = True
    rope_theta: float = 10000.0
    use_salience_landmarks: bool = True
    shelf_multi_content: bool = False
    # Coherence Write-Gating
    coherence_gate_bias: float = 4.0
    coherence_state_conditioned: bool = True
    # Multi-Token Prediction (training-only auxiliary heads)
    use_mtp: bool = False
    use_ckpt: bool = False
    # Coherence & Gauge Mechanisms
    use_immune_refractory: bool = False
    use_noether_gauge: bool = False
    use_contrastive_critic: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "DyadicConceptConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, bias: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_val = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_out = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


class CoherenceWriteGate(nn.Module):
    """State-conditioned low-rank write gate controlling which updates enter the residual stream."""
    def __init__(self, dim: int, rank: int = 16, init_bias: float = 4.0, state_conditioned: bool = True):
        super().__init__()
        self.state_conditioned = state_conditioned
        self.init_bias = init_bias
        self.gate_up_delta = nn.Linear(dim, rank, bias=False)
        if state_conditioned:
            self.gate_up_x = nn.Linear(dim, rank, bias=False)
            self.x_norm = RMSNorm(dim)
        else:
            self.gate_up_x = None
            self.x_norm = None
        self.gate_dn = nn.Linear(rank, dim, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.gate_up_delta.weight, std=0.02)
        if self.gate_up_x is not None:
            nn.init.normal_(self.gate_up_x.weight, std=0.02)
        nn.init.zeros_(self.gate_dn.weight)
        nn.init.constant_(self.gate_dn.bias, self.init_bias)

    def forward(self, delta: torch.Tensor, x: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.gate_up_delta(delta)
        if self.state_conditioned and x is not None:
            h = h + self.gate_up_x(self.x_norm(x))
        f = torch.sigmoid(self.gate_dn(h))
        return f * delta, f


_ROPE_CACHE = {}
_MASK_CACHE = {}


def _get_rope_cos_sin_1d(length: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    key = (length, head_dim, float(theta), str(device), dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        if len(_ROPE_CACHE) > 64:
            _ROPE_CACHE.clear()
        half = head_dim // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        pos = torch.arange(length, device=device, dtype=torch.float32)
        ang = pos[:, None] * inv[None, :]
        cached = (ang.cos().to(dtype), ang.sin().to(dtype))
        _ROPE_CACHE[key] = cached
    return cached


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def _get_window_mask(NB: int, W: int, device: torch.device) -> torch.Tensor:
    key = ("win", NB, W, str(device))
    mask = _MASK_CACHE.get(key)
    if mask is None:
        if len(_MASK_CACHE) > 64:
            _MASK_CACHE.clear()
        j = torch.arange(NB, device=device).view(NB, 1, 1)
        qi = torch.arange(W, device=device).view(1, W, 1)
        ki = torch.arange(2 * W, device=device).view(1, 1, 2 * W)
        prev_vis = (ki < W) & (j > 0)
        own_vis = ((ki - W) >= 0) & ((ki - W) <= qi)
        mask = (prev_vis | own_vis).view(1, NB, W, 2 * W)
        _MASK_CACHE[key] = mask
    return mask


def _get_shelf_masks(NC: int, device: torch.device):
    key = ("shelf", NC, str(device))
    cached = _MASK_CACHE.get(key)
    if cached is None:
        if len(_MASK_CACHE) > 64:
            _MASK_CACHE.clear()
        i_idx = torch.arange(NC, device=device)
        causal_chunk_mask = torch.tril(torch.ones(NC, NC, device=device, dtype=torch.bool), diagonal=-1)
        i_grid = i_idx.view(NC, 1)
        j_grid = i_idx.view(1, NC)
        cand_mask = (j_grid < i_grid) & ~((i_grid >= 3) & ((j_grid == 0) | (j_grid == i_grid - 1)))
        cached = (i_idx, causal_chunk_mask, cand_mask)
        _MASK_CACHE[key] = cached
    return cached


class StandardRoPEAttention(nn.Module):
    def __init__(self, config: DyadicConceptConfig):
        super().__init__()
        self.dim = config.d_model
        self.num_heads = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.rope_theta = config.rope_theta
        self.dropout_p = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.w_out = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.num_heads, self.head_dim
        q, k, v = self.qkv(x).view(B, T, 3, H, hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = _get_rope_cos_sin_1d(T, hd, self.rope_theta, x.device, q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=self.dropout_p if self.training else 0.0
        )
        return self.w_out(out.transpose(1, 2).contiguous().view(B, T, D))


class DyadicShelfAttention(nn.Module):
    """Local Dyadic Octaves + Causal Conv + RoPE Sliding Window + Two-Stage Shelf Retrieval."""
    def __init__(self, config: DyadicConceptConfig):
        super().__init__()
        self.dim = config.d_model
        self.num_heads = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.chunk_size = config.chunk_size
        self.top_k = config.top_k
        self.map_dim = config.map_dim
        self.local_window = config.local_window
        self.use_rope = config.use_rope
        self.rope_theta = config.rope_theta
        self.shelf_multi_content = config.shelf_multi_content

        num_octaves = math.ceil(math.log2(max(2, config.block_size)))
        strides = [1 << k for k in range(num_octaves)]
        if config.max_local_stride > 0:
            strides = [s for s in strides if s <= config.max_local_stride] or [1]
        self.strides = strides
        self.num_octaves = len(strides)

        self.w_k_win = nn.Linear(self.dim, self.dim, bias=config.bias) if self.local_window > 0 else None
        self.w_v_local = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_g_local = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_q_local = nn.Linear(self.dim, self.dim, bias=config.bias)

        self.octave_keys = nn.Parameter(torch.randn(self.num_octaves, self.num_heads, self.head_dim) * 0.02)
        prior = torch.tensor([1.0 / (1.0 + 0.1 * k) for k in range(self.num_octaves)], dtype=torch.float32)
        self.octave_bias = nn.Parameter(prior)

        k_sz = config.conv_kernel_size
        self.local_conv = nn.Conv1d(
            self.dim, self.dim, kernel_size=k_sz, padding=k_sz - 1, groups=self.dim, bias=config.bias
        )

        self.w_k_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_v_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_q_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.lens_q = nn.Linear(2 * self.head_dim, self.map_dim, bias=False)
        self.lens_k = nn.Linear(2 * self.head_dim, self.map_dim, bias=False)
        nn.init.normal_(self.lens_q.weight, std=0.02)
        nn.init.normal_(self.lens_k.weight, std=0.02)

        self.use_salience = config.use_salience_landmarks
        if self.use_salience:
            self.salience_weight_k = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
            self.salience_weight_q = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        else:
            self.salience_weight_k = None
            self.salience_weight_q = None

        self.w_out = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.gate = nn.Linear(self.dim, self.num_heads, bias=True)
        nn.init.constant_(self.gate.bias, 0.0)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def _window_attention(self, q: torch.Tensor, kv: torch.Tensor, W: int) -> torch.Tensor:
        B, T, H, hd = q.shape
        W = min(W, T)
        NB = (T + W - 1) // W
        pad = NB * W - T
        kv = F.pad(kv, (0, 0, 0, pad))
        q4 = F.pad(q, (0, 0, 0, 0, 0, pad)).view(B, NB * W, H, hd).transpose(1, 2)
        k4 = self.w_k_win(kv).view(B, NB * W, H, hd).transpose(1, 2)
        if self.use_rope:
            cos, sin = _get_rope_cos_sin_1d(NB * W, hd, self.rope_theta, q.device, q.dtype)
            q4, k4 = _apply_rope(q4, cos, sin), _apply_rope(k4, cos, sin)
        k_shift = F.pad(k4, (0, 0, W, 0))
        v_shift = F.pad(kv.view(B, NB * W, H, hd).transpose(1, 2), (0, 0, W, 0))
        q_blk = q4.view(B, H, NB, W, hd)
        k_blk = k_shift.unfold(2, 2 * W, W).transpose(-1, -2)
        v_blk = v_shift.unfold(2, 2 * W, W).transpose(-1, -2)
        mask = _get_window_mask(NB, W, q.device)
        out = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=mask.unsqueeze(0))
        return out.permute(0, 2, 3, 1, 4).reshape(B, NB * W, H, hd)[:, :T]

    def _forward_local_dyadic(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        val = F.silu(self.w_v_local(x)) * torch.sigmoid(self.w_g_local(x))
        conv_val = self.local_conv(val.transpose(1, 2))[:, :, :T].transpose(1, 2)
        combined_val = val + conv_val

        max_stride = self.strides[-1]
        padded_val = F.pad(combined_val, (0, 0, max_stride, 0))
        mailbox_slots = [padded_val[:, max_stride - s : max_stride - s + T, :] for s in self.strides]
        mailbox = torch.stack(mailbox_slots, dim=2).view(B, T, self.num_octaves, self.num_heads, self.head_dim)
        q = self.w_q_local(x).view(B, T, self.num_heads, self.head_dim)

        scores = torch.einsum("bthd,khd->bthk", q, self.octave_keys) * (1.0 / math.sqrt(self.head_dim))
        scores = scores + self.octave_bias.view(1, 1, 1, self.num_octaves)
        attn = self.dropout(F.softmax(scores, dim=-1))
        readout = torch.einsum("bthk,btkhd->bthd", attn, mailbox)

        if self.local_window > 0:
            readout = readout + self._window_attention(q, combined_val, min(self.local_window, T))
        return readout.contiguous().view(B, T, D)

    def _causal_window_salience_summary(self, u: torch.Tensor, W_q: int, stride: int) -> torch.Tensor:
        B, H, T, hd = u.shape
        W_q = max(1, min(W_q, T))
        scores = torch.einsum("bhtd,hd->bht", u, self.salience_weight_q) * (1.0 / math.sqrt(hd))
        flat_u = u.permute(0, 1, 3, 2).reshape(B * H, hd, T)
        pad_neg = F.pad(flat_u, (W_q - 1, 0), value=float("-inf"))
        win_max = F.max_pool1d(pad_neg, kernel_size=W_q, stride=stride).view(B, H, hd, -1).transpose(2, 3)

        pad_u = F.pad(u, (0, 0, W_q - 1, 0))
        pad_s = F.pad(scores, (W_q - 1, 0), value=float("-inf"))
        sub_w = F.softmax(pad_s.unfold(2, W_q, stride), dim=-1)
        unfold_u = pad_u.unfold(2, W_q, stride).permute(0, 1, 2, 4, 3)
        win_sal = (unfold_u * sub_w.unsqueeze(-1)).sum(dim=3)
        return torch.cat([win_sal, win_max], dim=-1)

    def _forward_shelf_retrieval(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd, C = self.num_heads, self.head_dim, self.chunk_size
        if T <= C:
            return torch.zeros(B, T, D, device=x.device, dtype=x.dtype)

        NC = (T + C - 1) // C
        T_pad = NC * C
        pad_t = T_pad - T
        x_in = F.pad(x, (0, 0, 0, pad_t)) if pad_t > 0 else x

        k_raw = self.w_k_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()
        v_raw = self.w_v_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()
        q_raw = self.w_q_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()

        G, NS = C // 2, 2
        k_c_pre = k_raw.view(B, H, NC, C, hd)
        if self.use_salience:
            k_sal = torch.einsum("bhncd,hd->bhnc", k_c_pre, self.salience_weight_k) * (1.0 / math.sqrt(hd))
            k_rep = (k_c_pre * F.softmax(k_sal, dim=-1).unsqueeze(-1)).sum(dim=3)
            k_summary = torch.cat([k_rep, k_c_pre.max(dim=3)[0]], dim=-1)
            q_summary_sub = self._causal_window_salience_summary(q_raw, W_q=min(16, C), stride=G)
        else:
            k_summary = torch.cat([k_c_pre.mean(dim=3), k_c_pre.max(dim=3)[0]], dim=-1)
            q_summary_sub = torch.cat([
                q_raw.view(B, H, NC * NS, G, hd).mean(dim=3),
                q_raw.view(B, H, NC * NS, G, hd).max(dim=3)[0]
            ], dim=-1)

        k_lm = F.normalize(self.lens_k(k_summary), p=2, dim=-1)
        q_lm_sub = F.normalize(self.lens_q(q_summary_sub), p=2, dim=-1).view(B, H, NC, NS, -1)

        if self.use_rope:
            cos_all, sin_all = _get_rope_cos_sin_1d(T_pad, hd, self.rope_theta, x.device, q_raw.dtype)
            q_raw, k_raw = _apply_rope(q_raw, cos_all, sin_all), _apply_rope(k_raw, cos_all, sin_all)

        q_c = q_raw.view(B, H, NC, NS, G, hd)
        k_flat, v_flat = k_raw.view(B * H, NC, C * hd), v_raw.view(B * H, NC, C * hd)

        coarse_logits_sub = torch.matmul(q_lm_sub, k_lm.unsqueeze(2).transpose(-1, -2)) * 10.0
        i_idx, causal_chunk_mask, cand_mask = _get_shelf_masks(NC, x.device)
        neg_inf = -1e4 if coarse_logits_sub.dtype == torch.float16 else -1e9
        coarse_logits_sub = coarse_logits_sub.masked_fill(~causal_chunk_mask.view(1, 1, NC, 1, NC), neg_inf)

        n_sel = min(self.top_k, NC)
        i_mid = (i_idx - 2).clamp(min=1)
        if self.shelf_multi_content and n_sel >= 4:
            local_chunks = max(1, self.local_window // C)
            j_grid, i_grid = i_idx.view(1, NC), i_idx.view(NC, 1)
            far_mask = (j_grid < i_grid - local_chunks) & (j_grid > 0)
            eff_mask = torch.where(far_mask.any(dim=-1, keepdim=True), far_mask, cand_mask)
            coarse_cand_sub = coarse_logits_sub.masked_fill(~eff_mask.view(1, 1, NC, 1, NC), neg_inf)
            _, top_k_content = coarse_cand_sub.topk(n_sel - 1, dim=-1)
            s1 = torch.zeros(1, 1, NC, 1, 1, dtype=torch.long, device=x.device).expand(B, H, NC, NS, 1)
            top_chunks_sub = torch.cat([s1, top_k_content], dim=-1)
        else:
            coarse_cand_sub = coarse_logits_sub.masked_fill(~cand_mask.view(1, 1, NC, 1, NC), neg_inf)
            _, top_chunks_s2 = coarse_cand_sub.topk(1, dim=-1)
            s0 = (i_idx - 1).clamp(min=0).view(1, 1, NC, 1, 1).expand(B, H, NC, NS, 1)
            slot_sub_list = [s0]
            if n_sel > 1:
                slot_sub_list.append(torch.zeros(1, 1, NC, 1, 1, dtype=torch.long, device=x.device).expand(B, H, NC, NS, 1))
            if n_sel > 2:
                slot_sub_list.append(top_chunks_s2)
            for k in range(3, n_sel):
                h_idx = torch.arange(H, device=x.device).view(1, H, 1, 1, 1)
                stride = (k * 7) + h_idx * 3
                i_v, i_mid_v = i_idx.view(1, 1, NC, 1, 1), i_mid.view(1, 1, NC, 1, 1)
                s_k = torch.where(i_v >= 3, 1 + ((i_v - 3 - (stride % i_mid_v)) % i_mid_v), (i_v - 1).clamp(min=0))
                slot_sub_list.append(s_k.expand(B, H, NC, NS, 1))
            top_chunks_sub = torch.cat(slot_sub_list[:n_sel], dim=-1)

        idx_sub = top_chunks_sub.reshape(B * H, NC * NS * n_sel, 1).expand(-1, -1, C * hd)
        k_sel = torch.gather(k_flat, 1, idx_sub).view(B, H, NC, NS, n_sel * C, hd)
        v_sel = torch.gather(v_flat, 1, idx_sub).view(B, H, NC, NS, n_sel * C, hd)

        fine_logits_sub = torch.matmul(q_c, k_sel.transpose(-1, -2)).view(B, H, NC, NS, G, n_sel, C) * (1.0 / math.sqrt(hd))
        top_scores_sub = torch.gather(coarse_logits_sub, -1, top_chunks_sub)
        slot_valid = top_scores_sub > (-5000.0 if coarse_logits_sub.dtype == torch.float16 else -1e5)

        valid_count = slot_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        valid_sum = torch.where(slot_valid, top_scores_sub, torch.zeros_like(top_scores_sub)).sum(dim=-1, keepdim=True)
        centered = torch.where(slot_valid, top_scores_sub - valid_sum / valid_count, torch.zeros_like(top_scores_sub))
        i_chunk = torch.arange(NC, device=x.device).view(1, 1, NC, 1, 1)
        delta_chunk = (i_chunk - top_chunks_sub).clamp(min=0).float()
        dist_bias = torch.where(slot_valid, -0.05 * torch.log1p(delta_chunk), torch.zeros_like(delta_chunk))
        slot_bridge = 0.2 * centered + dist_bias

        fine_logits_sub = fine_logits_sub + slot_bridge.view(B, H, NC, NS, 1, n_sel, 1)
        fine_logits_sub = fine_logits_sub.masked_fill(~slot_valid.view(B, H, NC, NS, 1, n_sel, 1), float("-inf"))
        fine_attn = torch.nan_to_num(F.softmax(fine_logits_sub.view(B, H, NC, NS, G, n_sel * C), dim=-1), 0.0)
        out_shelf = torch.matmul(fine_attn, v_sel).view(B, H, T_pad, hd).transpose(1, 2).contiguous().view(B, T_pad, D)
        return out_shelf[:, :T, :] if pad_t > 0 else out_shelf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        out_local = self._forward_local_dyadic(x)
        out_shelf = self._forward_shelf_retrieval(x)
        g = torch.sigmoid(self.gate(x)).unsqueeze(-1)
        if T <= self.chunk_size:
            g = torch.zeros_like(g)
        else:
            g = g * (torch.arange(T, device=x.device) >= self.chunk_size).view(1, T, 1, 1).to(g.dtype)
        fused = (1.0 - g) * out_local.view(B, T, self.num_heads, self.head_dim) + g * out_shelf.view(B, T, self.num_heads, self.head_dim)
        return self.w_out(fused.view(B, T, D))


def _make_chunk_causal_mask(n_chunks: int, n_concepts: int) -> torch.Tensor:
    total = n_chunks * n_concepts
    idx = torch.arange(total)
    sc = idx // n_concepts
    mask = torch.zeros(total, total)
    mask[sc > sc.unsqueeze(-1)] = float("-inf")
    return mask


def _make_decay_matrix(n_chunks: int, decay: float) -> torch.Tensor:
    idx = torch.arange(n_chunks)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    return torch.where(diff >= 0, decay ** diff.clamp(min=0).float(), torch.zeros_like(diff, dtype=torch.float32))


def _make_prev_decay(n_chunks: int, decay: float) -> torch.Tensor:
    return decay ** torch.arange(1, n_chunks + 1, dtype=torch.float32)


def _compute_router_stats(p: torch.Tensor, z_use: torch.Tensor, n_concepts: int):
    P = p.mean(dim=1)
    f = F.one_hot(p.argmax(dim=-1), num_classes=n_concepts).float().mean(dim=(0, 1)).detach()
    switch = n_concepts * (f * P).mean(dim=0).sum()
    z_loss = F.relu(z_use.abs() - 6.0).pow(2).mean()
    return switch, z_loss


def _mha_sdpa(mha: nn.MultiheadAttention, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
    B, L, D = x.shape
    H = mha.num_heads
    hd = D // H
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.view(B, L, 3, H, hd).unbind(dim=2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    sdpa_mask = None
    if attn_mask is not None:
        if attn_mask.dim() == 2:
            sdpa_mask = (attn_mask == 0).unsqueeze(0).unsqueeze(0)
        elif attn_mask.dim() == 3:
            sdpa_mask = attn_mask.view(B, H, L, L)
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=sdpa_mask, dropout_p=mha.dropout if mha.training else 0.0
    )
    return F.linear(out.transpose(1, 2).contiguous().view(B, L, D), mha.out_proj.weight, mha.out_proj.bias)


class DyadicConceptBlock(nn.Module):
    """Master transformer block: RMSNorm + DyadicShelfAttention (or RoPE Attn) + RMSNorm + SwiGLU."""
    def __init__(self, config: DyadicConceptConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.d_model)
        self.use_dyadic = config.use_dyadic_shelf
        self.attn = DyadicShelfAttention(config) if config.use_dyadic_shelf else StandardRoPEAttention(config)
        self.ln2 = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config.d_model, config.hidden_dim, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        h1 = self.ln1(x)
        a = self.attn(h1) if self.use_dyadic else self.attn(h1, causal=causal)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class ConceptBranchL1(nn.Module):
    """Level-1 token->concept routing with recency/global carry and CoherenceWriteGate."""
    def __init__(self, d_model=512, n_head=8, n_concepts=128, rank=16, dropout=0.05,
                 n_chunks=16, vocab=4096, slot_drop=0.125, chunk_decay=0.80,
                 state_conditioned=True, gate_bias=4.0, fixed_chunk_len=0,
                 use_noether_gauge: bool = False):
        super().__init__()
        self.n_concepts = n_concepts
        self.n_chunks = n_chunks
        self.n_head = n_head
        self.fixed_chunk_len = fixed_chunk_len
        self.slot_drop = slot_drop
        self.router_norm = RMSNorm(d_model)
        self.codebook = nn.Embedding(n_concepts, d_model)
        self.map = nn.Linear(d_model, n_concepts, bias=False)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.read_proj = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = CoherenceWriteGate(d_model, rank=rank, init_bias=gate_bias, state_conditioned=state_conditioned)
        self.aux_head = nn.Linear(d_model, vocab, bias=True)
        self.recency_logit = nn.Parameter(torch.zeros(n_concepts))
        self.chunk_recency_alpha = nn.Parameter(torch.zeros(n_head)) if use_noether_gauge else None

        nn.init.normal_(self.map.weight, std=0.10)
        nn.init.orthogonal_(self.codebook.weight)
        self.codebook.weight.data.mul_(0.2 / self.codebook.weight.std().clamp(min=1e-6))
        nn.init.normal_(self.read_proj.weight, std=0.02)
        nn.init.normal_(self.aux_head.weight, std=0.02)
        nn.init.zeros_(self.aux_head.bias)

        self.register_buffer("attn_mask", _make_chunk_causal_mask(n_chunks, n_concepts), persistent=False)
        self.register_buffer("decay_mat", _make_decay_matrix(n_chunks, chunk_decay), persistent=False)
        self.eps_scale = 0.2

    def forward(self, x: torch.Tensor, causal: bool = True):
        B, T, D = x.shape
        C = self.n_concepts
        if self.fixed_chunk_len > 0:
            ck = self.fixed_chunk_len
            K = -(-T // ck)
        else:
            K = self.n_chunks
            ck = -(-T // K)
        Tp = ck * K
        x_pad = F.pad(x, (0, 0, 0, Tp - T)) if Tp != T else x

        z = self.map(self.router_norm(x_pad))
        z_use = z * (1.0 + torch.randn_like(z) * self.eps_scale) if (self.training and torch.is_grad_enabled()) else z
        p = F.softmax(z_use, dim=-1)
        pk = p.view(B, K, ck, C)
        if Tp != T:
            pk = pk.clone()
            pk[:, -1, ck - (Tp - T):, :] = 0.0
        xk = x_pad.view(B, K, ck, D)

        E = torch.einsum("bknc,bknd->bkcd", pk, xk)
        Mp = pk.sum(dim=2).unsqueeze(-1)

        if causal:
            Ep_g, Mpp_g = torch.cumsum(E, dim=1), torch.cumsum(Mp, dim=1)
            eE_g, eM_g = torch.zeros_like(E), torch.zeros_like(Mp)
            eE_g[:, 1:] = Ep_g[:, :-1]
            eM_g[:, 1:] = Mpp_g[:, :-1]
            slots_g = eE_g / eM_g.clamp(min=0.5)

            W = self.decay_mat[:K, :K].to(dtype=E.dtype)
            Ep_d = torch.einsum("ij,bjcd->bicd", W, E)
            Mpp_d = torch.einsum("ij,bjcd->bicd", W, Mp)
            eE_d, eM_d = torch.zeros_like(E), torch.zeros_like(Mp)
            eE_d[:, 1:] = Ep_d[:, :-1]
            eM_d[:, 1:] = Mpp_d[:, :-1]
            slots_d = eE_d / eM_d.clamp(min=0.05)

            mix = torch.sigmoid(self.recency_logit).view(1, 1, C, 1).to(dtype=E.dtype)
            slots = mix * slots_d + (1.0 - mix) * slots_g + self.codebook.weight.view(1, 1, C, D)
            attn_mask = self.attn_mask[:K * C, :K * C].to(dtype=slots.dtype)
            if self.chunk_recency_alpha is not None:
                chunk_id = torch.arange(K * C, device=slots.device) // C
                delta_k = (chunk_id.unsqueeze(1) - chunk_id.unsqueeze(0)).clamp(min=0).to(dtype=slots.dtype)
                alpha = (0.05 * self.chunk_recency_alpha).to(dtype=slots.dtype).view(self.n_head, 1, 1)
                bias = -alpha * torch.log1p(delta_k).unsqueeze(0)
                attn_mask = (attn_mask.unsqueeze(0) + bias).unsqueeze(0).expand(B, self.n_head, K * C, K * C).reshape(B * self.n_head, K * C, K * C)
        else:
            slots = E / Mp.clamp(min=0.5) + self.codebook.weight.view(1, 1, C, D)
            attn_mask = None

        slots_flat = slots.reshape(B, K * C, D)
        mha_out, _ = self.attn(slots_flat, slots_flat, slots_flat, attn_mask=attn_mask)
        attn_out = (slots_flat + mha_out).view(B, K, C, D)

        if self.training and torch.is_grad_enabled() and self.slot_drop > 0.0:
            keep = (torch.rand(B, K, C, 1, device=attn_out.device) >= self.slot_drop).to(attn_out.dtype)
            attn_out_read = attn_out * (keep / max(1e-6, 1.0 - self.slot_drop))
        else:
            attn_out_read = attn_out

        read = torch.einsum("bknc,bkcd->bknd", pk, attn_out_read).reshape(B, Tp, D)[:, :T]
        aux_logits = self.aux_head(read)
        delta = self.read_proj(read)
        cw, _ = self.write_gate(delta, x)

        switch, z_loss = _compute_router_stats(p[:, :T], z_use[:, :T], C)
        chunk_clean = (E / Mp.clamp(min=0.5)).mean(dim=2).detach()
        return cw, p[:, :T], pk, attn_out, chunk_clean, aux_logits, switch, z_loss


class ConceptLevel2(nn.Module):
    """Level-2 abstract concept routing with cross-window carry, slot fatigue, and CoherenceWriteGate."""
    def __init__(self, d_model=512, n_head=8, n_concepts_l2=64, rank=16, dropout=0.05,
                 n_chunks=16, vocab=4096, slot_drop=0.125, chunk_decay=0.80, tau=0.5,
                 state_conditioned=True, gate_bias=4.0, use_slot_fatigue=False,
                 use_noether_gauge: bool = False):
        super().__init__()
        self.n_concepts = n_concepts_l2
        self.n_chunks = n_chunks
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.slot_drop = slot_drop
        self.tau = tau
        self.fatigue_kappa = nn.Parameter(torch.tensor(0.5)) if use_slot_fatigue else None
        self.chunk_recency_alpha = nn.Parameter(torch.zeros(n_head)) if use_noether_gauge else None
        if use_noether_gauge:
            self.gauge_proj = nn.Linear(d_model, 32, bias=False)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
        else:
            self.gauge_proj = None

        self.router_norm = RMSNorm(d_model)
        self.codebook = nn.Embedding(n_concepts_l2, d_model)
        self.map = nn.Linear(d_model, n_concepts_l2, bias=False)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)

        self.read_norm = RMSNorm(d_model)
        self.read_slot_norm = RMSNorm(d_model)
        self.read_q = nn.Linear(d_model, d_model, bias=False)
        self.read_k = nn.Linear(d_model, d_model, bias=False)
        self.read_proj = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = CoherenceWriteGate(d_model, rank=rank, init_bias=gate_bias, state_conditioned=state_conditioned)

        self.aux_bow_head = nn.Linear(d_model, vocab, bias=True)
        self.jepa_proj = nn.Linear(d_model, d_model, bias=False)
        self.jepa_next_proj = nn.Linear(d_model, d_model, bias=False)
        self.recency_logit = nn.Parameter(torch.zeros(n_concepts_l2))

        nn.init.normal_(self.map.weight, std=0.10)
        nn.init.orthogonal_(self.codebook.weight)
        self.codebook.weight.data.mul_(0.2 / self.codebook.weight.std().clamp(min=1e-6))
        nn.init.normal_(self.read_q.weight, std=0.02)
        nn.init.normal_(self.read_k.weight, std=0.02)
        nn.init.normal_(self.read_proj.weight, std=0.02)
        nn.init.normal_(self.aux_bow_head.weight, std=0.02)
        nn.init.zeros_(self.aux_bow_head.bias)
        nn.init.normal_(self.jepa_proj.weight, std=0.02)
        nn.init.normal_(self.jepa_next_proj.weight, std=0.02)

        self.register_buffer("attn_mask", _make_chunk_causal_mask(n_chunks, n_concepts_l2), persistent=False)
        self.register_buffer("decay_mat", _make_decay_matrix(n_chunks, chunk_decay), persistent=False)
        self.register_buffer("prev_pow", _make_prev_decay(n_chunks, chunk_decay), persistent=False)
        self.eps_scale = 0.2

    def forward(self, x_ctx: torch.Tensor, l1_slots: torch.Tensor, T: int, causal: bool,
                prev_Eg: torch.Tensor, prev_Mg: torch.Tensor,
                prev_Ed: torch.Tensor, prev_Md: torch.Tensor):
        B, K, C1, D = l1_slots.shape
        C2 = self.n_concepts
        H, dh = self.n_head, self.head_dim
        ck = -(-T // K)
        Tp = K * ck

        z = self.map(self.router_norm(l1_slots)) / self.tau
        z_use = z * (1.0 + torch.randn_like(z) * self.eps_scale) if (self.training and torch.is_grad_enabled()) else z
        p2 = F.softmax(z_use, dim=-1)

        E2 = torch.einsum("bkcm,bkcd->bkmd", p2, l1_slots)
        Mp2 = p2.sum(dim=2).unsqueeze(-1)

        if causal:
            Ep2_g = torch.cumsum(E2, dim=1) + prev_Eg.unsqueeze(1)
            Mpp2_g = torch.cumsum(Mp2, dim=1) + prev_Mg.unsqueeze(1)
            slots2_g = Ep2_g / Mpp2_g.clamp(min=0.5)

            W = self.decay_mat[:K, :K].to(dtype=E2.dtype)
            pp = self.prev_pow[:K].to(dtype=E2.dtype).view(1, K, 1, 1)
            Ep2_d = torch.einsum("ij,bjmd->bimd", W, E2) + pp * prev_Ed.unsqueeze(1)
            Mpp2_d = torch.einsum("ij,bjmd->bimd", W, Mp2) + pp * prev_Md.unsqueeze(1)
            slots2_d = Ep2_d / Mpp2_d.clamp(min=0.5)

            mix = torch.sigmoid(self.recency_logit).view(1, 1, C2, 1).to(dtype=E2.dtype)
            slots2 = mix * slots2_d + (1.0 - mix) * slots2_g + self.codebook.weight.view(1, 1, C2, D)
            attn_mask = self.attn_mask[:K * C2, :K * C2].to(dtype=slots2.dtype)
            if self.chunk_recency_alpha is not None:
                chunk_id = torch.arange(K * C2, device=slots2.device) // C2
                delta_k = (chunk_id.unsqueeze(1) - chunk_id.unsqueeze(0)).clamp(min=0).to(dtype=slots2.dtype)
                alpha = (0.05 * self.chunk_recency_alpha).to(dtype=slots2.dtype).view(self.n_head, 1, 1)
                bias = -alpha * torch.log1p(delta_k).unsqueeze(0)
                attn_mask = (attn_mask.unsqueeze(0) + bias).unsqueeze(0).expand(B, self.n_head, K * C2, K * C2).reshape(B * self.n_head, K * C2, K * C2)

            next_Eg, next_Mg = (0.5 * Ep2_g[:, -1]).detach(), (0.5 * Mpp2_g[:, -1]).detach()
            next_Ed, next_Md = Ep2_d[:, -1].detach(), Mpp2_d[:, -1].detach()
        else:
            slots2 = E2 / Mp2.clamp(min=0.5) + self.codebook.weight.view(1, 1, C2, D)
            attn_mask = None
            next_Eg = l1_slots.new_zeros(B, C2, D)
            next_Mg = l1_slots.new_zeros(B, C2, 1)
            next_Ed = l1_slots.new_zeros(B, C2, D)
            next_Md = l1_slots.new_zeros(B, C2, 1)

        slots2_flat = slots2.reshape(B, K * C2, D)
        mha_out2, _ = self.attn(slots2_flat, slots2_flat, slots2_flat, attn_mask=attn_mask)
        attn_out2 = (slots2_flat + mha_out2).view(B, K, C2, D)

        if self.training and torch.is_grad_enabled() and self.slot_drop > 0.0:
            keep2 = (torch.rand(B, K, C2, 1, device=attn_out2.device) >= self.slot_drop).to(attn_out2.dtype)
            attn_out2_read = attn_out2 * (keep2 / max(1e-6, 1.0 - self.slot_drop))
        else:
            attn_out2_read = attn_out2

        x_pad = F.pad(x_ctx, (0, 0, 0, Tp - T)) if Tp != T else x_ctx
        xk = x_pad.view(B, K, ck, D)

        q = self.read_q(self.read_norm(xk)).view(B, K, ck, H, dh).permute(0, 1, 3, 2, 4)
        k_slot = self.read_k(self.read_slot_norm(attn_out2)).view(B, K, C2, H, dh).permute(0, 1, 3, 2, 4)
        scores = torch.einsum("bkhnd,bkhmd->bkhnm", q, k_slot) / math.sqrt(dh)
        if self.fatigue_kappa is not None and causal:
            usage_k = p2.mean(dim=2).detach()
            Wc = self.decay_mat[:K, :K].to(dtype=usage_k.dtype)
            fat_raw = torch.einsum("ij,bjm->bim", Wc, usage_k)
            fat = torch.zeros_like(fat_raw)
            fat[:, 1:] = fat_raw[:, :-1]
            scores = scores - F.softplus(self.fatigue_kappa) * fat.view(B, K, 1, 1, C2).to(dtype=scores.dtype)
        alpha = F.softmax(scores, dim=-1)
        v_slot = attn_out2_read.view(B, K, C2, H, dh).permute(0, 1, 3, 2, 4)
        read2_flat = torch.einsum("bkhnm,bkhmd->bkhnd", alpha, v_slot).permute(0, 1, 3, 2, 4).reshape(B, Tp, D)

        delta2 = self.read_proj(read2_flat)
        cw2_full, _ = self.write_gate(delta2, x_pad)
        cw2 = cw2_full[:, :T]

        if Tp != T:
            valid = torch.ones(B, Tp, 1, device=cw2_full.device, dtype=cw2_full.dtype)
            valid[:, T:, :] = 0.0
            chunk_cw2 = (cw2_full * valid).view(B, K, ck, D).sum(dim=2) / valid.view(B, K, ck, 1).sum(dim=2).clamp(min=1.0)
        else:
            chunk_cw2 = cw2_full.view(B, K, ck, D).mean(dim=2)

        switch2, z_loss2 = _compute_router_stats(
            p2.reshape(B, K * C1, C2), (z_use * self.tau).reshape(B, K * C1, C2), C2
        )
        gauge = F.normalize(self.gauge_proj(attn_out2.mean(dim=2)), dim=-1) if self.gauge_proj is not None else None
        return cw2, p2, chunk_cw2, switch2, z_loss2, next_Eg, next_Mg, next_Ed, next_Md, attn_out2, gauge


def chunked_cross_entropy(hidden_states: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_size: int = 2048):
    total_tokens = hidden_states.size(0)
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    for i in range(0, total_tokens, chunk_size):
        h_c = hidden_states[i:i + chunk_size]
        t_c = targets[i:i + chunk_size]
        total_loss = total_loss + F.cross_entropy(F.linear(h_c, weight).float(), t_c, reduction="sum")
    return total_loss / max(1, total_tokens)


class DyadicConceptLM(nn.Module):
    """
    DyadicConceptLM:
      - Unshared or recurrent DyadicConceptBlock layers (DyadicShelfAttention + SwiGLU)
      - State-conditioned CoherenceWriteGate on every layer & concept readout
      - Two-level Hierarchical Concept Memory (ConceptBranchL1 + ConceptLevel2) with deep readout
    """
    def __init__(self, config: DyadicConceptConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.n_passes = config.n_passes
        self.block_size = config.block_size
        self.d_model = config.d_model
        self.n_chunks = config.n_chunks
        self.n_concepts_l2 = config.n_concepts_l2

        self.l1_off = False
        self.l2_off = False
        self.l2_scale = 1.0

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.mask_emb = nn.Parameter(torch.randn(config.d_model) * 0.02)
        self.drop = nn.Dropout(config.dropout)

        n_blocks = 1 if config.share_backbone else config.n_passes
        self.archetypes = nn.ModuleList([DyadicConceptBlock(config) for _ in range(n_blocks)])

        self.gamma = nn.ParameterList([nn.Parameter(torch.ones(config.d_model)) for _ in range(config.n_passes)])
        self.beta = nn.ParameterList([nn.Parameter(torch.zeros(config.d_model)) for _ in range(config.n_passes)])
        self.pass_gates = nn.ModuleList([
            CoherenceWriteGate(
                config.d_model, rank=config.rank, init_bias=config.coherence_gate_bias,
                state_conditioned=config.coherence_state_conditioned
            ) for _ in range(config.n_passes)
        ])
        self.ln_f = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        if config.use_concept_memory:
            self.branch1 = ConceptBranchL1(
                config.d_model, config.n_head, config.n_concepts, config.rank, config.dropout,
                config.n_chunks, config.vocab_size, slot_drop=config.slot_drop, chunk_decay=config.chunk_decay,
                state_conditioned=config.coherence_state_conditioned, gate_bias=config.coherence_gate_bias,
                fixed_chunk_len=config.fixed_concept_chunk_len,
                use_noether_gauge=config.use_noether_gauge,
            )
            self.gamma_c1 = nn.Parameter(torch.ones(config.d_model))
            self.branch2 = ConceptLevel2(
                config.d_model, config.n_head, config.n_concepts_l2, config.rank, config.dropout,
                config.n_chunks, config.vocab_size, slot_drop=config.slot_drop, chunk_decay=config.chunk_decay,
                tau=config.l2_tau, state_conditioned=config.coherence_state_conditioned,
                gate_bias=config.coherence_gate_bias, use_slot_fatigue=config.use_slot_fatigue,
                use_noether_gauge=config.use_noether_gauge,
            )
            self.gamma_c2 = nn.Parameter(torch.ones(config.d_model))
        else:
            self.branch1 = None
            self.branch2 = None

        if config.use_concept_memory and config.deep_concept_readout:
            self.final_c_norm = RMSNorm(config.d_model)
            self.final_c_slot_norm = RMSNorm(config.d_model)
            self.final_c_q = nn.Linear(config.d_model, config.d_model, bias=False)
            self.final_c_k = nn.Linear(config.d_model, config.d_model, bias=False)
            self.final_c_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.final_c_gate = CoherenceWriteGate(
                config.d_model, rank=config.rank, init_bias=config.coherence_gate_bias,
                state_conditioned=config.coherence_state_conditioned
            )
            self.gamma_cf = nn.Parameter(torch.ones(config.d_model))
        else:
            self.final_c_norm = None

        if config.use_mtp:
            self.mtp_heads = nn.ModuleList([
                nn.Sequential(RMSNorm(config.d_model), nn.Linear(config.d_model, config.d_model, bias=False))
                for _ in range(2)
            ])
        else:
            self.mtp_heads = None

        if config.use_contrastive_critic:
            self.coherence_critic = nn.Sequential(
                RMSNorm(config.d_model),
                nn.Linear(config.d_model, config.d_model // 4, bias=False),
                nn.SiLU(),
                nn.Linear(config.d_model // 4, 1, bias=False),
            )
        else:
            self.coherence_critic = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (CoherenceWriteGate, ConceptBranchL1, ConceptLevel2)):
                continue
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
        nn.init.normal_(self.mask_emb, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, CoherenceWriteGate):
                m.reset_parameters()

    def embed(self, idx: torch.Tensor, mask_emb_flags: Optional[torch.Tensor] = None):
        x = self.tok_emb(idx)
        if mask_emb_flags is not None:
            m = self.mask_emb.view(1, 1, -1).to(dtype=x.dtype)
            x = torch.where(mask_emb_flags.unsqueeze(-1), m, x)
        return self.drop(x)

    def _apply_final_concept_readout(self, x: torch.Tensor, l2_slots: torch.Tensor, T: int) -> torch.Tensor:
        B = x.size(0)
        K, C2 = l2_slots.size(1), self.n_concepts_l2
        H, dh = self.config.n_head, self.d_model // self.config.n_head
        ck = -(-T // K)
        Tp = K * ck
        xp = F.pad(x, (0, 0, 0, Tp - T)) if Tp != T else x
        qf = self.final_c_q(self.final_c_norm(xp)).view(B, K, ck, H, dh).permute(0, 1, 3, 2, 4)
        kf = self.final_c_k(self.final_c_slot_norm(l2_slots)).view(B, K, C2, H, dh).permute(0, 1, 3, 2, 4)
        vf = l2_slots.view(B, K, C2, H, dh).permute(0, 1, 3, 2, 4)
        af = F.softmax(torch.einsum("bkhnd,bkhmd->bkhnm", qf, kf) / math.sqrt(dh), dim=-1)
        rf = torch.einsum("bkhnm,bkhmd->bkhnd", af, vf).permute(0, 1, 3, 2, 4).reshape(B, Tp, self.d_model)[:, :T]
        df = self.final_c_proj(rf)
        cf, _ = self.final_c_gate(df, x)
        return x + (self.l2_scale * self.gamma_cf) * cf

    def score_chunk_coherence(self, h_out: torch.Tensor, K: int) -> torch.Tensor:
        if self.coherence_critic is None:
            raise RuntimeError("score_chunk_coherence called when use_contrastive_critic=False")
        B, T, D = h_out.shape
        ck = -(-T // K)
        Tp = K * ck
        hp = F.pad(h_out, (0, 0, 0, Tp - T)) if Tp != T else h_out
        h_chunks = hp.view(B, K, ck, D).mean(dim=2)
        return self.coherence_critic(h_chunks).squeeze(-1)

    def window(self, idx: torch.Tensor, lam: float, causal: bool = True,
               mask_emb_flags: Optional[torch.Tensor] = None, prev_l2=None,
               targets: Optional[torch.Tensor] = None):
        x = self.embed(idx, mask_emb_flags)
        return self.window_from_embeds(x, lam=lam, causal=causal, prev_l2=prev_l2, targets=targets)

    def window_from_embeds(self, x_emb: torch.Tensor, lam: float = 0.0, causal: bool = True,
                           prev_l2=None, targets: Optional[torch.Tensor] = None):
        B, T, _ = x_emb.shape
        x = x_emb
        aux_reg = x.new_zeros(())
        zero = x.new_zeros(())
        stats = {
            "sw1": zero, "z1": zero, "sw2": zero, "z2": zero,
            "p1": None, "aux1_logits": None, "chunk_cw2": None,
            "chunk_clean": None, "next_l2": None, "scene_loss": zero, "mtp_loss": zero,
            "gauge": None, "h_out": None,
        }

        l1_slots, l2_slots = None, None
        do_ckpt = self.config.use_ckpt and self.training and torch.is_grad_enabled()
        for l in range(self.n_passes):
            blk = self.archetypes[0] if self.config.share_backbone else self.archetypes[l]
            sub = ckpt(blk, x, causal, use_reentrant=False) if (do_ckpt and (l % 2 == 0)) else blk(x, causal)
            delta = sub - x
            w, _ = self.pass_gates[l](delta, x)
            x = x + self.gamma[l] * w + self.beta[l]
            if lam > 0:
                aux_reg = aux_reg + w.abs().mean()

            if self.branch1 is not None and l == self.config.l1_layer:
                cw1, p1, _, l1_slots, chunk_clean, aux1_logits, sw1, z1 = self.branch1(x, causal)
                stats.update({"sw1": sw1, "z1": z1, "p1": p1, "aux1_logits": aux1_logits, "chunk_clean": chunk_clean})
                if not self.l1_off:
                    x = x + self.gamma_c1 * cw1
                    if lam > 0:
                        aux_reg = aux_reg + cw1.abs().mean()

            if self.branch2 is not None and l == self.config.l2_layer and l1_slots is not None:
                if prev_l2 is not None:
                    pEg, pMg, pEd, pMd = prev_l2
                else:
                    pEg = l1_slots.new_zeros(B, self.n_concepts_l2, self.d_model)
                    pMg = l1_slots.new_zeros(B, self.n_concepts_l2, 1)
                    pEd = l1_slots.new_zeros(B, self.n_concepts_l2, self.d_model)
                    pMd = l1_slots.new_zeros(B, self.n_concepts_l2, 1)
                cw2, _, chunk_cw2, sw2, z2, nEg, nMg, nEd, nMd, l2_slots, gauge = self.branch2(
                    x, l1_slots, T, causal, pEg, pMg, pEd, pMd
                )
                stats.update({"sw2": sw2, "z2": z2, "chunk_cw2": chunk_cw2, "next_l2": (nEg, nMg, nEd, nMd), "gauge": gauge})
                if chunk_cw2 is not None and chunk_cw2.size(1) > 1 and B > 1:
                    cn = F.normalize(chunk_cw2.float(), dim=-1)
                    pos_sim = (cn[:, :-1] * cn[:, 1:]).sum(dim=-1)
                    neg_sim = (cn[:, :-1] * cn.roll(1, dims=0)[:, 1:]).sum(dim=-1)
                    stats["scene_loss"] = (1.0 - pos_sim).mean() + F.relu(neg_sim - 0.2).mean()
                if not self.l2_off and self.l2_scale > 0.0:
                    x = x + (self.l2_scale * self.gamma_c2) * cw2
                    if lam > 0:
                        aux_reg = aux_reg + (self.l2_scale * cw2).abs().mean()

            if self.config.pre_final_concept and l == self.n_passes - 2 and self.final_c_norm is not None and l2_slots is not None and not self.l2_off and self.l2_scale > 0.0:
                x = self._apply_final_concept_readout(x, l2_slots, T)

        if (not self.config.pre_final_concept) and self.final_c_norm is not None and l2_slots is not None and not self.l2_off and self.l2_scale > 0.0:
            x = self._apply_final_concept_readout(x, l2_slots, T)

        h_out = self.ln_f(x)
        stats["h_out"] = h_out
        if targets is not None:
            if self.mtp_heads is not None and self.training and torch.is_grad_enabled():
                mtp_l = []
                for k_off, mhead in enumerate(self.mtp_heads, start=1):
                    if T > k_off:
                        hk = h_out[:, :-k_off] + mhead(h_out[:, :-k_off])
                        mtp_l.append(chunked_cross_entropy(hk.reshape(-1, self.d_model), self.head.weight, targets[:, k_off:].reshape(-1)))
                if mtp_l:
                    stats["mtp_loss"] = sum(mtp_l) / len(mtp_l)
            return chunked_cross_entropy(h_out.reshape(-1, self.d_model), self.head.weight, targets.reshape(-1)), aux_reg, stats
        return self.head(h_out), aux_reg, stats

    def forward(self, idx: torch.Tensor):
        logits, _, _ = self.window(idx, 0.0, causal=True)
        return logits

    def configure_optimizers(self, weight_decay=0.10, learning_rate=8e-4, betas=(0.9, 0.95), router_lr=1.6e-3):
        decay, nodecay, router = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in ("branch1.map", "branch1.codebook", "branch2.map", "branch2.codebook")):
                router.append(p)
            elif p.dim() >= 2:
                decay.append(p)
            else:
                nodecay.append(p)
        use_fused = any(p.is_cuda for p in decay + nodecay + router)
        return torch.optim.AdamW([
            {"params": decay, "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
            {"params": router, "weight_decay": 0.0, "lr": router_lr},
        ], lr=learning_rate, betas=betas, fused=use_fused)

    @torch.no_grad()
    def eval_chain(self, val_t: torch.Tensor, block: int = 1024, bsz: int = 2, chain: int = 4,
                   max_chains: int = 64, device: str = "cuda"):
        n_chains = (len(val_t) - 1) // (block * chain)
        if n_chains == 0:
            return None
        was = self.training
        self.eval()
        total_loss, total_toks = 0.0, 0
        limit = min(n_chains, max_chains)
        for ci in range(0, limit, bsz):
            xb_l, yb_l = [], []
            for b in range(bsz):
                if ci + b >= limit:
                    break
                s = (ci + b) * block * chain
                seq = val_t[s:s + block * chain + 1]
                xb_l.append(seq[:-1].view(chain, block))
                yb_l.append(seq[1:].view(chain, block))
            if not xb_l:
                break
            xb = torch.stack(xb_l, dim=1).to(device)
            yb = torch.stack(yb_l, dim=1).to(device)
            prev_l2 = None
            for wi in range(chain):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ce, _, st = self.window(xb[wi], 0.0, causal=True, prev_l2=prev_l2, targets=yb[wi])
                prev_l2 = st["next_l2"]
                total_loss += ce.item() * yb[wi].numel()
                total_toks += yb[wi].numel()
        if was:
            self.train()
        return {"ce": total_loss / max(1, total_toks)}

    @torch.no_grad()
    def generate(self, prompt_tokens: torch.Tensor, max_new_tokens: int = 128,
                 temperature: float = 0.65, top_k: int = 40, repetition_penalty: float = 1.08,
                 use_immune_refractory: Optional[bool] = None, stride_ratio: float = 0.5,
                 min_p: float = 0.0, contrastive_alpha: float = 0.0,
                 contrastive_short_window: int = 32, best_of_n: int = 1,
                 lookahead_chunk: int = 32):
        if best_of_n > 1 and prompt_tokens.size(0) == 1:
            was = self.training
            self.eval()
            enabled = self.config.use_immune_refractory if use_immune_refractory is None else use_immune_refractory
            stride = max(1, int(self.block_size * stride_ratio)) if enabled else self.block_size
            idx = prompt_tokens.clone()
            prev_l2 = None
            if idx.size(1) > self.block_size:
                n_full = (idx.size(1) - 1) // self.block_size
                for wi in range(n_full):
                    _, _, st = self.window(idx[:, wi * self.block_size:(wi + 1) * self.block_size], 0.0, causal=True, prev_l2=prev_l2)
                    prev_l2 = st["next_l2"]
                tail_start = n_full * self.block_size
            else:
                tail_start = 0

            refrac = torch.zeros(1, self.vocab_size, device=idx.device, dtype=torch.float32) if enabled else None
            remaining = max_new_tokens
            while remaining > 0:
                step_n = min(lookahead_chunk, remaining)
                c_idx = idx.expand(best_of_n, -1).clone()
                c_tail = tail_start
                c_l2 = tuple(t.expand(best_of_n, *t.shape[1:]).clone() for t in prev_l2) if prev_l2 is not None else None
                c_refrac = refrac.expand(best_of_n, -1).clone() if refrac is not None else None
                logp_acc = torch.zeros(best_of_n, device=idx.device, dtype=torch.float32)

                for _ in range(step_n):
                    if c_idx.size(1) - c_tail > self.block_size:
                        _, _, st = self.window(c_idx[:, c_tail:c_tail + stride], 0.0, causal=True, prev_l2=c_l2)
                        c_l2 = st["next_l2"]
                        c_tail += stride
                    logits, _, st = self.window(c_idx[:, c_tail:], 0.0, causal=True, prev_l2=c_l2)
                    raw_logp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
                    next_logits = logits[:, -1, :] / max(temperature, 1e-5)
                    if repetition_penalty != 1.0:
                        if enabled and c_refrac is not None:
                            if st["p1"] is not None and self.branch1 is not None:
                                c_emb = F.normalize(st["p1"][:, -1, :] @ self.branch1.codebook.weight, dim=-1)
                                t_emb = F.normalize(self.tok_emb.weight, dim=-1)
                                tol = torch.sigmoid((c_emb @ t_emb.t() - 0.15) * 8.0)
                            else:
                                tol = 0.0
                            eff_pen = 1.0 + (repetition_penalty - 1.0) * c_refrac * (1.0 - tol)
                            next_logits = torch.where(next_logits < 0, next_logits * eff_pen, next_logits / eff_pen)
                        else:
                            for bi in range(best_of_n):
                                u = torch.unique(c_idx[bi, c_tail:])
                                pen = torch.ones_like(next_logits[bi])
                                pen[u] = repetition_penalty
                                next_logits[bi] = torch.where(next_logits[bi] < 0, next_logits[bi] * pen, next_logits[bi] / pen)
                    if min_p > 0.0:
                        p_tmp = F.softmax(next_logits, dim=-1)
                        p_thr = min_p * p_tmp.max(dim=-1, keepdim=True).values
                        next_logits = next_logits.masked_fill(p_tmp < p_thr, -float("inf"))
                    elif top_k > 0:
                        v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                        next_logits[next_logits < v[:, [-1]]] = -float("inf")
                    probs = F.softmax(next_logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                    logp_acc += torch.gather(raw_logp, 1, next_tok).squeeze(-1)
                    if enabled and c_refrac is not None:
                        c_refrac.mul_(0.985)
                        c_refrac.scatter_add_(1, next_tok, torch.ones_like(next_tok, dtype=c_refrac.dtype))
                    c_idx = torch.cat([c_idx, next_tok], dim=1)

                best_bi = 0
                best_score = -1e9
                for bi in range(best_of_n):
                    seq_tail = c_idx[bi, max(0, c_idx.size(1) - 160):].tolist()
                    trigrams = [tuple(seq_tail[j:j + 3]) for j in range(max(0, len(seq_tail) - 2))]
                    rep3 = 1.0 - (len(set(trigrams)) / max(1, len(trigrams))) if trigrams else 0.0
                    sc = (logp_acc[bi].item() / step_n) - 2.0 * rep3
                    if sc > best_score:
                        best_score = sc
                        best_bi = bi

                idx = c_idx[best_bi:best_bi + 1]
                tail_start = c_tail
                if c_l2 is not None:
                    prev_l2 = tuple(t[best_bi:best_bi + 1].clone() for t in c_l2)
                if c_refrac is not None:
                    refrac = c_refrac[best_bi:best_bi + 1].clone()
                remaining -= step_n
            if was:
                self.train()
            return idx

        was = self.training
        self.eval()
        enabled = self.config.use_immune_refractory if use_immune_refractory is None else use_immune_refractory
        stride = max(1, int(self.block_size * stride_ratio)) if enabled else self.block_size

        idx = prompt_tokens.clone()
        prev_l2 = None
        if idx.size(1) > self.block_size:
            n_full = (idx.size(1) - 1) // self.block_size
            for wi in range(n_full):
                _, _, st = self.window(idx[:, wi * self.block_size:(wi + 1) * self.block_size], 0.0, causal=True, prev_l2=prev_l2)
                prev_l2 = st["next_l2"]
            tail_start = n_full * self.block_size
        else:
            tail_start = 0

        refrac = torch.zeros(idx.size(0), self.vocab_size, device=idx.device, dtype=torch.float32) if enabled else None

        for _ in range(max_new_tokens):
            if idx.size(1) - tail_start > self.block_size:
                _, _, st = self.window(idx[:, tail_start:tail_start + stride], 0.0, causal=True, prev_l2=prev_l2)
                prev_l2 = st["next_l2"]
                tail_start += stride
            logits, _, st = self.window(idx[:, tail_start:], 0.0, causal=True, prev_l2=prev_l2)
            raw_logits = logits[:, -1, :]
            if contrastive_alpha > 0.0 and (idx.size(1) - tail_start) > contrastive_short_window:
                logits_short, _, _ = self.window(idx[:, -contrastive_short_window:], 0.0, causal=True)
                logp_full = F.log_softmax(raw_logits.float(), dim=-1)
                logp_short = F.log_softmax(logits_short[:, -1, :].float(), dim=-1)
                plaus_thr = math.log(max(min_p, 0.01))
                plaus_mask = logp_full >= (logp_full.max(dim=-1, keepdim=True).values + plaus_thr)
                cd_logits = (1.0 + contrastive_alpha) * logp_full - contrastive_alpha * logp_short
                cd_logits = cd_logits.masked_fill(~plaus_mask, -float("inf"))
                next_logits = cd_logits / max(temperature, 1e-5)
            else:
                next_logits = raw_logits / max(temperature, 1e-5)
            if repetition_penalty != 1.0:
                if enabled:
                    if st["p1"] is not None and self.branch1 is not None:
                        c_emb = F.normalize(st["p1"][:, -1, :] @ self.branch1.codebook.weight, dim=-1)
                        t_emb = F.normalize(self.tok_emb.weight, dim=-1)
                        sim = c_emb @ t_emb.t()
                        tol = torch.sigmoid((sim - 0.15) * 8.0)
                    else:
                        tol = 0.0
                    eff_pen = 1.0 + (repetition_penalty - 1.0) * refrac * (1.0 - tol)
                    next_logits = torch.where(next_logits < 0, next_logits * eff_pen, next_logits / eff_pen)
                else:
                    u = torch.unique(idx[:, tail_start:])
                    pen = torch.ones_like(next_logits)
                    pen[:, u] = repetition_penalty
                    next_logits = torch.where(next_logits < 0, next_logits * pen, next_logits / pen)
            if min_p > 0.0:
                p_tmp = F.softmax(next_logits, dim=-1)
                p_thr = min_p * p_tmp.max(dim=-1, keepdim=True).values
                next_logits = next_logits.masked_fill(p_tmp < p_thr, -float("inf"))
            elif top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            if enabled:
                refrac.mul_(0.985)
                refrac.scatter_add_(1, next_tok, torch.ones_like(next_tok, dtype=refrac.dtype))
            idx = torch.cat([idx, next_tok], dim=1)
        if was:
            self.train()
        return idx
