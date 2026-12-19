"""Small H-Net style byte-level model + no-chunking byte baseline.

H-Net design (following Hwang et al. 2025, scaled down for CPU):
  bytes -> embedding -> encoder transformer (byte level)
        -> routing module: boundary probability p_t from cosine similarity
           between projected adjacent encoder states (H-Net score
           s_t = 0.5 (1 - cos)), detrended by a per-position EMA of the
           score and passed through a learnable scale and bias,
           p_t = sigmoid(scale (s_t - ema_t) + bias); the bias gives the
           ratio loss one coherent knob for the overall rate, and the
           detrending stops top-k selection degenerating to the first
           k positions (both failure modes seen in early probes)
        -> boundary selection: top-k per sequence by p, k = T / target_ratio
           (first byte always a boundary). DEVIATION from H-Net's p > 0.5
           threshold, made deliberately at this scale: probes 2 to 4 showed
           the router score distribution is so concentrated early in
           training that the whole population flips across 0.5 together and
           collapses to one chunk within 10 steps, before the encoder has
           learned per-position signal. Top-k keeps the rate at exactly
           1/N and turns the router's job into ranking positions, which is
           the quantity the syntax alignment evaluation actually measures.
           The aux loss then optimizes the ranking margin directly.
        -> chunk pooling: mean of encoder states inside each chunk
        -> main transformer over the (much shorter) chunk sequence
        -> dechunking: each byte position receives its chunk's main state,
           then causal decoder blocks -> tied output head -> next-byte logits

Auxiliary loss (H-Net style ratio / load balancing), with a joint zero
at the desired solution (selected positions at p = 1, the rest at p = 0):
  ratio term   (N (F - 1/N))^2, F = mean boundary probability
  selected term (1 - G), G = mean p over selected positions (STE mask)
  unselected term U = mean p over unselected positions (STE mask)
With top-k selection the rate is exact by construction, so in practice
the selected / unselected pair does the work: it is a ranking margin
loss that pushes selected probabilities up and unselected ones down.
An earlier version used a global decisiveness term mean(4p(1-p)); the
first smoke run showed it fights the ratio term once p < 0.5 and the
router collapsed to a single chunk, so it was replaced by the selected /
unselected pair above, which is the role the G term plays in the paper.
A second probe showed mean-only terms still have a uniform-p attractor
(p_mean at target, almost no p over the 0.5 threshold); a smooth
over-threshold fraction surrogate (probe 3) and a learnable router bias
(probe 4) did not fix it either, because the score distribution itself
is near-constant across positions until the encoder differentiates.
That is why selection switched to top-k (see above).

Gradient path to the router: chunk representations are scaled by
p_ste / p_ste.detach() at each chunk's boundary position (straight-through
estimator), which is 1.0 in the forward pass but carries gradient to p.

Dechunking follows H-Net: byte positions receive the main network output
of their own chunk (gather, no byte-level skip from the encoder), so the
LM loss itself must flow through the chunks. An encoder skip connection
here lets the decoder bypass the chunks entirely and was removed after
the first smoke run collapsed to one chunk per sequence.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(t: int, device) -> torch.Tensor:
    return torch.triu(torch.full((t, t), float("-inf"), device=device), 1)


class SelfBlock(nn.Module):
    def __init__(self, d: int, heads: int, d_ff: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, x, key_mask=None):
        # key_mask: (B, S) additive-ready bool mask of valid keys, or None
        b, s, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, d // self.heads).transpose(1, 2)
        k = k.view(b, s, self.heads, d // self.heads).transpose(1, 2)
        v = v.view(b, s, self.heads, d // self.heads).transpose(1, 2)
        mask = causal_mask(s, x.device)
        if key_mask is not None:
            pad = torch.where(key_mask, 0.0, float("-inf"))
            mask = mask.unsqueeze(0) + pad[:, None, None, :]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).reshape(b, s, d)
        x = x + self.out(attn)
        x = x + self.ff(self.ln2(x))
        return x


class HNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["d_model"]
        self.target_ratio = cfg["target_ratio"]
        self.emb = nn.Embedding(cfg["vocab_size"], d)
        self.pos = nn.Embedding(cfg["max_len"], d)
        self.cpos = nn.Embedding(cfg["max_len"], d)
        self.dpos = nn.Embedding(cfg["max_len"], d)
        for emb in (self.emb, self.pos, self.cpos, self.dpos):
            nn.init.normal_(emb.weight, std=0.02)
        self.encoder = nn.ModuleList(
            [SelfBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["enc_layers"])])
        self.router_q = nn.Linear(d, d, bias=False)
        self.router_k = nn.Linear(d, d, bias=False)
        # learnable scale and bias on the router score: without a bias, no
        # parameter can shift all boundary probabilities together, and the
        # encoder's drift toward locally smooth states (cos -> 1, p -> 0)
        # collapsed the router within 10 steps in probe runs 2 and 3. The
        # bias gives the ratio loss a single coherent knob for the rate.
        self.router_scale = nn.Parameter(torch.tensor(10.0))
        self.router_bias = nn.Parameter(torch.tensor(0.0))
        # per-position EMA of the raw router score, used to detrend the
        # score before ranking: adjacent encoder states get systematically
        # more similar with position in a causal encoder, so the raw score
        # decreases with t and top-k selection degenerated to "the first
        # k positions" (probe 5: 99% of chunks had length 1, followed by
        # one giant chunk). Ranking by score minus its positional EMA
        # makes selection depend on content, not position. A z-scored
        # variant (dividing by a positional scale EMA, probe 7) inverted
        # the failure (all boundaries in the first 128 positions at eval)
        # and was reverted; plain mean detrending had the best verified
        # eval distribution. Known residual: the first quarter of each
        # window still gets fewer boundaries than the rest.
        self.register_buffer("score_ema",
                             torch.full((cfg["max_len"],), 0.5))
        self.ema_momentum = 0.95
        self.main = nn.ModuleList(
            [SelfBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["main_layers"])])
        self.decoder = nn.ModuleList(
            [SelfBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["dec_self_layers"])])
        self.ln_f = nn.LayerNorm(d)

    def route(self, h):
        """Boundary probabilities p (B, T); p[:, 0] = 1 by construction."""
        q = F.normalize(self.router_q(h), dim=-1)
        k = F.normalize(self.router_k(h), dim=-1)
        cos = (q[:, 1:] * k[:, :-1]).sum(-1)
        score = 0.5 * (1.0 - cos)
        t = score.shape[1]
        if self.training:
            with torch.no_grad():
                batch_mean = score.detach().mean(0)
                self.score_ema[1:t + 1] = (
                    self.ema_momentum * self.score_ema[1:t + 1]
                    + (1 - self.ema_momentum) * batch_mean)
        adjusted = score - self.score_ema[1:t + 1]
        p_rest = torch.sigmoid(self.router_scale * adjusted + self.router_bias)
        ones = torch.ones_like(p_rest[:, :1])
        return torch.cat([ones, p_rest], dim=1)

    def select(self, p):
        """Top-k boundary selection per sequence; position 0 always in.

        Returns a bool mask (B, T) with exactly k = max(1, T // N)
        boundaries per sequence (position 0 plus the k-1 highest p).
        """
        b, t = p.shape
        k = max(1, int(round(t / self.target_ratio)))
        mask = torch.zeros_like(p, dtype=torch.bool)
        if k > 1:
            top = p[:, 1:].topk(k - 1, dim=1).indices
            mask.scatter_(1, top + 1, True)
        mask[:, 0] = True
        return mask

    def forward(self, x):
        b, t = x.shape
        pos = torch.arange(t, device=x.device)
        h = self.emb(x) + self.pos(pos)[None]
        for blk in self.encoder:
            h = blk(h)
        p = self.route(h)
        mask = self.select(p)
        chunk_id = mask.long().cumsum(1) - 1
        n_chunks = int(chunk_id.max().item()) + 1

        # mean pooling of encoder states into chunks
        flat_id = (chunk_id + torch.arange(b, device=x.device)[:, None] * n_chunks).reshape(-1)
        pooled = h.new_zeros(b * n_chunks, h.shape[-1])
        pooled.index_add_(0, flat_id, h.reshape(b * t, -1))
        counts = h.new_zeros(b * n_chunks, 1)
        counts.index_add_(0, flat_id, torch.ones(b * t, 1, device=x.device, dtype=h.dtype))
        pooled = (pooled / counts.clamp(min=1)).view(b, n_chunks, -1)
        chunk_mask = counts.view(b, n_chunks) > 0

        # straight-through scale so the router gets LM gradient via p
        b_ste = mask.float() + p - p.detach()
        bp = h.new_zeros(b * n_chunks)
        bp.index_add_(0, flat_id, (b_ste * mask.float()).reshape(-1))
        bp = bp.view(b, n_chunks)
        scale = bp / bp.detach().clamp(min=1e-4)
        pooled = pooled * scale.unsqueeze(-1)

        m = pooled + self.cpos(torch.arange(n_chunks, device=x.device))[None]
        for blk in self.main:
            m = blk(m, key_mask=chunk_mask)
        # dechunk: each byte position gets its own chunk's main state
        y = m.gather(1, chunk_id.unsqueeze(-1).expand(-1, -1, m.shape[-1]))
        y = y + self.dpos(pos)[None]
        for blk in self.decoder:
            y = blk(y)
        logits = self.ln_f(y) @ self.emb.weight.t()

        f_rate = mask.float().mean()
        mean_chunks = chunk_id[:, -1].float().mean() + 1.0
        stats = {
            "boundary_rate": float(f_rate.item()),
            "mean_chunk_len": float(t / mean_chunks.item()),
            "p_mean": float(p[:, 1:].detach().mean().item()),
        }
        self._last_mask = mask
        return logits, p, mask, stats

    def aux_loss(self, p, mask=None):
        if mask is None:
            mask = self._last_mask
        n = self.target_ratio
        p_rest = p[:, 1:]
        m_rest = mask[:, 1:]
        f = p_rest.mean()
        b_ste = m_rest.float() + p_rest - p_rest.detach()
        denom_sel = b_ste.sum().clamp(min=1.0)
        denom_unsel = (1.0 - b_ste).sum().clamp(min=1.0)
        g = (p_rest * b_ste).sum() / denom_sel
        u = (p_rest * (1.0 - b_ste)).sum() / denom_unsel
        return (n * (f - 1.0 / n)) ** 2 + (1.0 - g) + u


class ByteBaseline(nn.Module):
    """Same harness, no chunking: embedding + transformer + tied head."""

    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["d_model"]
        self.emb = nn.Embedding(cfg["vocab_size"], d)
        self.pos = nn.Embedding(cfg["max_len"], d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [SelfBlock(d, cfg["n_heads"], cfg["d_ff"]) for _ in range(cfg["layers"])])
        self.ln_f = nn.LayerNorm(d)

    def forward(self, x):
        t = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))[None]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h) @ self.emb.weight.t(), None, None, {}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
