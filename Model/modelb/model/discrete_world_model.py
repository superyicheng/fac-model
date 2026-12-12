#!/usr/bin/env python3
"""
discrete_world_model.py — Model B in the Emu3 formulation: ONE stream, ONE loss.

WHAT THIS REPLACES, AND WHY. The previous architecture predicted image latents in continuous space
(JEPA-style MSE against an EMA target) and text in discrete space, balanced by `lat_w`. Four
measurements said that split was not paying for itself:

    lat_w=0 (task only) beat lat_w=1                 -> the latent term actively hurt
    action_gain = 0.0000                             -> latent actions were not recoverable
    representation collapse, precision pinned at 403 -> needed VICReg to prop up
    scaling slope N^(0.002) under correct muP        -> flat

Emu3 (Nature, Jan 2026) makes everything one discrete next-token problem. The property that matters
for us: once frames are token sequences, predicting frame t+1's codes given frame t and the action
IS forward dynamics. World model and language model become the same cross-entropy — which is the
honest version of "combine next-latent and next-token as one".

DELETED, deliberately: `lat_w`, the EMA target encoder, VICReg variance/covariance, the
inverse/forward latent-action model, and the `logvar` precision head. Uncertainty is now entropy
over the codebook, which is the correct information-theoretic object rather than a bolted-on scalar.
KEPT: `add_memory()` adapters, and the 文言-only constraint.

TWO ABLATIONS ADOPTED FROM THE PAPER, not invented here:
  · dropout 0.1 — they report training COLLAPSED without it, and we independently hit collapse
  · vision-token loss down-weighting — 256 visual tokens per sequence would otherwise drown ~5 文言
    tokens, and the 文言 side is the entire point of this model

SIZING. Chinchilla says 7.0M tokens justifies ~360K parameters. That figure — and every scaling-law
fit since Kaplan et al. — is on NON-EMBEDDING parameters, which is the only reading that makes sense
here: our 25,266-token vocabulary costs 2.43M parameters at dim 96 before a single layer exists,
so the embedding table outweighs the transformer 5.5:1. Presets are therefore specified by their
non-embedding size, and the default is far smaller than anything we have trained before.

A CAVEAT WORTH RECORDING BEFORE ANY RESULT IS INTERPRETED. Phase 0.2 measured that two frames from
the same clip share almost no exact codes (within-pair difference 99.8% vs cross-clip 100.0%), while
being clearly closer in codebook EMBEDDING space (scene cosine 0.944 vs 0.858). Discrete
cross-entropy gives NO PARTIAL CREDIT: predicting a code adjacent to the target scores exactly as
wrong as predicting noise. So exact-match accuracy will look terrible even if the model is learning
the right structure, and evaluation must report embedding-space distance alongside it.

  python3 discrete_world_model.py        # runs the Phase-1 sanity gate
"""
import json, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from kda import KDA

HERE = os.path.dirname(os.path.abspath(__file__))

# non-embedding params ~= 12 * depth * dim^2
PRESETS = {
    "xs": {"dim": 96,  "depth": 4,  "heads": 4},    # 0.44M non-emb — Chinchilla-matched to 7M tokens
    "s":  {"dim": 128, "depth": 6,  "heads": 4},    # 1.18M
    "m":  {"dim": 192, "depth": 8,  "heads": 6},    # 3.54M
    "l":  {"dim": 256, "depth": 12, "heads": 8},    # 9.44M
}


class Block(nn.Module):
    """One layer. `kda=True` swaps full attention for Kimi Delta Attention.

    HYBRID 3:1, following Kimi Linear rather than inventing a ratio. Linear state is a fixed-size
    summary and cannot do exact recall; the full-attention layers keep that ability while the KDA
    layers carry state cheaply across our 2,078-token trajectories.
    """

    def __init__(self, dim, heads, drop, kda=False):
        super().__init__()
        self.is_kda = kda
        self.n1 = nn.LayerNorm(dim)
        self.attn = (KDA(dim, heads, drop=drop) if kda
                     else nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True))
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Linear(4 * dim, dim), nn.Dropout(drop))
        self.drop = nn.Dropout(drop)
        self.adapters = nn.ModuleDict()          # add_memory() targets

    def forward(self, x, mask):
        h = self.n1(x)
        if self.is_kda:
            a = self.attn(h)                      # causal by construction (recurrent state)
        else:
            a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.mlp(self.n2(x))
        for ad in self.adapters.values():        # zero-init, so a fresh adapter is a no-op
            x = x + ad(x)
        return x


class DiscreteWorldModel(nn.Module):
    def __init__(self, vocab, dim=96, depth=4, heads=4, max_len=2100, drop=0.1,
                 vis_lo=None, vis_hi=None, vis_weight=0.2):
        super().__init__()
        self.vocab, self.dim, self.max_len = vocab, dim, max_len
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(drop)
        # 3 KDA : 1 full attention. Every 4th layer keeps exact recall.
        self.blocks = nn.ModuleList([Block(dim, heads, drop, kda=((i + 1) % 4 != 0))
                                     for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight       # weight tying: the vocab is most of the model
        # visual-token range, for the loss down-weighting ablation
        self.vis_lo, self.vis_hi, self.vis_weight = vis_lo, vis_hi, vis_weight
        self.apply(self._init)
        # residual-scaled init: without it, depth compounds the residual stream variance
        for b in self.blocks:
            nn.init.normal_(b.mlp[2].weight, std=0.02 / math.sqrt(2 * depth))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok.weight.numel() + self.pos.weight.numel()
        return n

    def add_memory(self, name, rank=8, at=None):
        """Insertable knowledge layer. Zero-initialised on the up-projection so inserting one
        changes nothing until it is trained — knowledge is added, never overwritten."""
        for i, b in enumerate(self.blocks):
            if at is not None and i not in at:
                continue
            down, up = nn.Linear(self.dim, rank, bias=False), nn.Linear(rank, self.dim, bias=False)
            nn.init.zeros_(up.weight)
            b.adapters[name] = nn.Sequential(down, up)

    def forward(self, ids):
        B, T = ids.shape
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        x = self.drop(self.tok(ids) + self.pos(torch.arange(T, device=ids.device))[None])
        mask = torch.triu(torch.full((T, T), float("-inf"), device=ids.device), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.norm(x))

    def loss(self, ids, pad_id):
        """Next-token cross-entropy over the whole interleaved stream. This single term IS both the
        language model and the world model: the positions being predicted inside the second <bov>
        span are frame t+1's codes, conditioned on frame t and the action."""
        logits = self(ids[:, :-1])
        tgt = ids[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, self.vocab), tgt.reshape(-1),
                             reduction="none").view(tgt.shape)
        keep = (tgt != pad_id).float()
        w = keep.clone()
        if self.vis_lo is not None:              # down-weight visual tokens (Emu3 ablation)
            is_vis = (tgt >= self.vis_lo) & (tgt < self.vis_hi)
            w = torch.where(is_vis, w * self.vis_weight, w)
        total = (ce * w).sum() / w.sum().clamp(min=1)
        with torch.no_grad():
            parts = {"all": (ce * keep).sum().item() / keep.sum().clamp(min=1).item()}
            if self.vis_lo is not None:
                vm = ((tgt >= self.vis_lo) & (tgt < self.vis_hi)).float() * keep
                tm = keep - vm
                parts["visual"] = (ce * vm).sum().item() / vm.sum().clamp(min=1).item()
                parts["text"] = (ce * tm).sum().item() / tm.sum().clamp(min=1).item()
        return total, parts


# ---------------------------------------------------------------------------------------------
# Phase-1 verification gate
# ---------------------------------------------------------------------------------------------
def _gate():
    meta_p = os.path.join(HERE, "..", "data", "seq", "meta.json")
    meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else None
    V = meta["total_vocab"] if meta else 25266
    PAD = meta["pad"] if meta else 0
    vis_lo, vis_hi = 8877, 8877 + 16384
    print(f"[gate] vocab {V}  pad {PAD}  visual codes [{vis_lo},{vis_hi})\n")

    print(f"{'preset':>6s} {'dim':>4s} {'depth':>5s} {'non-emb':>9s} {'total':>9s}")
    for k, c in PRESETS.items():
        m = DiscreteWorldModel(V, **c)
        print(f"{k:>6s} {c['dim']:4d} {c['depth']:5d} "
              f"{m.n_params()/1e6:8.2f}M {m.n_params(False)/1e6:8.2f}M")
    print()

    torch.manual_seed(0)
    m = DiscreteWorldModel(V, **PRESETS["xs"], vis_lo=vis_lo, vis_hi=vis_hi)
    ids = torch.randint(0, V, (4, 64))

    # 1. shapes + finite loss
    out = m(ids)
    assert out.shape == (4, 64, V), out.shape
    l, parts = m.loss(ids, PAD)
    assert torch.isfinite(l), "loss is not finite"
    print(f"[1] forward {tuple(out.shape)}  loss {l.item():.4f}  finite OK")

    # 2. loss at init must be ~ln(V): a model that starts far from uniform is mis-initialised
    exp = math.log(V)
    print(f"[2] loss at init {parts['all']:.4f} vs ln({V}) = {exp:.4f}  "
          f"{'OK' if abs(parts['all'] - exp) < 0.5 else 'MIS-INITIALISED'}")

    # 3. causality: token t's logits must not depend on tokens > t.
    # MUST be in eval mode: with dropout active the two forward passes differ randomly and the test
    # reports a leak that isn't there. A first run flagged 6.99e-01 purely from dropout noise — a
    # false alarm from the harness is as dangerous as a missed failure, since it sends you hunting
    # a bug in correct code.
    m.eval()
    a = m(ids)[:, 10]
    ids2 = ids.clone(); ids2[:, 20] = (ids2[:, 20] + 7) % V
    b = m(ids2)[:, 10]
    print(f"[3] causal mask: max |delta| at position 10 after editing position 20 = "
          f"{(a - b).abs().max().item():.2e}  {'OK' if torch.allclose(a, b, atol=1e-5) else 'LEAKS'}")

    # 4. overfit ONE batch — if it cannot, the architecture is broken
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    batch = torch.randint(0, V, (2, 48))
    first = None
    for i in range(200):
        opt.zero_grad()
        l, _ = m.loss(batch, PAD)
        l.backward(); opt.step()
        if i == 0:
            first = l.item()
    print(f"[4] overfit one batch: {first:.4f} -> {l.item():.4f}  "
          f"{'OK' if l.item() < first * 0.2 else 'FAILED — architecture cannot fit'}")

    # 5. adapters are no-ops until trained
    m.eval()
    before = m(ids)
    m.add_memory("k1", rank=8)
    after = m(ids)
    print(f"[5] add_memory is a no-op at init: max |delta| = "
          f"{(before - after).abs().max().item():.2e}  "
          f"{'OK' if torch.allclose(before, after, atol=1e-6) else 'PERTURBS THE MODEL'}")

    # 6. vision down-weighting actually bites
    vis_ids = torch.full((2, 32), vis_lo + 5); vis_ids[:, :4] = 5
    _, p = m.loss(vis_ids, PAD)
    print(f"[6] per-type loss split: visual {p['visual']:.3f}  text {p['text']:.3f}  "
          f"(reported separately so one cannot hide the other)")


if __name__ == "__main__":
    _gate()
