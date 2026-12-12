#!/usr/bin/env python3
"""
unified_world_model.py — Model B, SCALABLE architecture (raises the ceiling).

WHY THIS REPLACES hybrid_world_model.py's module-stack:
The prototype used three separate networks (CNN → slot-attention → transformer decoder) joined
by cross-attention. That prototypes fine but has a hard ceiling:
  · the entire world must pass through K fixed slots,
  · vision and 文言 never share compute — they meet only at the final cross-attention,
  · there is nowhere to put 3D geometry or math tokens,
  · scaling means growing three things and re-tuning how they talk.

This design puts EVERYTHING in ONE token sequence through ONE transformer — the design that
actually scales (and what frontier multimodal models converge on):

  [OBS] p₁ p₂ … pₙ  [SCENE] g₁ … gₘ  [SLOT] s₁ … s_K  [MATH] …  文 言 之 …
                     ↓ one transformer, modality-tagged ↓
        Z = the residual stream itself (not a bespoke bottleneck)

The hybrid world-state is PRESERVED, not discarded (MODEL_B_DESIGN.md §0/§2):
  · SLOT tokens  = the discrete, nameable entities 文言 binds to  (learned queries)
  · SCENE tokens = the continuous geometric field (3DGS/geometry — "stuff", space)
  · 文言+math    = char tokens, in the SAME sequence
Because they are all tokens in one stream, space and language co-process at EVERY layer —
which is the cooperation thesis, implemented structurally rather than bolted on at the end.

Scaling knobs: dim / depth / heads / n_slots / n_field / patch. 30M → 1B+ without redesign.
Video = more patch tokens (temporal position ids). Math/3D = more token types. Nothing else changes.

  python3 unified_world_model.py            # shape + param report + one train step
"""
import json, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")

# modality tags — one learned embedding each, added to every token of that kind
MOD_PATCH, MOD_FIELD, MOD_SLOT, MOD_TEXT = 0, 1, 2, 3
N_MOD = 4


class Block(nn.Module):
    """Pre-norm transformer block; SDPA uses flash kernels when available."""
    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x, attn_mask=None):
        y = self.n1(x)
        x = x + self.attn(y, y, y, attn_mask=attn_mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class UnifiedWorldModel(nn.Module):
    """One transformer over [patches | field | slots | 文言+math]."""

    def __init__(self, vocab, dim=512, depth=8, heads=8, n_slots=16, n_field=32,
                 patch=8, img=64, max_text=64):
        super().__init__()
        self.dim, self.n_slots, self.n_field = dim, n_slots, n_field
        self.patch, self.img = patch, img
        self.n_patch = (img // patch) ** 2

        # --- token embedders (one per modality, all -> dim) ---
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)          # ViT-style patchify
        self.field_tok = nn.Parameter(torch.randn(n_field, dim) * 0.02)   # continuous "stuff"
        self.slot_tok = nn.Parameter(torch.randn(n_slots, dim) * 0.02)    # nameable entities
        self.text_embed = nn.Embedding(vocab, dim)
        self.mod_embed = nn.Embedding(N_MOD, dim)                   # modality tags
        self.pos_patch = nn.Parameter(torch.randn(1, self.n_patch, dim) * 0.02)
        self.pos_text = nn.Parameter(torch.randn(1, max_text, dim) * 0.02)

        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

        self.lm_head = nn.Linear(dim, vocab)                        # Z -> 文言/math
        self.geom_head = nn.Linear(dim, 9)                          # slot -> pos3/extent3/vel3
        self.proj_v = nn.Linear(dim, dim)                           # contrastive projections
        self.proj_t = nn.Linear(dim, dim)

    # ---------- assembling the one sequence ----------
    def encode_percept(self, img):
        """image -> [patch tokens | field tokens | slot tokens]; this IS the world-state Z."""
        B = img.size(0)
        p = self.patch_embed(img).flatten(2).transpose(1, 2) + self.pos_patch
        p = p + self.mod_embed.weight[MOD_PATCH]
        f = self.field_tok.unsqueeze(0).expand(B, -1, -1) + self.mod_embed.weight[MOD_FIELD]
        s = self.slot_tok.unsqueeze(0).expand(B, -1, -1) + self.mod_embed.weight[MOD_SLOT]
        return torch.cat([p, f, s], 1)

    def encode_text(self, tokens):
        t = self.text_embed(tokens) + self.pos_text[:, :tokens.size(1)]
        return t + self.mod_embed.weight[MOD_TEXT]

    def forward(self, img=None, tokens=None, causal_text=True):
        """Run the unified stack. Percept tokens attend freely; text tokens are causal so the
        model can GENERATE 文言 while reading the whole scene."""
        parts, n_perc = [], 0
        if img is not None:
            z = self.encode_percept(img)
            parts.append(z); n_perc = z.size(1)
        if tokens is not None:
            parts.append(self.encode_text(tokens))
        x = torch.cat(parts, 1)
        T = x.size(1)
        mask = None
        if tokens is not None and causal_text:
            # percept: bidirectional. text: causal, and may attend to all percept tokens.
            mask = torch.zeros(T, T, device=x.device, dtype=torch.bool)
            nt = tokens.size(1)
            causal = torch.ones(nt, nt, device=x.device, dtype=torch.bool).triu(1)
            mask[n_perc:, n_perc:] = causal
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.norm(x)
        out = {}
        if img is not None:
            out["patches"] = x[:, :self.n_patch]
            out["field"] = x[:, self.n_patch:self.n_patch + self.n_field]
            out["slots"] = x[:, self.n_patch + self.n_field:n_perc]
            out["slot_geom"] = self.geom_head(out["slots"])
        if tokens is not None:
            out["text"] = x[:, n_perc:]
            out["logits"] = self.lm_head(out["text"])
        return out

    # ---------- objectives ----------
    @staticmethod
    def info_nce(a, b, temp=0.07):
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        logits = a @ b.t() / temp
        tgt = torch.arange(a.size(0), device=a.device)
        return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))

    def losses(self, img_a, img_b, tokens, pad_id):
        """LANGUAGE (generate 文言 from Z) + GROUNDING (percept↔文言, contrastive)
        + CONSISTENCY (two views of the same thing, contrastive)."""
        o = self(img_a, tokens)
        lm = F.cross_entropy(o["logits"][:, :-1].reshape(-1, o["logits"].size(-1)),
                             tokens[:, 1:].reshape(-1), ignore_index=pad_id)
        v = self.proj_v(o["slots"].mean(1))
        t = self.proj_t(o["text"].mean(1))
        ground = self.info_nce(t, v)
        with torch.no_grad():
            pass
        ob = self(img_b, None)
        consist = self.info_nce(v, self.proj_v(ob["slots"].mean(1)))
        total = lm + 0.5 * ground + 0.5 * consist
        return total, {"lm": lm.item(), "ground": ground.item(), "consist": consist.item()}

    @torch.no_grad()
    def name(self, img, bos, eos, maxlen=6):
        seq = torch.full((img.size(0), 1), bos, device=img.device, dtype=torch.long)
        for _ in range(maxlen):
            logits = self(img, seq)["logits"][:, -1]
            seq = torch.cat([seq, logits.argmax(-1, keepdim=True)], 1)
        return seq


PRESETS = {                      # one knob-set; no redesign between scales
    "pilot":  dict(dim=384, depth=6,  heads=6,  n_slots=12, n_field=24),
    "base":   dict(dim=768, depth=12, heads=12, n_slots=16, n_field=32),
    "large":  dict(dim=1280, depth=24, heads=16, n_slots=32, n_field=64),
}


def main():
    vocab = len(json.load(open(VOCAB, encoding="utf-8")))
    for name, cfg in PRESETS.items():
        m = UnifiedWorldModel(vocab, **cfg)
        n = sum(p.numel() for p in m.parameters())
        print(f"[{name:6s}] {cfg} -> {n/1e6:.1f}M params")
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    m = UnifiedWorldModel(vocab, **PRESETS["pilot"]).to(dev)
    img_a = torch.randn(4, 3, 64, 64, device=dev)
    img_b = torch.randn(4, 3, 64, 64, device=dev)
    tok = torch.randint(5, vocab, (4, 6), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    for step in range(3):
        opt.zero_grad()
        loss, parts = m.losses(img_a, img_b, tok, 0)
        loss.backward(); opt.step()
        print(f"  step {step}: total={loss.item():.3f} {parts}")
    o = m(img_a, tok)
    print(f"[shapes] patches={tuple(o['patches'].shape)} field={tuple(o['field'].shape)} "
          f"slots={tuple(o['slots'].shape)} geom={tuple(o['slot_geom'].shape)} "
          f"logits={tuple(o['logits'].shape)}")
    print("[ok] unified space+文言/math stack trains — one sequence, one transformer.")


if __name__ == "__main__":
    main()
