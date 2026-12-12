#!/usr/bin/env python3
"""
hybrid_world_model.py — Model B scaffold (see modelb/MODEL_B_DESIGN.md).

A RUNNABLE plumbing skeleton of the hybrid world-state architecture. It proves the
end-to-end loop works on DUMMY data (no GPU, no real corpus); it is NOT a trained model.

The world-state Z is HYBRID (§0, §2), present from step 1:
  • slots  : K object-slots — nameable entities language binds to (+ explicit geometry)
  • field  : N continuous field-primitives (3DGS-style) — the space / "stuff" slots can't hold

Interfaces onto the ONE shared Z (§2, §3):
  • PerceptionEncoder : image ──► Z            (vision WRITES into Z; §2)
  • z_to_text         : Z ──► 文言+math         (read Z out in language;  §3.1)
  • text_to_z         : 文言 ──► Z (slots)       (language INSTANTIATES Z;  §3.1 grounding)
  • DynamicsPredictor : Z_t ──► Z_{t+1}         (prediction is physics;    §3.3)

Cooperation losses (§3), all on the SAME Z:
  • lm_loss     : z_to_text(Z_t) must reproduce the 文言 describing the scene
  • ground_loss : text_to_z(文言).slots must match the perceived slots  (word ↔ entity)
  • pred_loss   : DynamicsPredictor(Z_t) must match perceived Z_{t+1}   (seen = predicted)

Run:  python3 hybrid_world_model.py   → one train step on dummy data, prints shapes + losses.
"""
import json, math, os
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB_MANIFEST = os.path.join(HERE, "..", "tokenizer", "tokenizer_manifest.json")


# ----------------------------- the hybrid world-state -----------------------------
@dataclass
class WorldState:
    """Z — one shared, spatial world-state (§2). Hybrid: slots over a field."""
    slots: torch.Tensor       # [B, K, D]   object-slot features
    slot_geom: torch.Tensor   # [B, K, 9]   per-slot geometry: pos(3) extent(3) vel(3)
    field: torch.Tensor       # [B, N, Dg]  field primitives (3DGS-style: pos3 scale3 rot4 opacity1 feat)


# ----------------------------- perception: image -> Z -----------------------------
class PerceptionEncoder(nn.Module):
    """Vision observes Z (§2). A 2D image is a projection; the encoder writes BOTH
    the object-slots and the continuous field of the underlying 3D scene."""
    def __init__(self, D, K, N, Dg):
        super().__init__()
        self.K, self.N, self.Dg = K, N, Dg
        # Deeper conv trunk. The original 2-layer stack was enough for clean, centered object
        # renders but underfit real-world video, where one concept (水) spans a pouring glass,
        # surface ripples and river rapids — that abstraction needs depth, not more frames.
        c1, c2, c3 = 32, 64, 128
        self.cnn = nn.Sequential(
            nn.Conv2d(3, c1, 3, 2, 1), nn.GroupNorm(4, c1), nn.GELU(),    # 64->32
            nn.Conv2d(c1, c1, 3, 1, 1), nn.GroupNorm(4, c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, 2, 1), nn.GroupNorm(8, c2), nn.GELU(),   # 32->16
            nn.Conv2d(c2, c2, 3, 1, 1), nn.GroupNorm(8, c2), nn.GELU(),
            nn.Conv2d(c2, c3, 3, 2, 1), nn.GroupNorm(8, c3), nn.GELU(),   # 16->8
            nn.Conv2d(c3, D, 3, 2, 1), nn.GroupNorm(8, D), nn.GELU(),     # 8->4
        )
        self.slot_queries = nn.Parameter(torch.randn(K, D) * 0.02)       # learned slot anchors
        self.slot_attn = nn.MultiheadAttention(D, 4, batch_first=True)   # slots attend to pixels
        self.geom_head = nn.Linear(D, 9)                                 # slot -> geometry
        self.field_head = nn.Linear(D, N * Dg)                           # pooled scene -> field prims

    def forward(self, img):                                             # img [B,3,32,32]
        fmap = self.cnn(img)                                            # [B,D,8,8]
        B, D, h, w = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)                        # [B, h*w, D]
        q = self.slot_queries.unsqueeze(0).expand(B, -1, -1)           # [B,K,D]
        slots, _ = self.slot_attn(q, tokens, tokens)                    # [B,K,D]
        slot_geom = self.geom_head(slots)                              # [B,K,9]
        field = self.field_head(tokens.mean(1)).view(B, self.N, self.Dg)  # [B,N,Dg]
        return WorldState(slots, slot_geom, field)


# ----------------------------- language <-> Z -----------------------------
class LanguageInterface(nn.Module):
    """文言+math read out of Z, and text instantiated back into Z (§3.1)."""
    def __init__(self, vocab, D, K, N, Dg, n_layers=2):
        super().__init__()
        self.D = D
        self.embed = nn.Embedding(vocab, D)
        self.pos = nn.Parameter(torch.randn(1, 512, D) * 0.02)
        self.field_proj = nn.Linear(Dg, D)                             # field prims -> memory tokens
        dec = nn.TransformerDecoderLayer(D, 4, 4 * D, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec, n_layers)            # Z -> text
        self.lm_head = nn.Linear(D, vocab)
        enc = nn.TransformerEncoderLayer(D, 4, 4 * D, batch_first=True)
        self.text_enc = nn.TransformerEncoder(enc, n_layers)          # text -> Z(slots)
        self.to_slots = nn.MultiheadAttention(D, 4, batch_first=True)
        self.slot_q = nn.Parameter(torch.randn(K, D) * 0.02)

    def _memory(self, z):                                             # Z -> decoder memory
        return torch.cat([z.slots, self.field_proj(z.field)], dim=1)  # [B, K+N, D]

    def z_to_text(self, z, tokens):                                   # teacher-forced logits
        B, T = tokens.shape
        x = self.embed(tokens) + self.pos[:, :T]
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(tokens.device)
        h = self.decoder(x, self._memory(z), tgt_mask=mask)
        return self.lm_head(h)                                        # [B,T,vocab]

    def text_to_z(self, tokens):                                     # text instantiates slots
        B, T = tokens.shape
        x = self.embed(tokens) + self.pos[:, :T]
        h = self.text_enc(x)
        q = self.slot_q.unsqueeze(0).expand(B, -1, -1)
        slots, _ = self.to_slots(q, h, h)
        return slots                                                 # [B,K,D]


# ----------------------------- dynamics: Z_t -> Z_{t+1} -----------------------------
class DynamicsPredictor(nn.Module):
    """Prediction is physics (§3.3): roll the world-state forward one step."""
    def __init__(self, D, N, Dg, n_layers=2):
        super().__init__()
        enc = nn.TransformerEncoderLayer(D, 4, 4 * D, batch_first=True)
        self.slot_dyn = nn.TransformerEncoder(enc, n_layers)          # interacting objects
        self.field_dyn = nn.Sequential(nn.Linear(Dg, 4 * Dg), nn.GELU(), nn.Linear(4 * Dg, Dg))

    def forward(self, z):
        d_slots = self.slot_dyn(z.slots)                             # predict deltas
        d_field = self.field_dyn(z.field)
        return WorldState(z.slots + d_slots, z.slot_geom, z.field + d_field)


# ----------------------------- top-level model -----------------------------
class ModelB(nn.Module):
    def __init__(self, vocab, D=64, K=6, N=32, Dg=27):
        super().__init__()
        self.perceive = PerceptionEncoder(D, K, N, Dg)
        self.lang = LanguageInterface(vocab, D, K, N, Dg)
        self.dynamics = DynamicsPredictor(D, N, Dg)

    def forward(self, img, tokens, next_img):
        zt = self.perceive(img)                                      # perceive (§4)
        zt1 = self.perceive(next_img)
        # explain: read Z out in 文言
        logits = self.lang.z_to_text(zt, tokens[:, :-1])
        lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        # ground: language must instantiate the perceived slots (word <-> entity)
        slots_txt = self.lang.text_to_z(tokens)
        ground_loss = F.mse_loss(slots_txt, zt.slots.detach())
        # predict: dynamics(Z_t) must match perceived Z_{t+1}
        pred = self.dynamics(zt)
        pred_loss = F.mse_loss(pred.slots, zt1.slots.detach()) + F.mse_loss(pred.field, zt1.field.detach())
        total = lm_loss + ground_loss + pred_loss
        return total, {"lm": lm_loss.item(), "ground": ground_loss.item(), "pred": pred_loss.item()}


def main():
    torch.manual_seed(0)
    vocab = json.load(open(VOCAB_MANIFEST))["vocab_size"]
    B, T = 4, 24
    model = ModelB(vocab)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] hybrid world-model | vocab={vocab} | params={n_params/1e6:.2f}M")
    print(f"[Z] slots K=6 (D=64,+geom9) | field N=32 (Dg=27)  — hybrid, present from step 1")

    # DUMMY batch: random images + 文言 token ids + next-frame images
    img = torch.randn(B, 3, 32, 32)
    next_img = torch.randn(B, 3, 32, 32)
    tokens = torch.randint(5, vocab, (B, T))                         # skip special ids 0-4

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print("\n[train] 3 dummy steps (proving forward+backward+update on the shared Z):")
    for step in range(3):
        opt.zero_grad()
        loss, parts = model(img, tokens, next_img)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(f"  step {step}: total={loss.item():.4f}  "
              f"lm={parts['lm']:.4f} ground={parts['ground']:.4f} pred={parts['pred']:.4f}  |grad|={gnorm:.3f}")
    assert torch.isfinite(loss), "loss went non-finite"

    # sanity: shapes of Z and a text read-out
    z = model.perceive(img)
    logits = model.lang.z_to_text(z, tokens[:, :-1])
    print(f"\n[shapes] slots={tuple(z.slots.shape)} slot_geom={tuple(z.slot_geom.shape)} "
          f"field={tuple(z.field.shape)} | z_to_text logits={tuple(logits.shape)}")
    print("[ok] hybrid-Z loop runs end-to-end: perceive → (explain / ground / predict) → loss → step.")


if __name__ == "__main__":
    main()
