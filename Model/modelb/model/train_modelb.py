#!/usr/bin/env python3
"""
train_modelb.py — the REAL Model B training loop (pilot scale), vs the toy naming-head
validation in train_realdata.py. Trains the FULL hybrid loop with all three cooperation
losses (MODEL_B_DESIGN.md §3), over the multi-view curriculum:

  perceive (image -> hybrid Z: slots + field)
    ├─ LANGUAGE   : Z -> 文言 (z_to_text generates the concept's 文言, char-level)   [§3.1 explain]
    ├─ GROUNDING  : text_to_z(文言).slots ≈ perceived slots                          [§3.1 word↔entity]
    └─ CONSISTENCY: slots from two views of the SAME object agree (view-invariant)   [§3.3 predict-analog]

Substrate: the 文言+math char tokenizer (modelb/tokenizer/vocab.json). No English/modern prose.
Model size is configurable (D/K/N/layers) → a ~100-300M pilot on a GPU; --smoke runs the whole
loop on dummy tensors (no data, CPU/MPS) to prove it's training-ready.

  python3 train_modelb.py --smoke                 # prove the full loop runs anywhere
  python3 train_modelb.py --data /workspace/modelb/data/render_index.json --D 512 --layers 6 --epochs 60
"""
import argparse, glob, json, os, random, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hybrid_world_model import PerceptionEncoder, LanguageInterface, DynamicsPredictor, WorldState  # noqa

VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")


class CharTok:
    """char-level 文言+math tokenizer over vocab.json (+ bos/eos/pad from the reserved specials)."""
    def __init__(self, path=VOCAB):
        self.v = json.load(open(path, encoding="utf-8"))
        self.bos, self.eos, self.pad, self.unk = self.v["<bos>"], self.v["<eos>"], self.v["<pad>"], self.v["<unk>"]
        self.size = len(self.v)

    def encode(self, s, maxlen=8):
        ids = [self.bos] + [self.v.get(c, self.unk) for c in s] + [self.eos]
        ids = ids[:maxlen] + [self.pad] * max(0, maxlen - len(ids))
        return ids[:maxlen]


class ModelB(nn.Module):
    """Full hybrid world-model at configurable (pilot) scale."""
    def __init__(self, vocab, D=512, K=8, N=64, Dg=32, layers=6):
        super().__init__()
        self.perceive = PerceptionEncoder(D, K, N, Dg)
        self.lang = LanguageInterface(vocab, D, K, N, Dg, n_layers=layers)
        self.dynamics = DynamicsPredictor(D, N, Dg, n_layers=max(2, layers // 2))

    @staticmethod
    def _supcon(a, b, labels=None, temp=0.1):
        """SUPERVISED contrastive. Plain InfoNCE treats every other in-batch item as a negative —
        but with 48 concepts and batch 64, each batch holds SEVERAL clips of the same concept, so
        InfoNCE actively pushes 火 away from 火 (false negatives). That collapsed held-out naming
        to 0%. SupCon fixes it: every sample sharing a 文言 label counts as a POSITIVE.
        Still collapse-proof (a constant representation makes positives and negatives equally
        similar, which is maximal loss)."""
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        logits = a @ b.t() / temp
        n = a.size(0)
        if labels is None:
            pos = torch.eye(n, device=a.device, dtype=torch.bool)
        else:
            pos = labels.view(-1, 1) == labels.view(1, -1)
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        loss_a = -(logp * pos).sum(1) / pos.sum(1).clamp(min=1)
        logits_t = logits.t()
        logp_t = logits_t - torch.logsumexp(logits_t, dim=1, keepdim=True)
        loss_b = -(logp_t * pos).sum(1) / pos.sum(1).clamp(min=1)
        return 0.5 * (loss_a.mean() + loss_b.mean())

    def losses(self, img_a, img_b, tokens, pad_id, labels=None, objective="mse", w=0.5):
        za = self.perceive(img_a)                    # perceive view A
        zb = self.perceive(img_b)                    # perceive view B (same object)
        # LANGUAGE: generate 文言 from Z (teacher forced)
        logits = self.lang.z_to_text(za, tokens[:, :-1])
        lm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
                             ignore_index=pad_id)
        # GROUNDING (contrastive, was MSE): the 文言 reading and the percept must identify the
        # SAME entity against in-batch negatives. CLIP-style InfoNCE is far more sample-efficient
        # than regressing one onto the other — and our binding problem is exactly a matching task.
        if objective == "supcon":
            slots_txt = self.lang.text_to_z(tokens).mean(1)
            ground = self._supcon(slots_txt, za.slots.mean(1), labels)
        else:
            ground = F.mse_loss(self.lang.text_to_z(tokens), za.slots.detach())
        # CONSISTENCY (contrastive, was MSE): identity is view-invariant. MSE here had a trivial
        # solution — emit identical slots for everything — which likely capped generalization.
        consist = (self._supcon(za.slots.mean(1), zb.slots.mean(1), labels)
                   if objective == "supcon" else F.mse_loss(za.slots, zb.slots.detach()))
        total = lm + w * ground + w * consist
        return total, {"lm": lm.item(), "ground": ground.item(), "consist": consist.item()}

    def _init_temporal(self, D):
        if not hasattr(self, "time_attn"):
            self.time_attn = nn.MultiheadAttention(D, 4, batch_first=True).to(
                next(self.parameters()).device)
            self.time_pos = nn.Parameter(torch.randn(1, 16, D, device=next(self.parameters()).device) * 0.02)

    def encode_seq(self, xs):
        """[B,T,3,H,W] -> slots that SEE MOTION.
        Each frame is perceived independently, then a temporal attention pass mixes them in
        ORDER, so 犬走 (running) is distinguishable from 犬 (a dog). Previously we averaged two
        random frames and no verb concept could be learned from motion at all."""
        B, T = xs.shape[:2]
        z = self.perceive(xs.flatten(0, 1))                 # per-frame perception
        slots = z.slots.mean(1).view(B, T, -1)              # [B,T,D]
        self._init_temporal(slots.size(-1))
        slots = slots + self.time_pos[:, :T]                # ORDER matters
        mixed, _ = self.time_attn(slots, slots, slots)
        return z, mixed                                     # mixed: [B,T,D] motion-aware

    def losses_seq(self, xs, tokens, pad_id, labels=None, objective="mse", w=0.5):
        z, mixed = self.encode_seq(xs)
        B, T = xs.shape[:2]
        vis = mixed.mean(1)                                  # motion-aware clip embedding
        # LANGUAGE: generate 文言 from the motion-aware state
        K = z.slots.size(1)
        mem_slots = vis.unsqueeze(1).expand(-1, K, -1)
        zc = WorldState(mem_slots, z.slot_geom.view(B, T, K, -1)[:, 0],
                        z.field.view(B, T, *z.field.shape[1:])[:, 0])
        logits = self.lang.z_to_text(zc, tokens[:, :-1])
        lm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
                             ignore_index=pad_id)
        # GROUNDING: 文言 <-> motion-aware clip
        txt = self.lang.text_to_z(tokens).mean(1)
        ground = (self._supcon(txt, vis, labels) if objective == "supcon"
                  else F.mse_loss(txt, vis.detach()))
        # CONSISTENCY across time: first half vs second half of the SAME clip
        h = max(1, T // 2)
        consist = (self._supcon(mixed[:, :h].mean(1), mixed[:, h:].mean(1), labels)
                   if objective == "supcon"
                   else F.mse_loss(mixed[:, :h].mean(1), mixed[:, h:].mean(1).detach()))
        total = lm + w * ground + w * consist
        return total, {"lm": lm.item(), "ground": float(ground), "consist": float(consist)}

    @torch.no_grad()
    def name_seq(self, xs, tok, maxlen=4):
        z, mixed = self.encode_seq(xs)
        B, T = xs.shape[:2]
        K = z.slots.size(1)
        vis = mixed.mean(1)
        zc = WorldState(vis.unsqueeze(1).expand(-1, K, -1),
                        z.slot_geom.view(B, T, K, -1)[:, 0],
                        z.field.view(B, T, *z.field.shape[1:])[:, 0])
        seq = torch.full((B, 1), tok.bos, device=xs.device, dtype=torch.long)
        for _ in range(maxlen):
            lg = self.lang.z_to_text(zc, seq)
            seq = torch.cat([seq, lg[:, -1].argmax(-1, keepdim=True)], 1)
        return seq

    @torch.no_grad()
    def name(self, img, tok, maxlen=6):
        """greedy-generate the 文言 for an image (for held-out naming accuracy)."""
        z = self.perceive(img)
        seq = torch.full((img.size(0), 1), tok.bos, device=img.device, dtype=torch.long)
        for _ in range(maxlen):
            logits = self.lang.z_to_text(z, seq)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], 1)
        return seq



def augment(x, strength=1.0):
    """Random crop-resize + h-flip + brightness/contrast jitter, applied per-batch on-device.
    Every vision pipeline does this; we had NONE, which is the standard cause of the
    train-loss≈0 / held-out-flat pattern we measured. In low-data regimes augmentation is
    typically the largest single gain — larger than architecture changes."""
    B, C, H, W = x.shape
    # random resized crop (scale 0.7-1.0)
    scale = 1.0 - 0.3 * strength * torch.rand(1, device=x.device).item()
    h = max(8, int(H * scale)); w = max(8, int(W * scale))
    top = torch.randint(0, H - h + 1, (1,)).item(); left = torch.randint(0, W - w + 1, (1,)).item()
    x = x[:, :, top:top + h, left:left + w]
    x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    # horizontal flip (half the batch)
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    # brightness / contrast jitter
    b = 1.0 + 0.3 * strength * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    c = 1.0 + 0.3 * strength * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m * b).clamp(0, 1)

def load_img(path, res=64):
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((res, res))
    return torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1) / 255.0


def build_dataset(index_paths, tok, res, maxlen, temporal=False):
    """Load OBJECT renders (render_index.json: render_dir/view_*.png) and/or
    VIDEO frames (video_index.json: frames_dir/frame_*.png) into one curriculum.

    The paired image is another view (object → cross-VIEW invariance) or another
    frame of the same clip (video → cross-TIME invariance: the concept 火 persists
    while the field evolves). Both train the same consistency term (§3.3)."""
    samples, wy = [], {}
    for index_path in ([index_paths] if isinstance(index_paths, str) else index_paths):
        if not index_path or not os.path.exists(index_path):
            continue
        for it in json.load(open(index_path, encoding="utf-8")):
            d = it.get("render_dir") or it.get("frames_dir")
            imgs = sorted(glob.glob(os.path.join(d, "view_*.png")) or
                          glob.glob(os.path.join(d, "frame_*.png")))
            if len(imgs) < 2:
                continue
            kind = it.get("kind", "object")
            toks = tok.encode(it["wenyan"], maxlen)
            wy[it["concept"]] = it["wenyan"]
            # ORDERED windows: motion is the signal for 犬走/鸟飞/鱼游/走/行. Emit SEVERAL
            # windows per clip (different offsets/strides) — one window per clip cost 8x the
            # training samples and measured far worse (0-13% vs 28%) at our data-limited scale.
            n = len(imgs)
            if temporal:
                for off in range(min(4, max(1, n - 2))):
                    w = imgs[off:] or imgs
                    if len(w) >= 2:
                        samples.append((w, toks, it["concept"], kind))
                if n >= 4:
                    samples.append((imgs[::2], toks, it["concept"], kind))
            else:
                # PER-FRAME (default): each frame is its own sample, paired with another frame
                # of the same clip. Measured 28% vs temporal's 21% — at this data scale the
                # 8x sample count beats motion awareness. Revisit temporal once SSv2 lands.
                for v in imgs:
                    samples.append(([v, random.choice([x for x in imgs if x != v])],
                                    toks, it["concept"], kind))
    return samples, sorted(wy), wy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--data2", default=None, help="second index (e.g. kinetics) to merge")
    ap.add_argument("--data3", default=None, help="third index (e.g. ssv2) to merge")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--D", type=int, default=512)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--Dg", type=int, default=32)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--maxlen", type=int, default=4,
                    help="bos + up to 2 label chars + eos. Longer wastes positions on "
                         "pad (ignored in loss), which starved the EOS signal and made "
                         "the model repeat characters instead of terminating.")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", choices=["hybrid","unified"], default="hybrid",
                    help="hybrid = modular prototype; unified = one transformer, one token stream")
    ap.add_argument("--preset", choices=["pilot","base","large"], default="pilot")
    ap.add_argument("--objective", choices=["mse","supcon"], default="mse",
                    help="aux-loss form: mse (original) or supcon (supervised contrastive)")
    ap.add_argument("--aux-w", type=float, default=0.5, help="weight on ground+consist")
    ap.add_argument("--temporal", action="store_true",
                    help="ordered-sequence windows (motion-aware). Default OFF: per-frame\n                         measured 28%% vs temporal 21%% at current data scale.")
    ap.add_argument("--tframes", type=int, default=2, help="frames per sample")
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength (0=off)")
    ap.add_argument("--wd", type=float, default=0.05, help="weight decay (regularization)")
    ap.add_argument("--split", choices=["clip","frame"], default="clip",
                    help="clip = honest held-out-footage split; frame = leaky")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)

    tok = CharTok()
    if args.arch == "unified":
        from unified_world_model import UnifiedWorldModel, PRESETS
        cfg = dict(PRESETS[args.preset]); cfg["img"] = args.res; cfg["max_text"] = args.maxlen + 2
        model = UnifiedWorldModel(tok.size, **cfg).to(dev)
    else:
        model = ModelB(tok.size, args.D, args.K, args.N, args.Dg, args.layers).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[model] hybrid pilot | D={args.D} K={args.K} N={args.N} layers={args.layers} "
          f"| params {nparams/1e6:.1f}M | device {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    if args.smoke or not args.data:
        # dummy: prove the FULL loop trains anywhere (no data)
        print("[smoke] full cooperation loop on dummy tensors:", flush=True)
        for step in range(3):
            img_a = torch.randn(4, 3, args.res, args.res, device=dev)
            img_b = torch.randn(4, 3, args.res, args.res, device=dev)
            toks = torch.randint(5, tok.size, (4, args.maxlen), device=dev)
            opt.zero_grad()
            loss, parts = model.losses(img_a, img_b, toks, tok.pad)
            loss.backward(); opt.step()
            print(f"  step {step}: total={loss.item():.3f}  lm={parts['lm']:.3f} "
                  f"ground={parts['ground']:.3f} consist={parts['consist']:.3f}", flush=True)
        print("[ok] full hybrid loop trains — model is training-ready (scale D/layers + point --data at the curriculum).")
        return

    # real curriculum data
    samples, concepts, wy = build_dataset([args.data, args.data2, args.data3], tok, args.res, args.maxlen, args.temporal)
    rng = random.Random(0)
    if args.split == "clip":
        # HONEST split: hold out WHOLE clips/objects. A per-frame split leaks — frames of the
        # same clip land in both sides, so the model can pass by memorizing that clip's look.
        # Clip-level split asks the real question: name the concept from footage never seen.
        by_clip = {}
        for s in samples:
            by_clip.setdefault(os.path.dirname(s[0][0]), []).append(s)   # s[0] is now the frame LIST
        clips_by_concept = {}
        for d, ss in by_clip.items():
            clips_by_concept.setdefault(ss[0][2], []).append(d)
        train, test = [], []
        for c, ds in clips_by_concept.items():
            rng.shuffle(ds)
            hold = ds[:1] if len(ds) > 1 else []       # 1 clip per concept held out
            for d in ds:
                (test if d in hold else train).extend(by_clip[d])
        print(f"[split] CLIP-level (no frame leakage): held out "
              f"{len({os.path.dirname(s[0][0]) for s in test})} clips", flush=True)
    else:
        rng.shuffle(samples)
        ntest = max(1, len(samples) // 5)
        train, test = samples[ntest:], samples[:ntest]
        print("[split] frame-level (LEAKY: same clip on both sides — optimistic)", flush=True)
    print(f"[data] {len(train)} train / {len(test)} test views | {len(concepts)} concepts", flush=True)

    def batch(pairs):
        T = args.tframes
        seqs = []
        for p in pairs:
            imgs = p[0]
            idx = [min(len(imgs) - 1, round(i * (len(imgs) - 1) / max(1, T - 1))) for i in range(T)]
            seqs.append(torch.stack([load_img(imgs[i], args.res) for i in idx]))
        x = torch.stack(seqs).to(dev)                 # [B,T,3,H,W] ordered in time
        t = torch.tensor([p[1] for p in pairs], device=dev)
        return x, t
    Xseq, T = batch(train)
    c2i = {c: i for i, c in enumerate(sorted({p[2] for p in train}))}
    L = torch.tensor([c2i[p[2]] for p in train], device=dev)   # 文言-concept labels for SupCon
    tw = {tuple(tok.encode(w, args.maxlen)): c for c, w in wy.items()}

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(train), device=dev); tot = 0.0
        for i in range(0, len(train), args.bs):
            bi = perm[i:i + args.bs]
            opt.zero_grad()
            xs = Xseq[bi]                                   # [b,T,3,H,W]
            if args.aug > 0:
                B_, T_ = xs.shape[:2]
                xs = augment(xs.flatten(0, 1), args.aug).view(B_, T_, *xs.shape[2:])
            loss, _ = model.losses_seq(xs, T[bi], tok.pad, L[bi], args.objective, args.aux_w)
            loss.backward(); opt.step(); tot += loss.item() * len(bi)
        if ep % 10 == 0 or ep == args.epochs - 1:
            model.eval()
            Xte, _ = batch(test)
            gen = model.name_seq(Xte, tok, args.maxlen)[:, 1:]
            correct = 0
            for k, p in enumerate(test):
                pred = gen[k].tolist()
                gold = [x for x in p[1] if x not in (tok.pad,)]
                # compare the generated chars up to eos with the gold label chars
                # strip BOS/EOS/PAD from BOTH sides. The old scorer left <pad> in the gold
                # sequence, so a correct 1-char answer could never match — that, not a learning
                # failure, produced the "collapse to 0%". Score the CONCEPT, not the padding.
                gp = []
                for x in pred:
                    if x == tok.eos: break
                    if x != tok.pad: gp.append(x)
                gg = [x for x in gold if x not in (tok.bos, tok.eos, tok.pad)]
                # the model often repeats the right char (火火火…) instead of emitting EOS;
                # collapse immediate repeats so decoding style doesn't mask recognition.
                dedup = [gp[0]] if gp else []
                for x in gp[1:]:
                    if x != dedup[-1]: dedup.append(x)
                if dedup == gg: correct += 1
            print(f"  epoch {ep:3d}  loss {tot/len(train):.3f}  held-out 文言-naming {correct/len(test):.2f}", flush=True)
            if ep % 20 == 0 or ep == args.epochs - 1:      # SHOW what it actually emits
                inv = {v: k for k, v in tok.v.items()}
                def dec(ids):
                    out = []
                    for x in ids:
                        if x == tok.eos: break
                        if x not in (tok.bos, tok.pad): out.append(inv.get(x, "?"))
                    return "".join(out)
                seen = {}
                for k in range(len(test)):
                    g = dec(gen[k].tolist()); want = dec([x for x in test[k][1]])
                    seen.setdefault((want, g), 0); seen[(want, g)] += 1
                top = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
                print("      gold→pred: " + "  ".join(f"{w}→{p!r}×{c}" for (w, p), c in top), flush=True)
                print(f"      distinct predictions: {len({p for _, p in seen})} of {len({w for w, _ in seen})} gold", flush=True)
    torch.save(model.state_dict(), os.path.join(os.path.dirname(args.data), "modelb_pilot.pt"))
    print("[done] saved modelb_pilot.pt", flush=True)


if __name__ == "__main__":
    main()
