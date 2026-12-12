#!/usr/bin/env python3
"""
train_realdata.py — train the hybrid perception on REAL multi-view concept renders,
and measure whether it grounds each percept in its 文言 concept.

Headline validation: hold out views per object; can the model NAME the held-out view's
concept (percept -> slots -> 文言 label)? Auxiliary: cross-view slot consistency (the
object identity a slot carries should be view-invariant — the field carries the viewpoint).

  python3 train_realdata.py --epochs 40
Reads /workspace/modelb/data/render_index.json ; prints held-out naming accuracy + confusions.
"""
import argparse, glob, json, os, random, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/workspace/modelb/model")
from hybrid_world_model import PerceptionEncoder  # noqa

DATA = "/workspace/modelb/data"


def load_img(path, res=64):
    im = Image.open(path).convert("RGB").resize((res, res))
    return torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1) / 255.0


class NamingModel(nn.Module):
    """Perceive -> hybrid Z -> name the concept from the object-slots."""
    def __init__(self, n_cls, D=64, K=6, N=32, Dg=27):
        super().__init__()
        self.enc = PerceptionEncoder(D, K, N, Dg)
        self.name_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, n_cls))

    def forward(self, img):
        z = self.enc(img)
        pooled = z.slots.mean(1)            # object identity, pooled over slots
        return self.name_head(pooled), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    idx = json.load(open(os.path.join(DATA, "render_index.json"), encoding="utf-8"))
    concepts = sorted(set(it["concept"] for it in idx))
    c2i = {c: i for i, c in enumerate(concepts)}
    wy = {it["concept"]: it["wenyan"] for it in idx}
    print(f"[data] {len(idx)} objects, {len(concepts)} concepts: "
          + " ".join(f"{c}({wy[c]})" for c in concepts), flush=True)

    # per-OBJECT view split (held-out views are novel viewpoints of a *seen* object)
    train, test = [], []
    for it in idx:
        views = sorted(glob.glob(os.path.join(it["render_dir"], "view_*.png")))
        rng = random.Random(int(it["uid"][:6], 16))
        rng.shuffle(views)
        ntest = max(1, len(views) // 4)
        for v in views[ntest:]:
            train.append((v, c2i[it["concept"]]))
        for v in views[:ntest]:
            test.append((v, c2i[it["concept"]]))
    print(f"[split] train views {len(train)} | test views {len(test)}", flush=True)

    def load_batch(pairs):
        imgs = torch.stack([load_img(p, args.res) for p, _ in pairs]).to(dev)
        lab = torch.tensor([l for _, l in pairs], device=dev)
        return imgs, lab

    Xtr, Ytr = load_batch(train)
    Xte, Yte = load_batch(test)

    model = NamingModel(len(concepts)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = len(train)
    print(f"[model] params {sum(p.numel() for p in model.parameters())/1e6:.2f}M | device {dev}", flush=True)

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, args.bs):
            bi = perm[i:i + args.bs]
            logits, _ = model(Xtr[bi])
            loss = F.cross_entropy(logits, Ytr[bi])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(bi)
        if ep % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                tr_acc = (model(Xtr)[0].argmax(1) == Ytr).float().mean().item()
                te_acc = (model(Xte)[0].argmax(1) == Yte).float().mean().item()
            print(f"  epoch {ep:3d}  loss {tot/n:.3f}  train_acc {tr_acc:.2f}  HELD-OUT_acc {te_acc:.2f}", flush=True)

    # final confusion on held-out novel views
    model.eval()
    with torch.no_grad():
        pred = model(Xte)[0].argmax(1).cpu().numpy()
    gold = Yte.cpu().numpy()
    acc = float((pred == gold).mean())
    print(f"\n[RESULT] held-out novel-view naming accuracy: {acc*100:.1f}%  "
          f"(chance {100/len(concepts):.1f}%)", flush=True)
    conf = {}
    for g, p in zip(gold, pred):
        if g != p:
            conf.setdefault(concepts[g], []).append(concepts[p])
    if conf:
        print("[confusions] " + " | ".join(f"{wy[k]}→{[wy[x] for x in v]}" for k, v in conf.items()), flush=True)
    else:
        print("[confusions] none — every held-out view named correctly", flush=True)
    torch.save(model.state_dict(), os.path.join(DATA, "naming_model.pt"))
    print("[done] saved naming_model.pt", flush=True)


if __name__ == "__main__":
    main()
