#!/usr/bin/env python3
"""
eval_discrete.py — one evaluation for the discrete model, with a control on every number.

WHY EVERY METRIC CARRIES A BASELINE. This project's repeated failure has been metrics without
controls. `pred/true` cosine of 0.97 looked excellent until a cross-clip control showed it was
+0.003 above chance. `action_gain` sat at exactly 0.0000 because BOTH branches were at the same
floor. `pgrep -f eval_ab` matched its own watcher. A number with nothing to compare against cannot
be wrong, which is the same as saying it cannot be informative.

WHY EMBEDDING DISTANCE SITS BESIDE EXACT MATCH. Phase 0.2: two frames 0.77 s apart share ~0% of
exact codes (within-pair 99.8% differ vs cross-clip 100.0%) yet are clearly close in codebook
embedding space (scene cosine 0.944 vs 0.858). Discrete cross-entropy gives NO partial credit, so a
model predicting a NEARBY code scores exactly as badly as one predicting noise. Reporting only
exact-match would make "learning but imprecise" indistinguishable from "not learning at all" —
and that is precisely the confusion that produced three wrong conclusions earlier.
"""
import json, math, os
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def token_kinds(ids, meta):
    """Boolean masks per token type so perplexity can be split rather than averaged into mush."""
    ctrl = meta["control"]
    lo, hi = 8877, 8877 + 16384
    vis = (ids >= lo) & (ids < hi)
    ctl = torch.zeros_like(vis)
    for v in ctrl.values():
        ctl |= (ids == v)
    pad = ids == meta["pad"]
    txt = ~(vis | ctl | pad)
    return {"visual": vis, "text": txt, "control": ctl}


@torch.no_grad()
def evaluate(model, data, meta, dev, batches=8, bs=8, codebook=None, seed=0):
    """data: (N,T) int array of held-out sequences."""
    model.eval()
    rng = np.random.default_rng(seed)
    PAD = meta["pad"]
    agg = {k: [0.0, 0] for k in ("visual", "text", "control", "all")}
    acc_exact, acc_copy, acc_chance, n_pred = 0, 0, 0, 0
    emb_pred, emb_copy, emb_chance, n_emb = 0.0, 0.0, 0.0, 0

    for _ in range(batches):
        idx = rng.choice(len(data), size=min(bs, len(data)), replace=False)
        ids = torch.tensor(data[idx], dtype=torch.long, device=dev)
        logits = model(ids[:, :-1])
        tgt = ids[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                             reduction="none").view(tgt.shape)
        keep = (tgt != PAD)
        kinds = token_kinds(tgt, meta)
        for k, m in kinds.items():
            mm = m & keep
            if mm.any():
                agg[k][0] += ce[mm].sum().item(); agg[k][1] += int(mm.sum())
        agg["all"][0] += ce[keep].sum().item(); agg["all"][1] += int(keep.sum())

        # --- next-token accuracy on VISUAL tokens, against two controls ---
        vis = kinds["visual"] & keep
        if vis.any():
            pred = logits.argmax(-1)
            acc_exact += int((pred[vis] == tgt[vis]).sum()); n_pred += int(vis.sum())
            # control 1: COPY — predict the token 256 positions back (same spatial cell, prev frame)
            shifted = torch.roll(tgt, shifts=256, dims=1)
            acc_copy += int((shifted[vis] == tgt[vis]).sum())
            # control 2: CHANCE — a different clip's token at the same position
            other = torch.roll(tgt, shifts=1, dims=0)
            acc_chance += int((other[vis] == tgt[vis]).sum())

            if codebook is not None:
                def emb(t):
                    return codebook[(t - 8877).clamp(0, codebook.shape[0] - 1)]
                p, g = emb(pred[vis]), emb(tgt[vis])
                emb_pred += float(F.cosine_similarity(p, g, dim=-1).sum())
                emb_copy += float(F.cosine_similarity(emb(shifted[vis]), g, dim=-1).sum())
                emb_chance += float(F.cosine_similarity(emb(other[vis]), g, dim=-1).sum())
                n_emb += int(vis.sum())

    out = {f"ppl_{k}": math.exp(v[0] / max(1, v[1])) for k, v in agg.items() if v[1]}
    if n_pred:
        out.update(acc_visual=acc_exact / n_pred, acc_copy_baseline=acc_copy / n_pred,
                   acc_chance_baseline=acc_chance / n_pred,
                   acc_above_copy=(acc_exact - acc_copy) / n_pred,
                   acc_above_chance=(acc_exact - acc_chance) / n_pred)
    if n_emb:
        out.update(emb_pred=emb_pred / n_emb, emb_copy=emb_copy / n_emb,
                   emb_chance=emb_chance / n_emb,
                   emb_above_copy=(emb_pred - emb_copy) / n_emb,
                   emb_above_chance=(emb_pred - emb_chance) / n_emb)
    model.train()
    return out


def fmt(m):
    s = [f"ppl all {m['ppl_all']:8.2f} | visual {m.get('ppl_visual',0):8.2f} "
         f"| text {m.get('ppl_text',0):7.2f}"]
    if "acc_visual" in m:
        s.append(f"  acc {m['acc_visual']:.4f} (copy {m['acc_copy_baseline']:.4f}, "
                 f"chance {m['acc_chance_baseline']:.4f}) -> ABOVE_COPY {m['acc_above_copy']:+.4f}")
    if "emb_pred" in m:
        s.append(f"  emb {m['emb_pred']:.4f} (copy {m['emb_copy']:.4f}, "
                 f"chance {m['emb_chance']:.4f}) -> ABOVE_COPY {m['emb_above_copy']:+.4f}")
    return "\n".join(s)
