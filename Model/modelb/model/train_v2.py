#!/usr/bin/env python3
"""
train_v2.py — Model B v2 training with a production-grade recipe.

The architecture was the easy part; these recipe details are what separate a run that trains
stably from one that diverges, and we had NONE of them:

  · LR WARMUP + COSINE DECAY — a constant LR on a fresh transformer either diverges early
    (too high) or wastes the run (too low). Warmup lets the model settle before the real LR.
  · GRADIENT CLIPPING — one bad batch can blow up the residual stream permanently.
  · MIXED PRECISION (bf16 on CUDA) — ~2x throughput, and bf16 needs no loss scaling.
  · GRADIENT ACCUMULATION — decouples the effective batch (what optimization sees) from what
    fits in memory. Frontier runs use enormous effective batches; we were using 64 samples.
  · EMA TARGET ENCODER — JEPA-style latent prediction against a *moving-average* copy of the
    model. Predicting your own live output invites representational collapse.
  · HELD-OUT LOSS, not accuracy — accuracy saturates and hides progress; loss keeps resolving.

  python3 train_v2.py --data ... --preset m --steps 4000
  python3 train_v2.py --scaling-test          # s/m/l ladder → is the ceiling unlimited?
"""
import argparse, copy, glob, json, math, os, random, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predictive_world_model import PredictiveWorldModel, PRESETS   # noqa
from world_eval import world_metrics, format_world   # noqa

VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")


class Tok:
    def __init__(self):
        self.v = json.load(open(VOCAB, encoding="utf-8"))
        self.bos, self.eos, self.pad = self.v["<bos>"], self.v["<eos>"], self.v["<pad>"]
        self.size = len(self.v)

    def encode(self, s, n=4):
        ids = [self.bos] + [self.v.get(c, self.v["<unk>"]) for c in s] + [self.eos]
        return (ids + [self.pad] * n)[:n]


def load_clips(paths, tok, maxlen=4):
    clips = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        root = os.path.dirname(os.path.abspath(p))
        items = json.load(open(p, encoding="utf-8"))
        before = len(clips)
        for it in items:
            # Two index shapes exist. Video/Kinetics/SSv2 write a frames_dir of frame_*.png;
            # EPIC writes an explicit `frames` list of jpgs (its frames come from ranged seeks
            # into a remote video, not from decoding a whole clip). Support BOTH — the first
            # version of this loader silently skipped every EPIC entry, which is exactly the
            # kind of quiet zero-yield the data plan says must fail loudly instead.
            if it.get("frames"):
                imgs = [f if os.path.isabs(f) else os.path.join(root, f) for f in it["frames"]]
                imgs = [f for f in imgs if os.path.exists(f)]
            else:
                d = it.get("frames_dir") or it.get("render_dir")
                imgs = sorted(glob.glob(os.path.join(d, "frame_*.png")) or
                              glob.glob(os.path.join(d, "view_*.png"))) if d else []
            if len(imgs) >= 2:
                # LAYER 1: sample a short canon-style phrase instead of the bare concept when
                # available. Single-character labels made next-token prediction one decision, so
                # the objective could not distinguish model sizes (measured: token loss identical
                # across a 6x parameter range). Phrases give the language head real sequence
                # structure — and are the natural next step of the curriculum, not a hack.
                clips.append({"imgs": imgs, "tok": tok.encode(it["wenyan"], maxlen),
                              "wy": it["wenyan"], "dir": it.get("frames_dir") or imgs[0],
                              "phrases": it.get("phrases", []),
                              # ACTION LABELS ARE NOT EPIC-ONLY. Only the EPIC index writes an
                              # explicit `action_wy`, but kinetics/ssv2 (and video's motion subset)
                              # are `kind: motion`, where the 文言 CONCEPT *is* the action — 推, 取,
                              # 置 are verbs. Reading only `action_wy` supervised 25% of clips when
                              # 90% carry a usable label; tokenize_corpus.py already did this, the
                              # trainer's loader did not.
                              "action_wy": it.get("action_wy") or
                                           (it["wenyan"] if it.get("kind") == "motion" else None),
                              "supervised_action": bool(it.get("supervised_action"))})
        if len(clips) == before:
            raise SystemExit(f"[fatal] {p} yielded 0 usable clips out of {len(items)} entries "
                             f"— index schema or frame paths are wrong. Refusing to train on a "
                             f"silently-empty source.")
        print(f"[load] {p}: {len(clips)-before} clips", flush=True)
    return clips


def img_t(path, res=64):
    im = Image.open(path).convert("RGB").resize((res, res))
    return torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1) / 255.


def make_batch(clips, bs, res, dev, rng, layer1=False, tokz=None, plen=10, act_vocab=None):
    picks = [rng.choice(clips) for _ in range(bs)]
    a, b, t, acts = [], [], [], []
    for c in picks:
        # TEMPORAL GAP. Adjacent frames differ by ~2%, so "predict the next frame" is trivial:
        # the model drives error to ~0, claims maximum precision, and the latent collapses (we
        # measured exactly that — precision pinned at 403, action term dead). Predicting FURTHER
        # ahead makes the task genuinely uncertain, which is what forces a real world model and
        # gives the inferred action something to explain.
        n = len(c["imgs"])
        i = rng.randrange(max(1, n - 1))
        gap = rng.randint(min(2, n - 1 - i) or 1, max(1, n - 1 - i)) if n - 1 - i > 0 else 1
        j = min(n - 1, i + gap)
        a.append(img_t(c["imgs"][i], res))
        b.append(img_t(c["imgs"][j], res))
        if layer1:
            # RAGGED-LENGTH TRAP. `c["tok"]` was encoded at maxlen (4); layer1 phrases encode at
            # plen (10). The old code fell back to c["tok"] whenever a clip had no phrases, so a
            # batch mixing phrase-bearing and phrase-less clips produced rows of length 10 and 4
            # and torch.tensor() raised. That only surfaced when EPIC — which carries no phrases —
            # entered the mix. In layer1 mode ALWAYS encode at plen, phrase or bare concept.
            txt = rng.choice(c["phrases"]) if c.get("phrases") else c["wy"]
            t.append(tokz.encode(txt, plen))
        else:
            t.append(c["tok"])
        if act_vocab is not None:
            # index 0 is reserved for "no labelled action" (field/object clips)
            acts.append(act_vocab.get(c.get("action_wy"), 0))
    out = (torch.stack(a).to(dev), torch.stack(b).to(dev), torch.tensor(t, device=dev))
    return out + (torch.tensor(acts, device=dev),) if act_vocab is not None else out


def cosine_lr(step, total, base, warmup):
    if step < warmup:
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def build_act_vocab(clips):
    """文言 action verb -> index. 0 is reserved for clips with no labelled action, so the
    embedding always has a valid slot and unlabelled clips are not silently mapped onto a real
    action."""
    acts = sorted({c["action_wy"] for c in clips if c.get("action_wy")})
    return {a: i + 1 for i, a in enumerate(acts)}


def run(clips_tr, clips_te, tok, preset, steps, dev, args):
    # LR must be scaled with width or the comparison across sizes is not a capacity comparison.
    base_lr = args.lr * (256.0 / PRESETS[preset]["dim"]) if getattr(args, "mup", False) else args.lr
    # tok is used inside make_batch via args.layer1
    n_act = 8
    if getattr(args, "sup_action", False):
        n_act = len({c["action_wy"] for c in clips_tr if c.get("action_wy")}) + 1
    model = PredictiveWorldModel(tok.size, **PRESETS[preset], img=args.res,
                                 max_text=max(args.maxlen, args.plen) + 2, ponder=args.ponder,
                                 n_act=n_act,
                                 slot_compete=(args.slot_compete_mode if args.slot_compete
                                               else False),
                                 slot_rand=args.slot_rand,
                                 slot_update=args.slot_update).to(dev)
    ema = copy.deepcopy(model).eval()               # EMA target encoder (anti-collapse)
    for p in ema.parameters():
        p.requires_grad_(False)
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05,
                            betas=(0.9, 0.95))      # 0.95 beta2 is the LM-standard
    rng = random.Random(0)
    av = build_act_vocab(clips_tr) if getattr(args, "sup_action", False) else None
    if av:
        if len(av) + 1 > model.n_act:
            raise SystemExit(f"[fatal] {len(av)+1} action classes but act_embed has {model.n_act}")
        lab = sum(1 for c in clips_tr if c.get("action_wy"))
        print(f"[action] supervised: {len(av)} classes, {lab}/{len(clips_tr)} clips labelled "
              f"({lab/len(clips_tr):.0%})", flush=True)
    amp = (dev == "cuda")
    hist = []
    for step in range(1, steps + 1):
        lr = cosine_lr(step, steps, base_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):                 # effective batch = bs * accum
            bt = make_batch(clips_tr, args.bs, args.res, dev, rng, args.layer1, tok, args.plen, av)
            a, b, t = bt[0], bt[1], bt[2]
            aid = bt[3] if av else None
            with torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.enable_grad():
                loss, parts = model.losses(a, b, t, tok.pad, target_encoder=ema,
                                           use_action=args.use_action, lat_w=args.lat_w,
                                           action_ids=aid, slot_action=args.slot_action,
                                           slot_pred_w=args.slot_pred_w)
            (loss / args.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)  # clipping
        opt.step()
        with torch.no_grad():                       # EMA update
            m = args.ema
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(m).add_(pm.detach(), alpha=1 - m)
        if step % args.eval_every == 0 or step == steps:
            model.eval()
            # AVERAGE OVER SEVERAL BATCHES. A single 64-clip batch has sampling noise of roughly
            # the same size as the differences we are trying to resolve (~0.05 nats between model
            # sizes), which is how a scaling test ends up reading pure noise as a slope.
            with torch.no_grad():
                accum, nb = {}, args.eval_batches
                for _ in range(nb):
                    bt = make_batch(clips_te, min(64, len(clips_te)), args.res, dev, rng,
                                    args.layer1, tok, args.plen, av)
                    a, b, t = bt[0], bt[1], bt[2]
                    vl, vp = model.losses(a, b, t, tok.pad, target_encoder=ema,
                                          use_action=args.use_action, lat_w=args.lat_w,
                                          action_ids=bt[3] if av else None,
                                          slot_action=args.slot_action,
                                          slot_pred_w=args.slot_pred_w)
                    accum["held_out"] = accum.get("held_out", 0.0) + float(vl) / nb
                    for k, v in vp.items():
                        accum[k] = accum.get(k, 0.0) + float(v) / nb
            model.train()
            vl, vp = accum["held_out"], {k: v for k, v in accum.items() if k != "held_out"}
            # STATE-level metrics, reported alongside the token metric. Token loss stays the
            # headline; these say WHY it moved — and whether the world model predicts change at all
            # rather than copying the present.
            wm = world_metrics(model, clips_te, make_batch, tok, args, dev, rng, ema)
            hist.append({"step": step, "train": float(loss), "held_out": vl, **vp, **wm})
            print(f"  [{preset}] step {step:5d} lr {lr:.2e} train {float(loss):7.3f} "
                  f"held-out {float(vl):7.3f}  tok {vp['lm']:.3f} lat {vp['latent']:+.3f} "
                  f"act {vp['action']:+.3f} gain {vp['action_gain']:+.4f} "
                  f"prec {vp['mean_precision']:.2f} "
                  f"|g| {float(gn):.2f}", flush=True)
            print(f"        world: {format_world(wm)}", flush=True)
    return n, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--preset", default="m")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=1.0,
                    help="grad-norm clip. NOT innocuous across model sizes: at 1.0 the 22M model "
                         "exceeded it on 100%% of steps (mean |g| 11.7) while the 10M model did so "
                         "half the time (mean 1.35), so the two sizes were optimised under "
                         "different effective regimes and the scaling result was uninterpretable.")
    ap.add_argument("--mup", action="store_true",
                    help="scale LR by (base_width/width), the standard maximal-update heuristic. "
                         "Without it every size shares one LR, which systematically favours "
                         "whichever size that LR happens to suit.")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--maxlen", type=int, default=4)
    ap.add_argument("--layer1", action="store_true", help="train on 文言 PHRASES, not bare concepts")
    ap.add_argument("--plen", type=int, default=10, help="token budget for a phrase")
    ap.add_argument("--ponder", type=int, default=0)
    ap.add_argument("--lat-w", type=float, default=1.0,
                    help="weight on the auxiliary latent loss; 0 = task-only (TIWM-style)")
    ap.add_argument("--slot-pred-w", type=float, default=0.0,
                    help="weight on per-slot future prediction — the JEPA-compatible substitute "
                         "for Slot Attention's per-slot decoder, which is what actually binds")
    ap.add_argument("--slot-update", default="gru", choices=["gru", "delta"],
                    help="'delta' = KDA-style channel-wise gated error correction on the slot "
                         "state; 'gru' = the generic gated update it replaces")
    ap.add_argument("--slot-rand", action="store_true",
                    help="sample slots from a learned Gaussian per input (Locatello et al.) — "
                         "without this, identical slots get identical gradients and never bind")
    ap.add_argument("--slot-compete-mode", default="patches", choices=["slots", "patches"],
                    help="ablation: 'slots' = competition; 'patches' = same block, ordinary "
                         "cross-attention. Same parameters either way.")
    ap.add_argument("--slot-compete", action="store_true",
                    help="Slot-Attention competition so slots bind to distinct objects. Measured "
                         "slot_sim 0.98 without it — degenerate, which blocks slot-level actions.")
    ap.add_argument("--slot-action", action="store_true",
                    help="condition the forward model PER SLOT instead of on the global state — "
                         "an action acts on one object, not on the whole scene")
    ap.add_argument("--sup-action", action="store_true",
                    help="condition the forward model on the GROUND-TRUTH action label. The "
                         "action_gain=0.0000 result was measured with actions INFERRED from passive "
                         "video; 12,338 of 13,704 clips carry a real label, so this is the test "
                         "that was never run.")
    ap.add_argument("--use-action", action="store_true",
                    help="enable the latent-action term (measured gain 0.0 so far; off by default)")
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=8,
                    help="average held-out loss over this many batches (1 batch is too noisy "
                         "to resolve between model sizes)")
    ap.add_argument("--scaling-test", action="store_true",
                    help="train s/m/l on identical data and fit the power law")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = Tok()
    clips = load_clips(args.data, tok, args.maxlen)
    rng = random.Random(0); rng.shuffle(clips)
    ntest = max(16, len(clips) // 10)
    te, tr = clips[:ntest], clips[ntest:]           # CLIP-level held-out (no frame leakage)
    print(f"[data] {len(tr)} train / {len(te)} held-out clips | "
          f"{len({c['wy'] for c in clips})} 文言 concepts | device {dev}", flush=True)

    if args.scaling_test:
        print("\n=== SCALING TEST: does loss follow a clean power law? ===")
        # COMPUTE-MATCHED budgets. Step-matching is unfair: the small model converges fastest,
        # so equal steps make big models look worse and fake a "bottleneck". Frontier scaling
        # studies match FLOPs (or train to convergence); we approximate by giving larger models
        # proportionally more steps.
        pts = []
        base_n = None
        for p in ["s", "m", "l"]:
            probe = PredictiveWorldModel(tok.size, **PRESETS[p], img=args.res,
                                         max_text=args.maxlen + 2)
            np_ = sum(q.numel() for q in probe.parameters()); del probe
            base_n = base_n or np_
            steps_p = int(args.steps * (np_ / base_n) ** 0.5)   # ~compute-matched
            print(f"  [{p}] {np_/1e6:.1f}M params -> {steps_p} steps (compute-matched)")
            n, h = run(tr, te, tok, p, steps_p, dev, args)
            # FIT ON TOKEN LOSS, NOT TOTAL. The total includes a precision-weighted (logvar) term
            # and is NEGATIVE, so log10(max(1e-6, loss)) clamped every point to -6 and produced a
            # perfect, meaningless N^(-0.000). Token loss is a real cross-entropy: always positive.
            # Take the BEST eval, not the last — the curve oscillates by ~0.09 late in training
            # (measured: step 5250 tok 0.820, step 6000 tok 0.910), so last-point is a coin flip.
            best = min(e["lm"] for e in h)
            pts.append((n, best))
            print(f"  -> {p}: {n/1e6:.1f}M params, best token loss {best:.4f} "
                  f"(last {h[-1]['lm']:.4f})\n")
        xs = np.log10([p[0] for p in pts]); ys = np.log10([p[1] for p in pts])
        alpha, c = np.polyfit(xs, ys, 1)
        resid = ys - (alpha * xs + c)
        print(f"[scaling] loss ~ N^({alpha:.3f})   fit residuals {np.abs(resid).max():.4f}")
        print("[read]  a clean negative slope with small residuals => the design SCALES;")
        print("        a flat or bending curve => a bottleneck to fix before spending compute.")
    else:
        n, h = run(tr, te, tok, args.preset, args.steps, dev, args)
        json.dump(h, open(os.path.join(HERE, f"hist_{args.preset}.json"), "w"), indent=1)
        print(f"[done] {n/1e6:.1f}M params; history -> hist_{args.preset}.json")


if __name__ == "__main__":
    main()
