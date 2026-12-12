#!/usr/bin/env python3
"""
train_discrete.py — training for the discrete (Emu3 + KDA) model.

Carries forward every recipe fix already paid for on this project, because each one was bought with
a wrong conclusion:
  · muP width-scaled LR      — one LR for all sizes made a 22M model look worse than a 10M model and
                               produced a flat scaling slope that was purely an artifact
  · CLIP-LEVEL split         — a frame-level split once produced a fake 100% accuracy
  · multi-batch eval         — a single batch has noise the size of the differences being resolved
  · shuffled-label control   — a run on shuffled labels MUST fail to learn, or the split leaks

  python3 train_discrete.py --preset xs --steps 400
"""
import argparse, json, math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from discrete_world_model import DiscreteWorldModel, PRESETS   # noqa
from eval_discrete import evaluate, fmt                        # noqa


def cosine_lr(step, total, base, warmup):
    if step < warmup:
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=os.path.join(HERE, "..", "data", "seq"))
    ap.add_argument("--preset", default="xs")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=0, help="truncate sequences (0 = full)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-control", action="store_true",
                    help="destroy the image/text pairing; this run MUST NOT learn")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    meta = json.load(open(os.path.join(args.seq, "meta.json"), encoding="utf-8"))
    arr = np.load(os.path.join(args.seq, "sequences.npy"))
    if args.max_len:
        arr = arr[:, :args.max_len]

    # CLIP-LEVEL split: each row IS one clip, so a row-wise split cannot leak frames across sides.
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(arr))
    n_te = max(64, int(0.1 * len(arr)))
    te, tr = arr[perm[:n_te]], arr[perm[n_te:]]

    if args.shuffle_control:
        # keep each row's visual span, but paste a DIFFERENT row's trailing text on it
        cut = arr.shape[1] - 16
        sh = rng.permutation(len(tr))
        tr = tr.copy(); tr[:, cut:] = tr[sh][:, cut:]

    # muP: scale LR by base_width / width so sizes are compared at their own optimum
    base_lr = args.lr * (96.0 / PRESETS[args.preset]["dim"])
    model = DiscreteWorldModel(meta["total_vocab"], **PRESETS[args.preset],
                               max_len=arr.shape[1] + 2, vis_lo=8877,
                               vis_hi=8877 + 16384).to(dev)
    print(f"[data] {len(tr)} train / {len(te)} held-out clips | len {arr.shape[1]} | device {dev}")
    print(f"[model] {args.preset}: {model.n_params()/1e6:.2f}M non-emb, "
          f"{model.n_params(False)/1e6:.2f}M total | lr {base_lr:.2e}"
          f"{'  [SHUFFLE CONTROL]' if args.shuffle_control else ''}", flush=True)

    # LOAD THE CODEBOOK for embedding-space scoring. Exact-match accuracy on visual codes is
    # near-zero BY CONSTRUCTION (Phase 0.2: frames 0.77 s apart share ~0% of exact codes), so
    # without this the world model is unreadable — "learning but imprecise" and "not learning"
    # produce the same 0.0000. The first seed run shipped without it, which made its visual
    # numbers uninterpretable.
    codebook = None
    try:
        from transformers import AutoModel
        vt = AutoModel.from_pretrained("BAAI/Emu3-VisionTokenizer", trust_remote_code=True)
        codebook = vt.quantize.embedding.weight.detach().to(dev)
        del vt
        print(f"[codebook] loaded {tuple(codebook.shape)} for embedding-space scoring", flush=True)
    except Exception as e:
        print(f"[codebook] unavailable ({type(e).__name__}) — embedding metrics will be skipped",
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.05, betas=(0.9, 0.95))
    prng = np.random.default_rng(args.seed)
    hist = []
    for step in range(1, args.steps + 1):
        lr = cosine_lr(step, args.steps, base_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            idx = prng.choice(len(tr), size=args.bs, replace=False)
            ids = torch.tensor(tr[idx], dtype=torch.long, device=dev)
            loss, parts = model.loss(ids, meta["pad"])
            (loss / args.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, te, meta, dev, batches=args.eval_batches, bs=args.bs,
                         codebook=codebook)
            hist.append({"step": step, "train": float(loss), **m})
            print(f"  [{args.preset}] step {step:5d} lr {lr:.2e} train {float(loss):7.3f} "
                  f"|g| {float(gn):5.2f}\n        {fmt(m)}", flush=True)
    json.dump(hist, open(os.path.join(HERE, f"hist_discrete_{args.preset}_{args.seed}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
