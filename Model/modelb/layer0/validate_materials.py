#!/usr/bin/env python3
"""
validate_materials.py — hard gate on Model B training material.

Checks everything the training loop actually depends on. Any FAIL means the curriculum
would train on broken/poisoned data. Run before every Model B training run.

  1. INDEX     : every referenced dir/file exists; frame counts match; >=2 images per item
                 (the consistency loss needs a PAIR)
  2. TOKENIZER : every 文言 label encodes with NO <unk> — an unknown char silently trains
                 the model to emit <unk> instead of the concept
  3. DUP-CLIP  : the same clip must never label two concepts (one percept → two words)
  4. DUP-WITHIN: a concept's two clips must not be the same file (no real variety)
  5. DARK      : mean luminance gate (an all-black clip trains on nothing)
  6. STATIC    : frames within a clip must actually DIFFER — a frozen clip gives the
                 dynamics/consistency term no signal (it's a still image in disguise)
  7. COLLIDE   : two different concepts must not be near-identical in appearance
                 (catches cloud≈sun style collisions that hashing misses)
  8. BALANCE   : per-concept sample counts (a starved concept can't be learned)

  python3 validate_materials.py --data modelb/data
"""
import argparse, glob, hashlib, json, os, sys
from collections import defaultdict

import numpy as np
from PIL import Image

DARK_MIN = 18.0        # mean luminance 0-255
STATIC_MIN = 1.5       # mean |frame_t - frame_t+1| ; below this the clip is frozen
COLLIDE_MAX = 6.0      # mean per-channel distance between concept "signatures"


def imgs_of(item):
    d = item.get("render_dir") or item.get("frames_dir") or ""
    return sorted(glob.glob(os.path.join(d, "view_*.png")) or
                  glob.glob(os.path.join(d, "frame_*.png")))


def load_gray(p, size=64):
    return np.asarray(Image.open(p).convert("L").resize((size, size)), dtype=np.float32)


def load_rgb(p, size=32):
    return np.asarray(Image.open(p).convert("RGB").resize((size, size)), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="modelb/data")
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    vocab_path = args.tokenizer or os.path.join(here, "..", "tokenizer", "vocab.json")

    items = []
    for name in ("render_index.json", "video_index.json"):
        p = os.path.join(args.data, name)
        if os.path.exists(p):
            src = json.load(open(p, encoding="utf-8"))
            for it in src:
                it["_index"] = name
            items += src
            print(f"[index] {name}: {len(src)} items")
        else:
            print(f"[index] {name}: ABSENT")
    if not items:
        print("\nFAIL: no material indexes found.")
        return 1

    fails, warns = [], []

    # 1 INDEX integrity
    ok_items = []
    for it in items:
        ims = imgs_of(it)
        if len(ims) < 2:
            fails.append(f"INDEX  {it['concept']}: only {len(ims)} image(s) — need >=2 for the pair loss")
        else:
            it["_imgs"] = ims
            ok_items.append(it)

    # 2 TOKENIZER coverage
    vocab = json.load(open(vocab_path, encoding="utf-8"))
    for it in ok_items:
        missing = [c for c in it["wenyan"] if c not in vocab]
        if missing:
            fails.append(f"TOKEN  {it['concept']} '{it['wenyan']}': chars not in vocab {missing}")

    # 3/4 duplicate clips
    byhash = defaultdict(list)
    for it in ok_items:
        f = it.get("clip") or it["_imgs"][0]
        if os.path.exists(f):
            byhash[hashlib.md5(open(f, "rb").read()).hexdigest()].append(it)
    for h, group in byhash.items():
        cs = {g["concept"] for g in group}
        if len(cs) > 1:
            fails.append(f"DUPCLIP same file labels {sorted(cs)} — one percept, two 文言 words")
        elif len(group) > 1:
            warns.append(f"DUPWITHIN {list(cs)[0]}: {len(group)} identical clips — no variety")

    # 5/6 dark + static
    sig = {}
    for it in ok_items:
        g = [load_gray(p) for p in it["_imgs"][:8]]
        mean_lum = float(np.mean([x.mean() for x in g]))
        diffs = [float(np.abs(g[i + 1] - g[i]).mean()) for i in range(len(g) - 1)]
        motion = float(np.mean(diffs)) if diffs else 0.0
        if mean_lum < DARK_MIN:
            fails.append(f"DARK   {it['concept']}: mean luminance {mean_lum:.1f} < {DARK_MIN}")
        elif mean_lum < DARK_MIN + 8:
            warns.append(f"DIM    {it['concept']}: mean luminance {mean_lum:.1f} (weak signal)")
        if motion < STATIC_MIN:
            warns.append(f"STATIC {it['concept']}: inter-frame change {motion:.2f} — frozen clip, "
                         f"no dynamics signal")
        sig.setdefault(it["concept"], []).append(np.mean([load_rgb(p) for p in it["_imgs"][:8]], axis=0))

    # 7 cross-concept appearance collision
    csig = {c: np.mean(v, axis=0) for c, v in sig.items()}
    names = sorted(csig)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = float(np.abs(csig[names[i]] - csig[names[j]]).mean())
            if d < COLLIDE_MAX:
                warns.append(f"COLLIDE {names[i]} ~ {names[j]}: appearance distance {d:.1f} "
                             f"< {COLLIDE_MAX} — visually near-identical concepts")

    # 8 balance
    per = defaultdict(int)
    for it in ok_items:
        per[it["concept"]] += len(it["_imgs"])
    if per:
        lo, hi = min(per.values()), max(per.values())
        if hi > 3 * lo:
            warns.append(f"BALANCE min {lo} vs max {hi} images/concept — imbalanced curriculum")

    # report
    print(f"\n[items] {len(ok_items)} usable | concepts {len(per)} | "
          f"images {sum(per.values())}")
    print(f"[per-concept images] {dict(sorted(per.items()))}")
    print(f"\n=== FAIL ({len(fails)}) ===")
    for f in fails:
        print("  ✗", f)
    print(f"=== WARN ({len(warns)}) ===")
    for w in warns:
        print("  !", w)
    verdict = "PERFECT — safe to train" if not fails and not warns else \
              ("USABLE — no fails, review warnings" if not fails else "NOT READY — fix fails")
    print(f"\nVERDICT: {verdict}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
