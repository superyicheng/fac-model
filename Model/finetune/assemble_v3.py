#!/usr/bin/env python3
"""
Assemble the Model A v3 training mix — the one that teaches DOCUMENT / CHAPTER-scale translation.

Core lesson = REAL long-form canon passages (build_longform.py), bidirectional, weighted toward the LONG
windows (>=8 lines) since the short ones duplicate the sentence data. Plus modern long documents + the
existing doc/sentence seed as the modern-content signal, up-weighted. Trained at seq 8192 with the 【译文】
output boundary (train_stage2.py --seq 8192 --boundary).

  python3 assemble_v3.py --longform data_longform/longform.jsonl \
      --synthetic <longdoc_all> <doc_corpus_all> <sentence corpus_all> --out data_stage2_v3
"""
from __future__ import annotations
import argparse, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import instr_forward, instr_back, infer_register, UNAMBIGUOUS_VERNACULAR  # noqa: E402


def longform_to_alpaca(path, register, short_keep, rng):
    """Real canon long-form passages -> forward + back Alpaca. Keep all long (>=8 lines); sample short."""
    recs, kept = [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        cls, mod, w = r.get("classical", "").strip(), r.get("modern", "").strip(), r.get("n_lines", 0)
        if not cls or not mod:
            continue
        if w < 8 and rng.random() > short_keep:      # down-sample the sentence-scale windows
            continue
        recs.append({"instruction": instr_forward(mod, register), "input": mod, "output": cls})
        recs.append({"instruction": instr_back(mod), "input": cls, "output": mod})
        kept += 1
    print(f"  long-form canon: {kept:,} passages -> {len(recs):,} bidirectional records")
    return recs


def synth_to_alpaca(paths, register):
    recs, kept, dropped = [], 0, 0
    for p in paths:
        n0 = kept
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = (r.get("modern") or r.get("source") or "").strip()
            c = (r.get("wenyan") or r.get("classical") or "").strip()
            if not m or not c:
                continue
            if UNAMBIGUOUS_VERNACULAR.search(c):
                dropped += 1; continue
            reg = r.get("register") or register
            recs.append({"instruction": instr_forward(m, reg), "input": m, "output": c})
            recs.append({"instruction": instr_back(m), "input": c, "output": m})
            kept += 1
        print(f"  synthetic {os.path.basename(p)}: +{kept - n0} pairs")
    print(f"  synthetic total: {kept:,} pairs kept ({dropped} dropped: vernacular on 文言 side)")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--longform", default="data_longform/longform.jsonl")
    ap.add_argument("--synthetic", nargs="+", required=True)
    ap.add_argument("--synth-frac", type=float, default=0.15)
    ap.add_argument("--short-keep", type=float, default=0.25, help="fraction of 2/4-line canon windows to keep")
    ap.add_argument("--register", default="唐宋古文")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--out", default="data_stage2_v3")
    args = ap.parse_args()

    rng = random.Random(42)
    canon = longform_to_alpaca(args.longform, args.register, args.short_keep, rng)
    synth = synth_to_alpaca(args.synthetic, args.register)

    frac = min(max(args.synth_frac, 0.01), 0.8)
    target = int(len(canon) * frac / (1 - frac))
    reps = max(1, round(target / max(1, len(synth))))
    synth_up = []
    for _ in range(reps):
        s = synth[:]; rng.shuffle(s); synth_up += s
    synth_up = synth_up[:target]
    print(f"  -> canon {len(canon):,} + synthetic {len(synth):,}×{reps}→{len(synth_up):,} "
          f"= {100 * len(synth_up) / (len(canon) + len(synth_up)):.0f}% synthetic")

    mix = canon + synth_up
    rng.shuffle(mix)
    n_val = int(len(mix) * args.val_frac)
    val, train = mix[:n_val], mix[n_val:]

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}/train.jsonl ({len(train):,}), val.jsonl ({len(val):,})")


if __name__ == "__main__":
    raise SystemExit(main())
