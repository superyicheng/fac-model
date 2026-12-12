#!/usr/bin/env python3
"""
Assemble the Stage-2 training mix: canon (fluency spine) + gated synthetic (the new capability),
with the synthetic up-weighted to a controlled TARGET FRACTION so it actually teaches — natural
proportions would bury 30k seed pairs under 1.9M canon records (~1.5%, too weak to learn from).

Inputs
  --canon      data_full/train.jsonl        already Alpaca (instruction/input/output) — Stage-1 data
  --synthetic  one or more gated corpora in EITHER format:
                 {"source"|"modern": ..., "wenyan"|"classical": ..., "register"?: ...}
               (run_translation.py output, English pivot, etc.)  Each becomes forward + back pairs.
  --synth-frac target share of the FINAL mix that is synthetic (default 0.30). The synthetic is
               repeated (with light shuffling) to reach it. Canon is never inflated.

Output: data_stage2/train.jsonl (+ val.jsonl), Alpaca format, shuffled.  Feed to train_stage2.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import instr_forward, instr_back, infer_register, UNAMBIGUOUS_VERNACULAR  # noqa: E402

BACK = "将下列文言文翻译成现代汉语。"


def load_alpaca(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def synth_to_alpaca(paths, default_register):
    """Gated {source/modern, wenyan/classical} pairs -> forward + back Alpaca records."""
    recs, kept, dropped = [], 0, 0
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            m = (r.get("modern") or r.get("source") or "").strip()
            c = (r.get("wenyan") or r.get("classical") or "").strip()
            if not m or not c:
                continue
            if UNAMBIGUOUS_VERNACULAR.search(c):        # safety: never let vernacular into the 文言 side
                dropped += 1; continue
            reg = r.get("register") or infer_register(p) or default_register
            recs.append({"instruction": instr_forward(m, reg), "input": m, "output": c})
            recs.append({"instruction": instr_back(m), "input": c, "output": m})   # bidirectional
            kept += 1
    print(f"  synthetic pairs kept: {kept}  (dropped {dropped} with vernacular on the 文言 side)")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", default="data_full/train.jsonl")
    ap.add_argument("--synthetic", nargs="+", required=True)
    ap.add_argument("--synth-frac", type=float, default=0.30)
    ap.add_argument("--default-register", default="唐宋古文")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--out", default="data_stage2")
    args = ap.parse_args()

    random.seed(42)
    canon = load_alpaca(args.canon)
    synth = synth_to_alpaca(args.synthetic, args.default_register)
    if not synth:
        print("No synthetic records — nothing to assemble.", file=sys.stderr); return 2

    # up-weight synthetic to the target fraction: n_synth_final / (n_canon + n_synth_final) = frac
    frac = min(max(args.synth_frac, 0.01), 0.8)
    target = int(len(canon) * frac / (1 - frac))
    reps = max(1, round(target / len(synth)))
    synth_up = []
    for _ in range(reps):
        s = synth[:]; random.shuffle(s); synth_up += s
    synth_up = synth_up[:target]
    print(f"  canon {len(canon):,} + synthetic {len(synth):,}×{reps}→{len(synth_up):,} "
          f"= {100*len(synth_up)/(len(canon)+len(synth_up)):.0f}% synthetic")

    mix = canon + synth_up
    random.shuffle(mix)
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
