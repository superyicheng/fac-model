#!/usr/bin/env python3
"""
Dedup near-duplicate sources (qwen-flash repeats within a cell) and hold out an EVAL split.

Dedup: char-4gram Jaccard within each matrix cell — cheap, model-free, robust to the residual
repetition that temperature+variation didn't fully remove. Two sources in the same cell with
Jaccard > --thresh are treated as duplicates (keep the first).

Split: after dedup, hold out --eval-frac of the UNIQUE sources as the eval set, STRATIFIED by cell
so eval covers every domain/type/lang/size — and is disjoint from training by construction.

    python3 dedup_split.py --in samples/matrix_sources_v2.jsonl --thresh 0.6 --eval-frac 0.08
    -> samples/train_sources.jsonl , samples/eval_sources.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random


def shingles(text, n=4):
    t = "".join(text.split())
    return {t[i:i + n] for i in range(len(t) - n + 1)} or {t}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="samples/matrix_sources_v2.jsonl")
    ap.add_argument("--thresh", type=float, default=0.6)
    ap.add_argument("--eval-frac", type=float, default=0.08)
    ap.add_argument("--train-out", default="samples/train_sources.jsonl")
    ap.add_argument("--eval-out", default="samples/eval_sources.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    by_cell = collections.defaultdict(list)
    for r in rows:
        by_cell[(r["domain"], r["text_type"], r["lang"], r["size"])].append(r)

    # dedup within each cell
    unique = []
    dropped = 0
    for cell, items in by_cell.items():
        kept_sh = []
        for r in items:
            sh = shingles(r["source"])
            if any(jaccard(sh, k) > args.thresh for k in kept_sh):
                dropped += 1
                continue
            kept_sh.append(sh)
            unique.append(r)
    print(f"dedup: {len(rows)} -> {len(unique)} unique  (dropped {dropped} near-duplicates)")

    # stratified eval hold-out (per cell)
    rng = random.Random(42)
    by_cell_u = collections.defaultdict(list)
    for r in unique:
        by_cell_u[(r["domain"], r["text_type"], r["lang"], r["size"])].append(r)
    train, evl = [], []
    for cell, items in by_cell_u.items():
        rng.shuffle(items)
        k = max(1, round(len(items) * args.eval_frac)) if len(items) > 3 else 0
        evl += items[:k]; train += items[k:]
    rng.shuffle(train); rng.shuffle(evl)

    for path, data in ((args.train_out, train), (args.eval_out, evl)):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train sources: {len(train)} -> {args.train_out}")
    print(f"eval  sources: {len(evl)} -> {args.eval_out}  (held out, disjoint, stratified across cells)")


if __name__ == "__main__":
    raise SystemExit(main())
