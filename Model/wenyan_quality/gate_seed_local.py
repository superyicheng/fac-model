#!/usr/bin/env python3
"""
Scale gating for agent-generated seed pairs — RELIABLE, LOCAL, FREE (no per-pair Qwen).

We learned per-pair Qwen gating (adequacy back-translation, recoverability) flakes under load and
false-rejects good 文言 (empty back-translations → adeq≈0). At agent-scale that is fatal. So the
bulk gate is deterministic and local:
  • density  — compress like the canon (Chinese only; English CR is not comparable)
  • rules    — documented-grammar authenticity (no vernacular, legal clause-finals, era)
  • term     — protected terms/identifiers kept verbatim
  • dedup    — near-duplicate sources within a cell (char-4gram Jaccard)
FAITHFULNESS is handled by (a) the agents self-verifying meaning at generation time, (b) the
ARBITER (frozen canon model) on the pod as a batched realness gate, and (c) a Qwen adequacy/
recoverability QA on a SAMPLE (qa_sample.py) to estimate the unfaithful rate — not per pair.

    python3 gate_seed_local.py --in seed_raw.jsonl --out seed_local
"""
from __future__ import annotations

import argparse
import collections
import json
import os

from density import evaluate_density
from rules import evaluate_rules
from scorer import extract_protected_terms, term_fidelity


def shingles(t, n=4):
    t = "".join(t.split())
    return {t[i:i + n] for i in range(len(t) - n + 1)} or {t}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="seed_local")
    ap.add_argument("--dedup-thresh", type=float, default=0.6)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    os.makedirs(args.out, exist_ok=True)
    keep = open(os.path.join(args.out, "corpus.jsonl"), "w", encoding="utf-8")
    drop = open(os.path.join(args.out, "quarantine.jsonl"), "w", encoding="utf-8")

    kept_sh = collections.defaultdict(list)   # per-cell shingles for dedup
    stats = collections.Counter()
    fails = collections.Counter()
    for r in rows:
        src, wy = r.get("source", "").strip(), r.get("wenyan", "").strip()
        if not src or not wy:
            stats["empty"] += 1; continue
        cell = (r.get("domain"), r.get("lang"), r.get("size"))
        d = evaluate_density(src, wy)
        rv = evaluate_rules(wy)
        tf = term_fidelity(src, wy)
        why = ("density" if not d["passed"] else "rules" if not rv.passed
               else "term" if not tf["passed"] else "PASS")
        if why != "PASS":
            drop.write(json.dumps({**r, "why": why,
                                   "detail": rv.hard_fails or d["bloat"] or tf["missing"]},
                                  ensure_ascii=False) + "\n")
            fails[why] += 1; continue
        sh = shingles(src)
        if any(jaccard(sh, k) > args.dedup_thresh for k in kept_sh[cell]):
            fails["dup"] += 1; continue
        kept_sh[cell].append(sh)
        keep.write(json.dumps({"domain": r.get("domain"), "lang": r.get("lang"),
                               "size": r.get("size"), "text_type": r.get("text_type"),
                               "source": src, "wenyan": wy}, ensure_ascii=False) + "\n")
        stats["kept"] += 1
    keep.close(); drop.close()
    n = len(rows)
    print(f"in {n} raw pairs -> kept {stats['kept']} ({100*stats['kept']//max(n,1)}%)")
    print(f"  dropped: {dict(fails)}   empty: {stats['empty']}")
    print(f"  -> {args.out}/corpus.jsonl")


if __name__ == "__main__":
    raise SystemExit(main())
