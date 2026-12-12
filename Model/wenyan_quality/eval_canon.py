#!/usr/bin/env python3
"""
eval_canon.py — THE decisive test: does our 文言 match what the ancient author actually wrote?

Every other metric we invented had to be validated against the canon (and several failed —
the 虚词 gate rejected 68% of 论语). This eval removes the middleman: it compares our output
DIRECTLY against the real text, on the same content.

    canon pair:  (classical_original , modern_gloss)
    we do:       modern_gloss --[system]--> our_文言
    we compare:  our_文言   vs   classical_original      ← the gold reference

Why this is the right evaluation:
  • TOPIC-MATCHED by construction — a discriminator trained on "canon vs our output" would just
    learn the subject matter (君臣/战伐 vs 量子计算机) and tell us nothing about style. Here the
    content is identical, so every difference IS style.
  • GOLD REFERENCE — the original text. This is the only authority that counts, and it gives us
    reference metrics (chrF) that our eval set has never had.
  • It measures the CEILING: how close can the teacher get to 论语? Model A cannot exceed it.

Reported per system, against the original:
    chrF            surface overlap with what the author actually wrote
    CR_ours/CR_real our compression vs the original's own compression (1.0 = identical density)
    虚词/之 delta   our function-word profile vs the original's
    rules pass      documented-grammar gate
    (the original is scored too — it is the reference point for every statistic)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from density import evaluate_density, profile          # noqa: E402
from rules import evaluate_rules                        # noqa: E402
from evaluate_model import chrf                         # noqa: E402

CJK = re.compile(r"[㐀-䶿一-鿿]")


def load_canon(repo: str, books: list[str], per_book: int, seed: int = 7):
    """Pull (classical_original, modern_gloss) pairs straight from the canon."""
    rng = random.Random(seed)
    out = []
    for book in books:
        root_dir = os.path.join(repo, "双语数据", book)
        if not os.path.isdir(root_dir):
            print(f"  (missing book: {book})", file=sys.stderr)
            continue
        pairs = []
        for root, _, files in os.walk(root_dir):
            if "source.txt" in files and "target.txt" in files:
                cls = open(os.path.join(root, "source.txt"), encoding="utf-8", errors="ignore").read().split("\n")
                mod = open(os.path.join(root, "target.txt"), encoding="utf-8", errors="ignore").read().split("\n")
                for c, m in zip(cls, mod):
                    nc = sum(1 for x in c if CJK.match(x))
                    nm = sum(1 for x in m if CJK.match(x))
                    if 10 <= nc <= 60 and nm >= 12:
                        pairs.append((c.strip(), m.strip()))
        rng.shuffle(pairs)
        for c, m in pairs[:per_book]:
            out.append({"book": book, "original": c, "modern": m})
    return out


def score_against_original(original: str, ours: str, modern: str) -> dict:
    d_ours = evaluate_density(modern, ours)
    d_real = evaluate_density(modern, original)          # the author's OWN compression
    p_ours, p_real = profile(ours), profile(original)
    r_ours, r_real = evaluate_rules(ours), evaluate_rules(original)
    return {
        "chrF_vs_original": chrf(ours, original),
        "CR_ours": d_ours["compression_ratio"],
        "CR_original": d_real["compression_ratio"],
        "CR_ratio": round(d_ours["compression_ratio"] / d_real["compression_ratio"], 3)
        if d_real["compression_ratio"] else 0.0,
        "fw_ours": p_ours["fw"], "fw_original": p_real["fw"],
        "zhi_ours": p_ours["zhi"], "zhi_original": p_real["zhi"],
        "rules_pass_ours": r_ours.passed, "rules_pass_original": r_real.passed,
        "density_pass_ours": d_ours["passed"], "density_pass_original": d_real["passed"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "finetune", "Classical-Modern"))
    ap.add_argument("--books", nargs="+", default=["论语", "孟子", "庄子", "史记", "左传"])
    ap.add_argument("--per-book", type=int, default=4)
    ap.add_argument("--provider", default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "eval", "canon_backtranslation.jsonl"))
    args = ap.parse_args()

    items = load_canon(args.repo, args.books, args.per_book)
    print(f"canon pairs: {len(items)}  from {args.books}\n")

    from run_translation import load_dotenv
    load_dotenv()
    from clients import make_client
    client = make_client(args.provider, model=args.model)

    rows = []
    for i, it in enumerate(items):
        ours = client.translate(it["modern"], {}, [])          # modern gloss -> our 文言
        s = score_against_original(it["original"], ours, it["modern"])
        rows.append({**it, "ours": ours, **s})
        print(f"[{i+1}/{len(items)}] {it['book']}  chrF={s['chrF_vs_original']:.3f}  "
              f"CR ours/real={s['CR_ours']:.2f}/{s['CR_original']:.2f}")
        print(f"    REAL: {it['original'][:46]}")
        print(f"    OURS: {ours[:46]}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def mean(k):
        v = [r[k] for r in rows if isinstance(r[k], (int, float))]
        return sum(v) / len(v) if v else 0.0

    print("\n================= vs THE CANON (gold = what the author wrote) =================")
    print(f"  chrF vs original      : {mean('chrF_vs_original'):.3f}")
    print(f"  compression  ours/real: {mean('CR_ours'):.3f} / {mean('CR_original'):.3f}"
          f"   (ratio {mean('CR_ratio'):.2f}; 1.00 = same density as the author)")
    print(f"  虚词         ours/real: {mean('fw_ours'):.3f} / {mean('fw_original'):.3f}")
    print(f"  之           ours/real: {mean('zhi_ours'):.3f} / {mean('zhi_original'):.3f}")
    print(f"  rules pass   ours/real: {100*mean('rules_pass_ours'):.0f}% / {100*mean('rules_pass_original'):.0f}%")
    print(f"  wrote {args.out}  (these originals are now our GOLD REFERENCES)")


if __name__ == "__main__":
    raise SystemExit(main())
