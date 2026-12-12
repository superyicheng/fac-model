#!/usr/bin/env python3
"""
build_canon_sft.py — SFT material whose 文言 TARGETS are real, not synthesised.

THE DIAGNOSIS THIS FIXES. Measured per 1,000 characters:

    feature      canon   SFT targets   v3 out   #8 out
    之            19.5      30.5        48.3     55.2
    stacked 之     0.13      0.34        0.78     0.61
    者…也          0.48      2.15        3.92     3.66
    simile         8.35      5.80        4.18     3.36
    曰            15.4      10.2         1.83     2.75

The drift is ALREADY at v3, before any DPO — so preference training did not cause it. Our
modern->文言 SFT targets are themselves ~1.6x canon 之 and 0.7x canon 曰, and the model faithfully
learned them. Real canon appears in the corpus only as something to READ (68,426 文言->modern pairs);
the model is never once asked to PRODUCE it.

THREE MATERIAL CLASSES, and why each is needed:

  1. FLIPPED  (modern -> REAL canon).  The 68,426 文言->modern pairs reversed. The target is text an
     actual classical author wrote, so 之-stacking, missing 曰 and missing simile are corrected by
     example rather than by a metric. This is back-translation (Sennrich et al. 2016) with the
     luxury of genuine target-side data.

  2. CANON LM  (raw passages, no input).  Flipping alone teaches 文言 only as a translation target.
     A language is also a generative mode, and Stage 1 taught that before SFT overwrote it. Keeping
     raw-canon language modelling IN the SFT mix anchors the generative distribution instead of
     letting it drift — standard replay against catastrophic forgetting. This is the class that
     carries imagery and narration, which no modern source document contains.

  3. MODERN DOC  (modern -> 文言, existing).  The actual downstream task. Class 1's modern side is a
     TRANSLATION of classical prose, so it is 史书/地理-heavy; training on it alone would produce a
     model excellent at historical narrative and poor at a technical manual. This class keeps the
     task in view.

  python3 build_canon_sft.py --out data_canon_sft/train.jsonl
"""
import argparse, json, os, random, re

INSTR_M2W = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"
INSTR_LM = "续写下列文言文，须合乎古文语法与文气。"
CJK = re.compile(r"[一-鿿]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_stage2_v3/train.jsonl")
    ap.add_argument("--out", default="data_canon_sft/train.jsonl")
    ap.add_argument("--flip-share", type=float, default=0.40)
    ap.add_argument("--lm-share", type=float, default=0.30)
    ap.add_argument("--doc-share", type=float, default=0.30)
    ap.add_argument("--total", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    flip, doc = [], []
    for line in open(args.src, encoding="utf-8"):
        r = json.loads(line)
        ins, inp, out = r["instruction"], r["input"], r["output"]
        if ins.startswith("将下列文言文"):
            # REVERSE IT: the canonical 文言 becomes the TARGET, the modern rendering the input.
            if len(CJK.findall(inp)) >= 20:
                flip.append({"instruction": INSTR_M2W, "input": out, "output": inp,
                             "kind": "flip_real_canon"})
        elif ins.startswith("将下列现代汉语"):
            doc.append({"instruction": ins, "input": inp, "output": out, "kind": "modern_doc"})

    # raw canon language modelling: the passage itself, split so the model CONTINUES real 文言
    lm = []
    for r in flip:
        t = r["output"]
        if len(CJK.findall(t)) < 60:
            continue
        cut = len(t) // 3
        lm.append({"instruction": INSTR_LM, "input": t[:cut], "output": t[cut:],
                   "kind": "canon_lm"})

    print(f"[pools] flipped(real canon target) {len(flip):,} | canon_lm {len(lm):,} | modern_doc {len(doc):,}")

    def take(pool, share):
        k = int(args.total * share)
        rng.shuffle(pool)
        return pool[:k] if len(pool) >= k else pool * (k // max(1, len(pool)) + 1)

    rows = take(flip, args.flip_share) + take(lm, args.lm_share) + take(doc, args.doc_share)
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r["kind"] for r in rows)
    print(f"[out] {len(rows):,} -> {args.out}")
    for k, v in c.most_common():
        print(f"    {k:18s} {v:6,}  {v/len(rows):5.1%}")


if __name__ == "__main__":
    main()
