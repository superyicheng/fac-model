#!/usr/bin/env python3
"""
mine_canon_rhythm.py — mine what actually makes canon clauses SHORT.

WHY THIS EXISTS (the third Goodhart, and this one was self-inflicted).

`mine_canon_patterns.py` mined "content-free machinery" by holding function words fixed and
abstracting content words to X. That definition is circular: machinery WAS operationalised as
function words, so the resulting bank could only ever be particles. Measured: **269 of its 300
frame skeletons (89.7%) contain a 虚词** — X之X, X而X, X于X, X其X, X以X...

That bank was then handed to the rhythm generator together with "make clauses ~5 chars and use
attested collocations". The cheapest joint solution to those two constraints, given that bank, is
particle-frame padding. It duly delivered:

    clause length  5.00  (canon 4.88)   ✅ the metric gated
    bigram attest  0.508 (was 0.433)    ✅ the metric gated
    虚词 rate      0.1918 (canon 0.1325) ❌ +45%, and 97.8% of the set above the canon MEAN

Note the mirror image of the v1 failure: v1 gated clause length alone and hit it by DELETING
particles (0.1184); v3 gated clause+bigram inside a WIDE 虚词 band and hit them by ADDING
particles up to the band ceiling (0.1918). A pass/fail band does not constrain a generator — it
tells it where the ceiling is, and the ceiling becomes the target.

WHAT THE CANON ACTUALLY DOES (measured over 811,290 clauses / 30,000 passages):

    clause len   share    虚词 rate   contains any 虚词
      1-3        22.1%     0.0838        19.1%
      4          31.9%     0.1216        40.3%
      5          15.6%     0.1423        53.0%
      6          12.5%     0.1520        62.1%
      7-8        12.3%     0.1499        66.0%

**虚词 density FALLS as clauses get shorter.** Short canon clauses are content-word structures —
59.7% of 4-char clauses and 80.9% of 1-3-char clauses contain no function word at all
(子墨子曰 · 再拜稽首 · 升自西阶 · 温服一升 · 北面东上 · 答曰 · 须臾 · 去滓).

So the canon's 4.88 mean is NOT produced by particle frames. It is produced by (a) a long tail of
very short content clauses — 22% are ≤3 chars — and (b) 2+2 content pairing at 4 chars.

WHAT WE EMIT. Deliberately NOT an exemplar bank. The binome bank from the earlier miner turned out
to be 水经注-geography-biased (又东/东南/一里/水又) and had to be dropped from #7; literal exemplars
import whatever domain dominates the canon mix. We emit *distribution targets* and a structural
rule instead — those carry no content.

  python3 mine_canon_rhythm.py --limit 30000 --out canon_rhythm.json
"""
import argparse, importlib.util, json, os, re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CJK = re.compile(r"[一-鿿]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30000)
    ap.add_argument("--out", default=os.path.join(HERE, "canon_rhythm.json"))
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "canon_eval.py"))
    ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ce)
    ref = ce.CanonRef(args.limit)
    fw = ref.fw

    txts = ce.load_canon(args.limit)
    clauses = [
        "".join(CJK.findall(c))
        for c in re.split(r"[。，、；：！？\n]", "\n".join(txts))
    ]
    clauses = [c for c in clauses if c]
    n = len(clauses)

    hist = Counter(min(len(c), 10) for c in clauses)
    dist = {str(L) if L < 10 else "10+": round(hist[L] / n, 4) for L in range(1, 11)}

    by_len = {}
    for lab, lo, hi in [("1-3", 1, 3), ("4", 4, 4), ("5", 5, 5), ("6", 6, 6),
                        ("7-8", 7, 8), ("9+", 9, 10 ** 6)]:
        sub = [c for c in clauses if lo <= len(c) <= hi]
        if not sub:
            continue
        chars = sum(len(c) for c in sub)
        by_len[lab] = {
            "share": round(len(sub) / n, 4),
            "fw_rate": round(sum(sum(1 for ch in c if ch in fw) for c in sub) / chars, 4),
            "particle_free_share": round(
                sum(1 for c in sub if not any(ch in fw for ch in c)) / len(sub), 4),
        }

    out = {
        "_source": f"{args.limit} canon passages, {n} clauses",
        "clause_len_dist": dist,
        "by_clause_len": by_len,
        "target_fw_rate": round(ref.fw_rate, 4),
        "target_clause_len": round(ref.clause_len, 2),
        "short_clause_tail_share": round(
            sum(hist[L] for L in (1, 2, 3)) / n, 4),
        "structural_rule": (
            "Shorten by CUTTING TO CONTENT, never by adding particles. 22% of canon clauses are "
            "1-3 characters and 81% of those contain no function word; 32% are exactly 4 "
            "characters and 60% of those contain none either. Prefer 2+2 content pairing "
            "(verb-object, verb-verb, parallel modifiers) over 之/而/者/所 frames. 虚词 density "
            "must FALL as clauses shorten, not rise."
        ),
        "hard_ceiling_fw_rate": 0.150,
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[rhythm] {n} clauses -> {args.out}")
    print(f"  target clause {out['target_clause_len']}  fw {out['target_fw_rate']}  "
          f"short-tail(<=3) {out['short_clause_tail_share']:.1%}")
    for k, v in by_len.items():
        print(f"    len {k:>4}: share {v['share']:6.1%}  fw {v['fw_rate']:.4f}  "
              f"particle-free {v['particle_free_share']:.1%}")


if __name__ == "__main__":
    main()
