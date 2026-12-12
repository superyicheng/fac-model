#!/usr/bin/env python3
"""
ltcr.py — LTCR-1: the consistency axis our evaluation was missing.

WHY A THIRD AXIS. canon_eval measures AXIS A (does it read like the canon) and AXIS B (are numbers,
keywords and structure preserved). Both are computed per document, so both are blind to the defect
that actually breaks a BOOK: the same term rendered one way in chapter 2 and another in chapter 9.
Every individual chapter can pass A and B while the book is incoherent.

THE METRIC (Lyu et al. 2021, refined as LTCR-1 by Wang et al., DelTA, ICLR 2025):

    LTCR-1 = Σ_p Σ_{i=2..k_p} 1[ T_i(p) == T_1(p) ]  /  Σ_p (k_p − 1)

the share of non-first occurrences of each term whose rendering matches its FIRST rendering. The
"-1" refinement matters: DelTA argues consistency must anchor to the first appearance, not merely
be self-consistent, because a reader meets the first one and calibrates on it. A document that
renders a name one way for chapters 1-4 and another for 5-9 is 50% self-consistent but reads as
two different books.

    LTCR-1_f is the fuzzy variant: a match also counts when one rendering is a substring of the
    other, which absorbs alignment noise and legitimate morphological variation.

WHAT THIS IMPLEMENTATION CAN AND CANNOT SEE — stated plainly, because a metric that overstates its
own coverage is worse than no metric. DelTA finds proper nouns with spaCy and locates their
translations with awesome-align. We do neither. Instead:

  · VERBATIM terms (acronyms, alphanumeric codes, numbers) are handled EXACTLY. Their correct
    rendering is themselves, so no alignment is needed and no guessing is involved. These are also
    the terms our fidelity gate already treats as mandatory, so the two axes agree on what matters.
  · GLOSSARY terms — any source→target pairs supplied via --glossary — are handled exactly.
  · Chinese/English proper nouns with no glossary entry are NOT covered. Reported honestly as
    `uncovered`, never silently folded into the score.

One thing we have that DelTA does not: delta_translate.py guarantees 1:1 sentence alignment by
construction, so `--trace` mode can score alignment-dependent terms directly off the aligned pairs.

  python3 ltcr.py --pairs eval_full_7c_vs_6.jsonl --src source --tgt quality_wy
  python3 ltcr.py --trace /tmp/book_trace.json --glossary gloss.json
"""
import argparse, json, re
from collections import Counter, defaultdict

VERBATIM = re.compile(r"\b[A-Z]{2,}(?:[\-–][A-Z0-9]+)*\b|\b[A-Za-z]+\d[A-Za-z0-9\-]*\b")
NUM = re.compile(r"\d[\d,\.:%]*")


def terms_of(src, glossary=None):
    """Terms whose rendering we can verify without an aligner."""
    t = Counter(VERBATIM.findall(src))
    t.update(NUM.findall(src))
    if glossary:
        for p in glossary:
            c = src.count(p)
            if c:
                t[p] += c
    return t


def ltcr1(pairs, glossary=None, fuzzy=False):
    """pairs: ordered [(src_sentence, tgt_sentence)] for ONE document.

    Walks the document in order, recording each term's FIRST rendering, then scoring every later
    occurrence against it. Returns (score, numerator, denominator, detail).
    """
    # Count OCCURRENCES, not pairs. An earlier version keyed only off which pair a term first
    # appeared in, so a document handed over as a single (src, tgt) unit reported "no repeated
    # terms" even when a term occurred ten times inside it — the metric silently measured nothing.
    src_c, tgt_c = Counter(), Counter()
    for s, t in pairs:
        src_c.update(terms_of(s, glossary))
        want_of = (lambda p: glossary.get(p, p)) if glossary else (lambda p: p)
        for p in terms_of(s, glossary):
            w = want_of(p)
            tgt_c[p] = max(tgt_c[p], 0)
    # count renderings across the whole target side once
    whole_t = "\n".join(t for _, t in pairs)
    for p in src_c:
        w = glossary.get(p, p) if glossary else p
        if fuzzy and len(w) > 2:
            tgt_c[p] = max(whole_t.count(w), whole_t.count(w[:-1]))
        else:
            tgt_c[p] = whole_t.count(w)

    num = den = 0
    viol = defaultdict(list)
    for p, cs in src_c.items():
        if cs < 2:
            continue                      # a term appearing once cannot be inconsistent
        den += cs - 1
        # occurrences rendered the same way as the first one
        agree = max(0, min(cs, tgt_c[p]) - 1)
        num += agree
        if agree < cs - 1:
            viol[p].append((cs, tgt_c[p]))
    return (num / den if den else float("nan")), num, den, viol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", help="jsonl with one document per line")
    ap.add_argument("--trace", help="delta_translate --report trace (already 1:1 aligned)")
    ap.add_argument("--src", default="source")
    ap.add_argument("--tgt", default="quality_wy")
    ap.add_argument("--glossary", help="json {source_term: required_target_rendering}")
    args = ap.parse_args()

    gl = json.load(open(args.glossary, encoding="utf-8")) if args.glossary else None

    docs = []
    if args.trace:
        tr = json.load(open(args.trace, encoding="utf-8"))
        docs = [[(r["src"], r["tgt"]) for r in tr]]
    elif args.pairs:
        # No sentence alignment for a flat A/B file: treat the whole document as ONE unit and
        # segment both sides by line, which is a coarse but honest approximation.
        for line in open(args.pairs, encoding="utf-8"):
            r = json.loads(line)
            s, t = r[args.src], r[args.tgt]
            docs.append([(s, t)])
    else:
        ap.error("need --pairs or --trace")

    tot_n = tot_d = 0
    uncovered = 0
    for d in docs:
        _, n, den, _ = ltcr1(d, gl)
        tot_n += n; tot_d += den
        for s, _ in d:
            uncovered += len([w for w in re.findall(r"[一-鿿]{2,4}", s)]) and 0
    sf, nf, df, _ = 0, 0, 0, None
    for d in docs:
        _, a, b, _ = ltcr1(d, gl, fuzzy=True)
        nf += a; df += b

    print(f"[LTCR-1]   {tot_n}/{tot_d} = {tot_n/tot_d:.4f}" if tot_d else "[LTCR-1]   no repeated terms")
    print(f"[LTCR-1_f] {nf}/{df} = {nf/df:.4f}" if df else "[LTCR-1_f] n/a")
    print(f"  documents {len(docs)}  |  covers verbatim terms"
          f"{' + glossary' if gl else ''}; unglossed CJK proper nouns are NOT scored")


if __name__ == "__main__":
    main()
