#!/usr/bin/env python3
"""
build_dpo4.py — re-train #4 dataset.

Evidence from canon_eval.py (127k-passage canon + our mechanical rules):
  · AXIS A authenticity : #3 beats v3 8/10  → #3's STRENGTH IS RIGHT, keep β0.05/3ep
  · AXIS B fidelity     : #3 4/10, v3 5/10  → the real defect, and it is SHARED with v3:
                          both drop the markdown heading (headings 1→0), plus stray numbers.
So #4 = #3's beauty pairs (unchanged) + targeted STRUCTURE/KEYWORD-preservation pairs that
teach exactly one thing: never drop a heading, a number, or a keyword token — while staying
as classical as the canon allows.

Preference pairs added here are mechanical and unambiguous:
  chosen   = rendering WITH the scaffold + numbers + keywords intact
  rejected = same rendering with the heading stripped / a number mangled / a keyword dropped
(The rejected side is a *corruption of the chosen side*, so the ONLY difference the model can
learn is the rule itself — no style signal is entangled.)

  python3 build_dpo4.py --base dpo_train.jsonl --gated quality_bestN_gated.jsonl --out dpo4_train.jsonl
"""
import argparse, json, random, re

HEAD = re.compile(r"^(#{1,6})\s*(.+)$", flags=re.M)
NUMTOK = re.compile(r"\d[\d,\.]*")


def strip_heading(t):
    """Corruption A: drop the markdown heading markers (the observed real failure)."""
    return HEAD.sub(lambda m: m.group(2), t, count=1) if HEAD.search(t) else None


def drop_heading_line(t):
    """Corruption B: delete the heading line entirely."""
    m = HEAD.search(t)
    if not m:
        return None
    return (t[:m.start()] + t[m.end():]).lstrip("\n")


def mangle_number(t, rng):
    """Corruption C: alter one number (the 10x / precision-loss failure mode)."""
    nums = list(NUMTOK.finditer(t))
    if not nums:
        return None
    m = rng.choice(nums)
    s = m.group(0)
    core = s.replace(",", "")
    if not core.replace(".", "").isdigit():
        return None
    alt = core + "0" if "." not in core else core.rstrip("0123456789") + "9"
    if alt == core:
        return None
    return t[:m.start()] + alt + t[m.end():]


def drop_keyword(t, rng):
    """Corruption D: delete a latin/acronym keyword token (identity loss)."""
    kws = re.findall(r"\b[A-Z]{2,}[A-Za-z0-9\-]*\b|\b[A-Za-z]+\d[A-Za-z0-9\-]*\b", t)
    if not kws:
        return None
    k = rng.choice(kws)
    return t.replace(k, "", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dpo_train.jsonl")
    ap.add_argument("--gated", default="quality_bestN_gated.jsonl")
    ap.add_argument("--out", default="dpo4_train.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    base = [json.loads(l) for l in open(args.base, encoding="utf-8") if l.strip()]
    gated = [json.loads(l) for l in open(args.gated, encoding="utf-8") if l.strip()]
    print(f"[base] {len(base)} beauty pairs (fidelity-gated, from #3)")
    print(f"[gated] {len(gated)} beautiful+faithful targets to derive rule pairs from")

    rule_pairs = []
    counts = {"heading": 0, "heading_line": 0, "number": 0, "keyword": 0}
    for g in gated:
        src, chosen = g.get("input", ""), g["output"]
        lang = "en" if re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{4,}", src[:200]) else "zh"
        for name, fn in (("heading", lambda t: strip_heading(t)),
                         ("heading_line", lambda t: drop_heading_line(t)),
                         ("number", lambda t: mangle_number(t, rng)),
                         ("keyword", lambda t: drop_keyword(t, rng))):
            bad = fn(chosen)
            if bad and bad.strip() and bad.strip() != chosen.strip():
                rule_pairs.append({"source": src, "lang": lang,
                                   "chosen": chosen, "rejected": bad, "kind": f"rule_{name}"})
                counts[name] += 1

    rows = base + rule_pairs
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[rule pairs] {len(rule_pairs)}  {counts}")
    print(f"[out] {len(rows)} total pairs -> {args.out} "
          f"({len(base)} beauty + {len(rule_pairs)} rule)")


if __name__ == "__main__":
    main()
