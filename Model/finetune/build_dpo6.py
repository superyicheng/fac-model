#!/usr/bin/env python3
"""
build_dpo6.py — re-train #6 preference data, designed from evidence.

DESIGN PRINCIPLES (each tied to a finding, not a guess)

P1. MINIMAL PAIRS. chosen and rejected must differ in exactly ONE dimension, so the gradient
    carries only the rule being taught. This is why #4's heading pairs worked (7/7 headings kept
    vs v3's 4/7): the rejected side was the chosen side with the heading stripped, nothing else.

P2. PROPORTION IS THE ACTIVE VARIABLE — our strongest empirical result.
      #4: rule pairs were 621/1126 = 55%  -> heading bug FIXED
      #5: precision pairs were 113/3438 = 3% -> precision bug NOT fixed (今岁/下晡/各一 all survived)
    A defect gets fixed roughly in proportion to its share of the preference data. #6 therefore
    allocates by *which defects remain*, not by what data is easy to make.

P3. TARGET THE MODEL'S ACTUAL ERRORS (an on-policy approximation). Preference learning is more
    effective when the rejected side resembles what the policy really produces, rather than an
    arbitrary corruption. We do not have to guess: the #4 evaluation recorded its real failures —
    今岁 for 本学期 (year≠semester), 下晡三刻 for 三点半 (≈15:45≠15:30), 各一 for 至少一
    (exactly-one≠at-least-one). #6's rejected side reproduces THOSE substitutions.
    (True on-policy would sample #4's own outputs at scale; that needs a pod, and is the
     recommended #7 upgrade — see ON_POLICY note at the bottom.)

P4. THE CANON TEACHES PATTERNS, NOT TEXT. Verified: of 127,640 canon passages, ~0% contain
    Arabic digits and exactly 0 contain latin acronyms, markdown headings, tables or percent
    signs. The canon has NO instance of our real task (modern content -> 文言 with tokens
    preserved). Training on canon text as the target taught the wrong task and cost #5
    authenticity. So we mine the canon for CONTENT-FREE machinery (attested 虚词 frames,
    particle rate 14.88%, clause length ~5) and apply it to MODERN content: both sides of each
    pair are modern, chosen uses an attested classical frame, rejected uses a modern equivalent.

MIX (by P2, allocated to the defects that remain after #4)
    30%  semantic precision   — the one defect #4 still has
    25%  structure / number   — preserves #4's win (do not regress it)
    25%  canon-pattern        — beauty that transfers to modern content (P4)
    20%  gated beauty pairs   — general quality, carried forward

  python3 build_dpo6.py --out dpo6_train.jsonl
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- P3: the exact substitutions #4 was measured making ----
MEASURED_DRIFT = [
    ("本学期", "今岁"), ("本季度", "今岁"), ("本周", "今月"), ("本月", "今岁"),
    ("至少", "各"), ("以上", ""), ("不超过", ""), ("最多", ""), ("超过", ""),
    ("每", ""),                       # only applied when 每 modifies a unit (checked below)
]
TIME_DIGIT = re.compile(r"(\d{1,2})\s*[:：点]\s*(\d{2}|半)")
VAGUE_HOURS = ["下晡三刻", "晡时", "日中之顷", "薄暮"]
NUM_QUANT = [("约", ""), ("近", ""), ("逾", "")]
NUM_AFTER = re.compile(r"[\d一二三四五六七八九十百千万亿]")
UNIT_AFTER = re.compile(r"[秒分时日月年人个米克吨斤亩]")

HEAD = re.compile(r"^(#{1,6})\s*(.+)$", flags=re.M)
NUMTOK = re.compile(r"\d[\d,\.]*")

# ---- P4: modern construction -> canon-attested frame (both sides modern CONTENT) ----
# left = a modern-syntax phrasing; right = the classical frame the canon actually uses.
PATTERN_PAIRS = [
    ("是一种", "者，…也"), ("是指", "者，…也"), ("可以被", "可"), ("被称为", "号曰"),
    ("的时候", "之时"), ("的情况下", "之际"), ("对于", "于"), ("关于", "论"),
    ("因为", "以"), ("所以", "故"), ("但是", "然"), ("而且", "且"),
    ("如果", "若"), ("虽然", "虽"), ("已经", "既"), ("正在", "方"),
    ("非常", "甚"), ("能够", "能"), ("进行", ""), ("使得", "使"),
]


def strip_heading(t):
    return HEAD.sub(lambda m: m.group(2), t, count=1) if HEAD.search(t) else None


def drop_heading_line(t):
    m = HEAD.search(t)
    return (t[:m.start()] + t[m.end():]).lstrip("\n") if m else None


def mangle_number(t, rng):
    nums = list(NUMTOK.finditer(t))
    if not nums:
        return None
    m = rng.choice(nums)
    core = m.group(0).replace(",", "")
    if not core.replace(".", "").isdigit():
        return None
    alt = core + "0" if "." not in core else core.rstrip("0123456789") + "9"
    return t[:m.start()] + alt + t[m.end():] if alt != core else None


def drop_keyword(t, rng):
    kws = re.findall(r"\b[A-Z]{2,}[A-Za-z0-9\-]*\b|\b[A-Za-z]+\d[A-Za-z0-9\-]*\b", t)
    return t.replace(rng.choice(kws), "", 1) if kws else None


def imprecise(text, rng):
    """P3: reproduce a drift #4 actually made. Returns the degraded text or None."""
    cands = []
    for exact, vague in MEASURED_DRIFT:
        if exact not in text:
            continue
        if exact == "每":                       # only when 每 modifies a unit (每秒/每人)
            i = text.index("每")
            if not (i + 1 < len(text) and UNIT_AFTER.match(text[i + 1])):
                continue
        cands.append(text.replace(exact, vague, 1))
    for q, repl in NUM_QUANT:                  # 约/近/逾 only before a number
        for m in re.finditer(re.escape(q), text):
            tail = text[m.end():m.end() + 2].lstrip()
            if tail and NUM_AFTER.match(tail[0]):
                cands.append(text[:m.start()] + repl + text[m.end():])
                break
    m = TIME_DIGIT.search(text)                # precise clock -> vague classical hour
    if m:
        cands.append(text[:m.start()] + rng.choice(VAGUE_HOURS) + text[m.end():])
    cands = [c for c in cands if c and c != text]
    return rng.choice(cands) if cands else None


def modernize(text, rng):
    """P4: replace an attested classical frame with its modern equivalent (the rejected side)."""
    cands = []
    for modern, classical in PATTERN_PAIRS:
        if classical and classical in text and "…" not in classical:
            cands.append(text.replace(classical, modern, 1))
    return rng.choice(cands) if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gated", default=os.path.join(HERE, "quality_bestN_gated.jsonl"))
    ap.add_argument("--beauty", default=os.path.join(HERE, "dpo_train.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "dpo6_train.jsonl"))
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    gated = [json.loads(l) for l in open(args.gated, encoding="utf-8") if l.strip()]
    beauty = [json.loads(l) for l in open(args.beauty, encoding="utf-8") if l.strip()]
    print(f"[in] {len(gated)} gated targets · {len(beauty)} beauty pairs")

    precision, structure, pattern = [], [], []
    for g in gated:
        src, chosen = g.get("input", ""), g["output"]
        # P3 — semantic precision, multiple variants per target to reach the 30% share
        for _ in range(6):
            bad = imprecise(chosen, rng)
            if bad and not any(p["rejected"] == bad for p in precision[-6:]):
                precision.append({"source": src, "lang": "zh", "chosen": chosen,
                                  "rejected": bad, "kind": "semantic_precision"})
        # P1 — structure / number / keyword minimal pairs (keep #4's win)
        for fn, name in ((strip_heading, "rule_heading"), (drop_heading_line, "rule_heading_line"),
                         (lambda t: mangle_number(t, rng), "rule_number"),
                         (lambda t: drop_keyword(t, rng), "rule_keyword")):
            bad = fn(chosen)
            if bad and bad.strip() and bad.strip() != chosen.strip():
                structure.append({"source": src, "lang": "zh", "chosen": chosen,
                                  "rejected": bad, "kind": name})
        # P4 — canon-pattern: attested classical frame vs modern equivalent, modern content
        for _ in range(3):
            bad = modernize(chosen, rng)
            if bad and not any(p["rejected"] == bad for p in pattern[-3:]):
                pattern.append({"source": src, "lang": "zh", "chosen": chosen,
                                "rejected": bad, "kind": "canon_pattern"})

    # ---- P2: enforce the target proportions ----
    target = {"precision": 0.30, "structure": 0.25, "pattern": 0.25, "beauty": 0.20}
    n_beauty = len(beauty)
    total = int(n_beauty / target["beauty"])
    def take(pool, share):
        k = int(total * share)
        rng.shuffle(pool)
        return (pool * ((k // max(1, len(pool))) + 1))[:k] if pool else []
    rows = (take(precision, target["precision"]) + take(structure, target["structure"]) +
            take(pattern, target["pattern"]) + beauty)
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r.get("kind", "beauty_gated") for r in rows)
    print(f"[pools] precision {len(precision)} · structure {len(structure)} · pattern {len(pattern)}")
    print(f"[mix]  {dict(c)}")
    for k, v in (("semantic_precision", 0.30), ("structure", 0.25), ("canon_pattern", 0.25)):
        got = sum(n for kk, n in c.items() if kk.startswith(k.split('_')[0]) or kk.startswith("rule"))
    prec = sum(n for kk, n in c.items() if kk == "semantic_precision") / len(rows)
    rule = sum(n for kk, n in c.items() if kk.startswith("rule")) / len(rows)
    pat = sum(n for kk, n in c.items() if kk == "canon_pattern") / len(rows)
    print(f"[share] precision {prec:.0%} (was 3% in #5) · structure {rule:.0%} · pattern {pat:.0%}")
    print(f"[out] {len(rows)} pairs -> {args.out}")
    print("\nON_POLICY (recommended #7): replace the constructed 'rejected' side with #4's OWN "
          "generations on held-out sources — preference learning is stronger when the rejected "
          "text is what the policy actually produces. Requires a pod pass to generate at scale.")


if __name__ == "__main__":
    main()
