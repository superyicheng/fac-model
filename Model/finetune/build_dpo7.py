#!/usr/bin/env python3
"""
build_dpo7.py — re-train #7. One target: CLAUSE RHYTHM.

Where #6 landed (measured against 200 held-out canon passages):
    虚词 rate      0.1703  vs canon 0.1695   ✅ matched
    semantic precision   fixed                ✅ (今岁/下晡/各一 all gone)
    LLM judge      10/10 beauty, 10/10 faithful ✅
    CLAUSE LENGTH  6.97   vs canon 5.35      ❌  ~30% too long   <-- #7's target

Why generation and not corruption: I first tried building rhythm pairs by MECHANICALLY MERGING
clauses in existing renderings. It works (56/60) but the CHOSEN side then sits at 6.57 — and DPO
cannot teach past the quality of its chosen material, so it would stall around 6.5. Generating
under an explicit clause-length constraint reaches canon rhythm (the Layer-1 phrase generation
hit 5.04 the same way). So: chosen = freshly generated canon-rhythm rendering, rejected = the
EXISTING long-clause rendering of the SAME source. Same content, differing in rhythm — a
near-minimal pair on exactly the axis we are trying to move.

Collocation pairs were planned and then DROPPED: the mined binome bank is dominated by
水经注-style geography (又东/东南/一里/水又), so training toward it would push the model toward
travelogue diction rather than general 文言. A biased lever is worse than no lever.

  python3 build_dpo7.py --rhythm rhythm_gated.jsonl --out dpo7_train.jsonl
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
CJK = re.compile(r"[一-鿿]")
HEAD = re.compile(r"^(#{1,6})\s*(.+)$", flags=re.M)
NUMTOK = re.compile(r"\d[\d,\.]*")
INSTR = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"


def clause_len(t):
    cls = [c for c in re.split(r"[。，、；：！？\n]", t) if CJK.findall(c)]
    return sum(len(CJK.findall(c)) for c in cls) / max(1, len(cls))


def strip_heading(t):
    return HEAD.sub(lambda m: m.group(2), t, count=1) if HEAD.search(t) else None


def mangle_number(t, rng):
    n = list(NUMTOK.finditer(t))
    if not n:
        return None
    m = rng.choice(n)
    core = m.group(0).replace(",", "")
    if not core.replace(".", "").isdigit():
        return None
    alt = core + "0" if "." not in core else core.rstrip("0123456789") + "9"
    return t[:m.start()] + alt + t[m.end():] if alt != core else None


IMPRECISE = [("本学期", "今岁"), ("本周", "今月"), ("至少", "各"),
             ("以上", ""), ("不超过", ""), ("最多", "")]
TIME = re.compile(r"(\d{1,2})\s*[:：点]\s*(\d{2}|半)")
VAGUE = ["下晡三刻", "晡时", "日中之顷"]


def imprecise(t, rng):
    for a, b in IMPRECISE:
        if a in t:
            return t.replace(a, b, 1)
    m = TIME.search(t)
    return t[:m.start()] + rng.choice(VAGUE) + t[m.end():] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhythm", default=os.path.join(HERE, "rhythm_gated.jsonl"))
    ap.add_argument("--gated", default="/tmp/gated_all.jsonl")
    ap.add_argument("--beauty", default=os.path.join(HERE, "dpo_train.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "dpo7_train.jsonl"))
    ap.add_argument("--seed", type=int, default=29)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rhythm = [json.loads(l) for l in open(args.rhythm, encoding="utf-8") if l.strip()]
    gated = [json.loads(l) for l in open(args.gated, encoding="utf-8") if l.strip()]
    beauty = [json.loads(l) for l in open(args.beauty, encoding="utf-8") if l.strip()]

    # A. RHYTHM — the target
    rh = [{"source": r["source"], "lang": "zh", "chosen": r["new"], "rejected": r["old"],
           "kind": "clause_rhythm"} for r in rhythm]

    # B. PRECISION + STRUCTURE — protect #6's wins
    keep = []
    for g in gated:
        src, ch = g.get("input", ""), g["output"]
        bad = imprecise(ch, rng)
        if bad and bad != ch:
            keep.append({"source": src, "lang": "zh", "chosen": ch, "rejected": bad,
                         "kind": "semantic_precision"})
        for fn, nm in ((strip_heading, "rule_heading"), (lambda t: mangle_number(t, rng), "rule_number")):
            b2 = fn(ch)
            if b2 and b2.strip() and b2.strip() != ch.strip():
                keep.append({"source": src, "lang": "zh", "chosen": ch, "rejected": b2, "kind": nm})

    # PROPORTION, set from what actually worked — and capped so repetition stays ~1x.
    #   #4 heading fix : 212 unique @ 19% share, 1.0x repetition  -> FIXED
    #   #6 precision   : 747 unique @ 30% share, 1.0x repetition  -> FIXED
    #   #5 precision   : 160 unique @  3% share, 4.7x repetition  -> FAILED
    # Repetition inflates the share without adding information, so we never exceed 1.5x: if a
    # pool is small, its share is small. Volume is not the lever; distinct examples are.
    target = {"rhythm": .40, "keep": .30, "beauty": .30}
    total = int(len(beauty) / target["beauty"])
    def take(pool, share):
        if not pool:
            return []
        k = min(int(total * share), int(len(pool) * 1.5))
        rng.shuffle(pool)
        return (pool * ((k // len(pool)) + 1))[:k]
    rows = take(rh, target["rhythm"]) + take(keep, target["keep"]) + beauty
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r.get("kind", "beauty") for r in rows)
    ch_len = sum(clause_len(r["chosen"]) for r in rh) / max(1, len(rh))
    rj_len = sum(clause_len(r["rejected"]) for r in rh) / max(1, len(rh))
    print(f"[rhythm pool] {len(rh)} unique | chosen clause {ch_len:.2f} vs rejected {rj_len:.2f} "
          f"(canon 5.35)")
    print(f"[mix] {dict(c)}")
    print(f"[out] {len(rows)} pairs -> {args.out}")


if __name__ == "__main__":
    main()
