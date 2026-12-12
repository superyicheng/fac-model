#!/usr/bin/env python3
"""
build_dpo5.py — re-train #5, anchored on REAL HISTORICAL 文言.

Why this differs from #1–#4: those learned from MODEL-GENERATED candidates ranked by an LLM
judge. But we hold 127,640 parallel passages whose 文言 side is **actual historical text**
(《三字经》/史书/古文 …). That is the most beautiful AND most correct 文言 obtainable — no
judge required. So #5's core signal is:

    chosen  = the REAL historical 文言 for this content
    rejected = a mechanically degraded variant of it

Because rejected is a *corruption of the chosen text itself*, the ONLY thing the model can
learn from each pair is the specific defect being corrected — no entangled style noise.

Four pair families:
  A. CANON vs COSTUME     — real 文言 vs its modern-Chinese source dressed in 之乎者也.
                            Teaches: real classical grammar ≠ modern syntax + particles.
  B. CANON vs PADDED      — real 文言 vs the same text bloated with redundant 之/其/而/也.
                            Teaches: compression is classical; padding is not.
  C. SEMANTIC PRECISION   — fixes #4's ONLY remaining defect (found by the LLM judge, invisible
                            to mechanical rules): over-classicalizing scope/time/quantifier
                            terms. chosen keeps 本学期/三点半/至少一; rejected substitutes an
                            inexact classical equivalent (今岁/下晡三刻/各一).
  D. STRUCTURE/KEYWORD    — the #4 rule pairs that fixed the heading bug (7/7 vs v3's 4/7); kept.

  python3 build_dpo5.py --canon-pairs 1200 --out dpo5_train.jsonl
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
CANON = os.path.join(HERE, "data_longform", "longform.jsonl")
INSTR_ZH = "将下列现代汉语翻译成文言文（唐宋古文风格），须合乎古文语法，用词典雅、简练。"

# ---- C: scope / time / quantifier terms that must NOT be classicalized away ----
# (drawn from the real #4 failures the LLM judge caught)
IMPRECISE = [
    ("本学期", "今岁"),      # semester → year   (scope error)
    ("本季度", "今岁"),      # quarter  → year
    ("本周",   "今月"),      # week     → month
    ("今日",   "今岁"),      # day      → year
    ("至少",   "各"),        # "at least N" → "exactly N per"
    ("以上",   ""),          # "N or more" → bare N
    ("不超过", ""),          # "at most N" → bare N
]
# quantifier prefixes that only count when they MODIFY A NUMBER — matching them bare
# corrupted words like 缔约 ("conclude a treaty") → 缔, which is not the intended signal.
NUM_QUANT = [("约", ""), ("近", ""), ("逾", "")]
NUM_AFTER = re.compile(r"[\d一二三四五六七八九十百千万亿]")
TIME_DIGIT = re.compile(r"(\d{1,2})[:：点](\d{2}|半)")
VAGUE_HOURS = ["下晡三刻", "日中之顷", "薄暮之时", "晡时"]


def load_canon(n, seed=0, lo=40, hi=600):
    rows = []
    with open(CANON, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            c, m = d.get("classical", "").strip(), d.get("modern", "").strip()
            if lo <= len(c) <= hi and lo <= len(m) <= hi * 2:
                rows.append((m, c))
    random.Random(seed).shuffle(rows)
    return rows[:n]


PARTICLES = ["之", "其", "而", "也", "者", "乃"]


def costume(modern, rng):
    """A: modern Chinese lightly dressed in classical particles — the failure mode
    'modern syntax wearing 之乎者也'. Sprinkle particles at clause boundaries."""
    parts = re.split(r"([，。；！？])", modern)
    out = []
    for seg in parts:
        out.append(seg)
        if seg in "，；" and rng.random() < 0.5:
            out.insert(len(out) - 1, rng.choice(PARTICLES))
    s = "".join(out)
    if not s.endswith(("也", "矣", "焉")):
        s += "也"
    return s


def padded(classical, rng):
    """B: same 文言, bloated with redundant particles/disyllables — anti-compression."""
    chars = list(classical)
    n_ins = max(2, len(chars) // 12)
    for _ in range(n_ins):
        i = rng.randrange(1, max(2, len(chars)))
        chars.insert(i, rng.choice(["之", "其", "而", "乃", "者也"]))
    return "".join(chars)


def imprecise(text, rng):
    """C: substitute an INEXACT classical equivalent for a precise scope/time/quantifier."""
    out, changed = text, False
    for exact, vague in IMPRECISE:
        if exact in out:
            out = out.replace(exact, vague, 1)
            changed = True
            break
    if not changed:                       # numeric quantifiers: only when modifying a number
        for q, repl in NUM_QUANT:
            for m in re.finditer(re.escape(q), out):
                tail = out[m.end():m.end() + 2].lstrip(" ")
                if tail and NUM_AFTER.match(tail[0]):
                    out = out[:m.start()] + repl + out[m.end():]
                    changed = True
                    break
            if changed:
                break
    if not changed:
        m = TIME_DIGIT.search(out)
        if m:
            out = out[:m.start()] + rng.choice(VAGUE_HOURS) + out[m.end():]
            changed = True
    return out if changed and out != text else None


HEAD = re.compile(r"^(#{1,6})\s*(.+)$", flags=re.M)
NUMTOK = re.compile(r"\d[\d,\.]*")


def strip_heading(t):
    return HEAD.sub(lambda m: m.group(2), t, count=1) if HEAD.search(t) else None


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon-pairs", type=int, default=1200)
    ap.add_argument("--gated", default=os.path.join(HERE, "quality_bestN_gated.jsonl"))
    ap.add_argument("--beauty", default=os.path.join(HERE, "dpo_train.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "dpo5_train.jsonl"))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows, counts = [], {}

    # ---- A + B: REAL HISTORICAL 文言 as the chosen side ----
    canon = load_canon(args.canon_pairs, args.seed)
    print(f"[canon] {len(canon)} real historical passages (modern ↔ authentic 文言)")
    for modern, classical in canon:
        rows.append({"source": modern, "lang": "zh", "chosen": classical,
                     "rejected": costume(modern, rng), "kind": "canon_vs_costume"})
        rows.append({"source": modern, "lang": "zh", "chosen": classical,
                     "rejected": padded(classical, rng), "kind": "canon_vs_padded"})
    counts["canon_vs_costume"] = counts["canon_vs_padded"] = len(canon)

    # ---- C: semantic precision (fixes #4's remaining defect) ----
    gated = [json.loads(l) for l in open(args.gated, encoding="utf-8") if l.strip()]
    n_prec = 0
    for g in gated:
        src, chosen = g.get("input", ""), g["output"]
        bad = imprecise(chosen, rng)
        if bad:
            rows.append({"source": src, "lang": "zh", "chosen": chosen,
                         "rejected": bad, "kind": "semantic_precision"})
            n_prec += 1
        # also anchor precision on the SOURCE's own exact terms
        bad2 = imprecise(src, rng)
        if bad2 and bad2 != src:
            pass  # source-side corruption isn't a valid target; skip
    counts["semantic_precision"] = n_prec

    # ---- D: structure / number rules (kept from #4 — they fixed the heading bug) ----
    n_rule = 0
    for g in gated:
        src, chosen = g.get("input", ""), g["output"]
        for fn, name in ((strip_heading, "rule_heading"), (lambda t: mangle_number(t, rng), "rule_number")):
            bad = fn(chosen)
            if bad and bad.strip() and bad.strip() != chosen.strip():
                rows.append({"source": src, "lang": "zh", "chosen": chosen,
                             "rejected": bad, "kind": name})
                n_rule += 1
    counts["structure_number_rules"] = n_rule

    # ---- keep the fidelity-gated beauty pairs from #4 ----
    beauty = [json.loads(l) for l in open(args.beauty, encoding="utf-8") if l.strip()]
    rows += beauty
    counts["beauty_gated"] = len(beauty)

    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[mix] {counts}")
    print(f"[out] {len(rows)} pairs -> {args.out}")
    print(f"      {2*len(canon)} of them have REAL HISTORICAL 文言 as the chosen side "
          f"({200*len(canon)//max(1,len(rows))}%)")


if __name__ == "__main__":
    main()
