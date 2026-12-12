#!/usr/bin/env python3
"""
build_dpo8.py — #8 assembler: keep #7c's rhythm win, close the English gap, teach glossary
compliance.

THE PROPORTION PRINCIPLE, restated from what we have actually measured. Share of the training set
— not absolute count, and not repetition — determines which defect gets fixed:

    #4  heading fix   212 unique @ 19% share, 1.0x repetition  -> FIXED
    #6  precision     747 unique @ 30% share, 1.0x repetition  -> FIXED
    #7c rhythm        102 unique @ 13.2% share, 1.5x           -> FIXED (clause 6.97 -> 5.47)
    #5  precision     160 unique @  3% share, 4.7x repetition  -> FAILED

So roughly 13% is the floor for a defect to move, 3% is not enough, and repetition inflates share
without adding information.

WHY THIS MIX IS NOT SIMPLY "ADD EVERYTHING". We now hold 848 English rule pairs. Taking all of them
would make English 38% of the set and push clause_rhythm from 13.2% down to ~7% — below the
threshold that just worked, giving back #7c's only structural win. Three targets have to clear ~13%
simultaneously while nothing already fixed drops under it:

    clause_rhythm  13%   hold the #7c gain (measured to work at exactly this share)
    en_rules       20%   English fidelity is the worst axis, 54% vs 88%; matches the 19% that
                         fixed headings for Chinese
    constraint     12%   delta_translate.py injects 已定译名 and nothing has ever trained
                         compliance; the agent assumes an ability the model lacks
    zh rules       15%   don't regress numbers/headings
    precision      10%   hold #6's win
    beauty         20%   the aesthetic floor
    fidelity       10%

  python3 build_dpo8.py --total 1700 --out dpo8_train.jsonl
"""
import argparse, json, os, random, re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

SHARES = {
    "clause_rhythm": 0.13,
    "en_rules": 0.20,
    "constraint_term": 0.12,
    "zh_rules": 0.15,
    "semantic_precision": 0.10,
    "beauty": 0.20,
    "fidelity": 0.10,
}
MAX_REPEAT = 1.5      # never inflate a small pool; #5 failed at 4.7x

# WITHIN the English rule slice, match the MEASURED failure mix rather than whatever the corruption
# functions happened to yield. #7c's English failures on 48 held-out sources were:
#     missing numbers 11 (50%) | missing keywords 8 (36%) | structure loss 3 (14%)
# The raw pool skews 80/15/4 toward numbers simply because numbers are the most common thing to
# corrupt. Training the wrong mix means the proportion principle fixes the wrong defect.
EN_SUBMIX = {"rule_number": 0.50, "rule_keyword": 0.36, "rule_heading": 0.14}

MAX_TOK = 2048        # dpo_train.py --max-len


def toklen(s):
    """Rough token count: CJK is ~1 token/char, Latin ~0.3."""
    cjk = len(re.findall(r"[一-鿿]", s))
    return cjk + int((len(s) - cjk) * 0.3)


def survives_truncation(r):
    """A DPO pair is worthless if the cut lands BEFORE chosen and rejected diverge — after
    truncation the two sides are identical, so the pair carries no preference signal at all.
    Measured 7 such rows in the first build; they are silently degenerate, not merely long."""
    c, j = r["chosen"], r["rejected"]
    i = next((k for k in range(min(len(c), len(j))) if c[k] != j[k]), 0)
    return toklen(r["source"]) + toklen(c[:i]) + 40 <= MAX_TOK


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(HERE, "dpo7c_train.jsonl"))
    ap.add_argument("--en", default=os.path.join(HERE, "en_rules.jsonl"))
    ap.add_argument("--constraints", default=os.path.join(HERE, "constraint_pairs.jsonl"))
    ap.add_argument("--total", type=int, default=1700)
    ap.add_argument("--out", default=os.path.join(HERE, "dpo8_train.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base, en, cons = load(args.base), load(args.en), load(args.constraints)
    if not (base and en and cons):
        raise SystemExit("[fatal] missing an input pool")

    pools = {
        "clause_rhythm": [r for r in base if r["kind"] == "clause_rhythm"],
        "semantic_precision": [r for r in base if r["kind"] == "semantic_precision"],
        "beauty": [r for r in base if r["kind"] == "beauty"],
        "fidelity": [r for r in base if r["kind"] == "fidelity"],
        "zh_rules": [r for r in base if r["kind"] in ("rule_number", "rule_heading")
                     and r.get("lang") == "zh"],
        "en_rules": en,
        "constraint_term": cons,
    }
    # dedup within each pool on (chosen, rejected): repetition must be explicit, never accidental
    for k, v in pools.items():
        seen, out = set(), []
        for r in v:
            key = (r["chosen"], r["rejected"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        pools[k] = out

    print("[pools] " + "  ".join(f"{k}:{len(v)}" for k, v in pools.items()))

    rows, report = [], {}
    for k, share in SHARES.items():
        pool = [r for r in pools[k] if survives_truncation(r)]
        dropped = len(pools[k]) - len(pool)
        if dropped:
            print(f"  [trunc] {k}: dropped {dropped} pairs whose difference falls past the "
                  f"{MAX_TOK}-token cut")
        if not pool:
            continue
        if k == "en_rules":                       # rebalance to the measured failure mix
            want_tot = int(args.total * share)
            got = []
            for kind, sub in EN_SUBMIX.items():
                sp = [r for r in pool if r["kind"] == kind]
                if not sp:
                    continue
                take_k = min(int(want_tot * sub), int(len(sp) * MAX_REPEAT))
                rng.shuffle(sp)
                got += (sp * ((take_k // len(sp)) + 1))[:take_k]
            rows += got
            report[k] = (len(got), len(pool), len(got) / max(1, len(pool)))
            continue
        want = int(args.total * share)
        cap = int(len(pool) * MAX_REPEAT)
        take = min(want, cap)
        rng.shuffle(pool)
        got = (pool * ((take // len(pool)) + 1))[:take]
        rows += got
        report[k] = (take, len(pool), take / max(1, len(pool)))
        if take < want:
            print(f"  [cap] {k}: wanted {want} but pool is {len(pool)} "
                  f"(1.5x cap = {cap}) -> {take}. Share will be below target.")

    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "prompt_extra"} |
                               ({"prompt_extra": r["prompt_extra"]} if "prompt_extra" in r else {}),
                               ensure_ascii=False) + "\n")

    n = len(rows)
    langs = Counter(r.get("lang", "?") for r in rows)
    print(f"\n[out] {n} pairs -> {args.out}")
    print(f"{'kind':20s} {'n':>5s} {'share':>7s} {'unique':>7s} {'repeat':>7s}")
    for k, (take, uniq, rep) in report.items():
        print(f"{k:20s} {take:5d} {take/n:6.1%} {uniq:7d} {rep:6.2f}x")
    print(f"\nlanguage mix: " + "  ".join(f"{k} {v} ({v/n:.1%})" for k, v in langs.items()))
    rh = report.get("clause_rhythm", (0,))[0] / n
    print(f"\nrhythm share {rh:.1%} — must stay >= 13%, the share measured to work in #7c: "
          f"{'OK' if rh >= 0.125 else 'TOO LOW'}")


if __name__ == "__main__":
    main()
